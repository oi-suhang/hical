# Part of the HiCal code release. Research-stage name: sumedi_tri_20261019.py (see docs/MODULE_MAP.md).
"""Camera pose per (calibration day x camera) by pooled PnP-RANSAC of Halpe26 detections against WCS Plug-in-Gait joint centres
(intrinsics from the dataset's stereo calibration files); then DLT triangulation (score-weighted) per WCS frame index for
camera sets {C2,C3} and {C1,C2,C3}. Output outputs/sumedi/tri/<S><A><D>_<set>.npz: idx (WCS frame), X (N x 26 x 3, mm, WCS).
Also writes outputs/sumedi/cams.json and a sanity MPJPE against the WCS joint centres."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KP = Path(f"{_hp.OUT}/sumedi/kp"); OUT = Path(f"{_hp.OUT}/sumedi"); META = Path(f"{_hp.SUMEDI_META}")
SUBS = [1, 3, 6, 7, 11, 13, 17, 19, 24, 25]; TRIALS = [f"A{a}D{d}" for a in (1, 3, 8) for d in (1, 2)]
JC = {"LSJC": 5, "RSJC": 6, "LEJC": 7, "REJC": 8, "LWJC": 9, "RWJC": 10, "LHJC": 11, "RHJC": 12, "LKJC": 13, "RKJC": 14, "LAJC": 15, "RAJC": 16}
SETS = {"2cam": ["C2", "C3"], "3cam": ["C1", "C2", "C3"]}


def wcs(s, tr):
    d = json.loads(zipfile.ZipFile(f"{_hp.SUMEDI}/WCS/S{s}.zip").read(f"S{s}{tr}.json")); ids = d[0]["point_ids"]
    X = np.full((max(f["frame_num"] for f in d) + 1, len(ids), 3), np.nan)
    for f in d:
        X[f["frame_num"]] = [p if p is not None else [np.nan] * 3 for p in f["xyz"]]
    return ids, X


def norm_mirror(uv, K, dist):
    """undistort to normalized coordinates, then mirror x: SUMediPose frames are horizontally mirrored w.r.t. the WCS
    pinhole geometry (verified by PnP: mirrored fit 10-16 px vs 16-25 px with an L/R label swap, cameras then in front)."""
    n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), np.asarray(K), np.asarray(dist)).reshape(-1, 2)
    n[:, 0] *= -1
    return n


def intrinsics(group):
    K = {}
    for f in (META / "calibration_external_matrix").glob(f"SS{group}_G1*.npz"):
        q = np.load(f); g = f.name.split("_")[1]; a, b = {"G12": ("C1", "C2"), "G13": ("C1", "C3")}[g]
        K[a] = (q["mtx_A"], q["dist_A"]); K[b] = (q["mtx_B"], q["dist_B"])
    return K


def main():
    (OUT / "tri").mkdir(parents=True, exist_ok=True)
    smap = json.load(open(META / "subject_map.json"))
    csv = pd.read_csv(f"{_hp.SUMEDI}/SUMediPose.csv", usecols=["cam", "subject", "action", "speed", "index", "path"])
    csv = csv[csv.cam.isin(["C1", "C2", "C3"]) & csv.subject.isin([f"S{s}" for s in SUBS]) & csv.action.isin(["A1", "A3", "A8"]) & csv.speed.isin(["D1", "D2"])]
    csv["img"] = csv.path.str.extract(r"_(\d+)\.jpg").astype(int)
    # ---- load detections mapped to WCS index ----
    det = {}   # (s, tr, cam) -> dict idx -> (kp 26x2, score 26)
    for s in SUBS:
        for tr in TRIALS:
            for c in ("C1", "C2", "C3"):
                f = KP / f"{c}S{s}{tr}.npz"
                if not f.exists():
                    continue
                z = np.load(f); fr, kpa, sca = z["frame"], z["kp"], z["score"]; m = dict(zip(fr.tolist(), range(len(fr))))
                q = csv[(csv.cam == c) & (csv.subject == f"S{s}") & (csv.action == tr[:2]) & (csv.speed == tr[2:])]
                det[(s, tr, c)] = {int(i): (kpa[m[im]], sca[m[im]]) for i, im in zip(q["index"].values, q["img"].values) if im in m}
    W = {(s, tr): wcs(s, tr) for s in SUBS for tr in TRIALS}
    # ---- PnP per (group, cam) ----
    groups = defaultdict(list)
    for s in SUBS:
        groups[smap[f"S{s}"]].append(s)
    cams = {}
    for g, ss in groups.items():
        K = intrinsics(g[1:])
        for c in ("C1", "C2", "C3"):
            P3, P2 = [], []
            for s in ss:
                for tr in TRIALS:
                    ids, X = W[(s, tr)]; D = det.get((s, tr, c), {})
                    for i, (kp, sc) in D.items():
                        if i >= len(X):
                            continue
                        for nm, j in JC.items():
                            x = X[i, ids.index(nm)]
                            if np.isfinite(x).all() and sc[j] > 0.6 and np.isfinite(kp[j]).all():
                                P3.append(x); P2.append(kp[j])
            P3 = np.array(P3, np.float64); P2 = norm_mirror(P2, K[c][0], K[c][1]); f = K[c][0][0, 0]; I3 = np.eye(3)
            sel = np.random.default_rng(0).choice(len(P3), min(20000, len(P3)), replace=False)
            ok, rv, tv, inl = cv2.solvePnPRansac(P3[sel], P2[sel], I3, None, reprojectionError=12.0 / f, iterationsCount=3000, flags=cv2.SOLVEPNP_EPNP)
            rv, tv = cv2.solvePnPRefineLM(P3[sel][inl[:, 0]], P2[sel][inl[:, 0]], I3, None, rv, tv)
            e = np.linalg.norm(cv2.projectPoints(P3, rv, tv, I3, None)[0][:, 0] - P2, axis=1) * f
            R = cv2.Rodrigues(rv)[0]; C = (-R.T @ tv).ravel()
            cams[(g, c)] = dict(K=K[c][0].tolist(), dist=K[c][1].ravel().tolist(), R=R.tolist(), t=tv.ravel().tolist())
            print(f"group {g} {c}: n={len(P3)} inlier frac {len(inl) / len(sel):.2f} reproj median {np.median(e):.1f}px p90 {np.percentile(e, 90):.1f}px centre {C.round(0)}", flush=True)
    json.dump({f"{g}|{c}": v for (g, c), v in cams.items()}, open(OUT / "cams.json", "w"), indent=1)
    # ---- triangulation ----
    rows = []
    for s in SUBS:
        g = smap[f"S{s}"]
        for tr in TRIALS:
            ids, X = W[(s, tr)]
            for setname, cs in SETS.items():
                Ds = [det.get((s, tr, c), {}) for c in cs]
                common = sorted(set.intersection(*[set(D) for D in Ds]))
                out = np.full((len(common), 26, 3), np.nan)
                prm = [cams[(g, c)] for c in cs]
                Ps = [np.c_[np.array(p["R"]), np.array(p["t"]).reshape(3, 1)] for p in prm]
                for n, i in enumerate(common):
                    U = []
                    for D, p in zip(Ds, prm):
                        kp, sc = D[i]
                        u = norm_mirror(kp, p["K"], p["dist"])
                        U.append((u, sc))
                    for j in range(26):
                        A = []
                        for (u, sc), P in zip(U, Ps):
                            if sc[j] > 0.3 and np.isfinite(u[j]).all():
                                w = sc[j]; A.append(w * (u[j, 0] * P[2] - P[0])); A.append(w * (u[j, 1] * P[2] - P[1]))
                        if len(A) >= 4:
                            _, _, vt = np.linalg.svd(np.array(A)); out[n, j] = vt[-1, :3] / vt[-1, 3]
                np.savez_compressed(OUT / "tri" / f"S{s}{tr}_{setname}.npz", idx=np.array(common), X=out)
                ok = [i for i in common if i < len(X)]
                E = []
                for nm, j in JC.items():
                    gt = X[ok, ids.index(nm)]; pr = out[[common.index(i) for i in ok], j]; e = np.linalg.norm(pr - gt, axis=1); E.append(e)
                E = np.array(E)
                rows.append(dict(sub=s, trial=tr, set=setname, frames=len(common), mpjpe_jc=float(np.nanmean(E)), mpjpe_med=float(np.nanmedian(E))))
        print("triangulated", s, flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "tri_sanity.csv", index=False)
    print(R.groupby(["set", R.trial.str[:2]])[["frames", "mpjpe_jc", "mpjpe_med"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
