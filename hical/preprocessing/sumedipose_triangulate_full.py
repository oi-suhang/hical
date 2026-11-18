# Part of the HiCal code release. Research-stage name: sumedi_tri_full_20261104.py (see docs/MODULE_MAP.md).
"""Triangulation for the full SUMediPose set: every subject with C2+C3 video, A1/A3/A8, repetitions D1-D3.
Camera poses are NOT re-estimated: the existing per (calibration-day group x camera) poses in outputs/sumedi/cams.json (PnP pooled over the
10 original subjects, hical.preprocessing.sumedipose_triangulate) are reused, so the 10 original subjects' triangulations stay identical; new subjects belong
to the same 5 groups.  Only missing 2cam files are written (outputs/sumedi/tri/<S><A><D>_2cam.npz, same format: idx, X (N x 26 x 3, WCS mm)).
Usage: python -m hical.preprocessing.sumedipose_triangulate_full [3cam]   (3cam: C1+C2+C3, frames common to all three cameras as in
hical.preprocessing.sumedipose_triangulate; writes <S><A><D>_3cam.npz)"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from hical.preprocessing.sumedipose_triangulate import KP, OUT, META, JC, norm_mirror, wcs

SUBS = [s for s in range(1, 29) if s not in (5, 10, 22)]; TRIALS = [f"A{a}D{d}" for a in (1, 3, 8) for d in (1, 2, 3)]; CS = ["C2", "C3"]
SET = "3cam" if "3cam" in __import__("sys").argv[1:] else "2cam"
if SET == "3cam":
    CS = ["C1", "C2", "C3"]


def main():
    smap = json.load(open(META / "subject_map.json")); cams = json.load(open(OUT / "cams.json"))
    todo = [(s, tr) for s in SUBS for tr in TRIALS if not (OUT / "tri" / f"S{s}{tr}_{SET}.npz").exists() and all((KP / f"{c}S{s}{tr}.npz").exists() for c in CS)]
    print(len(todo), "trials to triangulate", flush=True)
    csv = pd.read_csv(f"{_hp.SUMEDI}/SUMediPose.csv", usecols=["cam", "subject", "action", "speed", "index", "path"])
    csv = csv[csv.cam.isin(CS) & csv.subject.isin([f"S{s}" for s, _ in todo])]
    csv["img"] = csv.path.str.extract(r"_(\d+)\.jpg").astype(int)
    rows = []
    for s, tr in todo:
        g = smap[f"S{s}"]; Ds = []
        for c in CS:
            z = np.load(KP / f"{c}S{s}{tr}.npz"); m = dict(zip(z["frame"].tolist(), range(len(z["frame"]))))
            q = csv[(csv.cam == c) & (csv.subject == f"S{s}") & (csv.action == tr[:2]) & (csv.speed == tr[2:])]
            Ds.append({int(i): (z["kp"][m[im]], z["score"][m[im]]) for i, im in zip(q["index"].values, q["img"].values) if im in m})
        common = sorted(set.intersection(*[set(D) for D in Ds])); prm = [cams[f"{g}|{c}"] for c in CS]
        Ps = [np.c_[np.array(p["R"]), np.array(p["t"]).reshape(3, 1)] for p in prm]; out = np.full((len(common), 26, 3), np.nan)
        for n, i in enumerate(common):
            U = [(norm_mirror(D[i][0], p["K"], p["dist"]), D[i][1]) for D, p in zip(Ds, prm)]
            for j in range(26):
                A = []
                for (u, sc), P in zip(U, Ps):
                    if sc[j] > 0.3 and np.isfinite(u[j]).all():
                        w = sc[j]; A.append(w * (u[j, 0] * P[2] - P[0])); A.append(w * (u[j, 1] * P[2] - P[1]))
                if len(A) >= 4:
                    _, _, vt = np.linalg.svd(np.array(A)); out[n, j] = vt[-1, :3] / vt[-1, 3]
        np.savez_compressed(OUT / "tri" / f"S{s}{tr}_{SET}.npz", idx=np.array(common), X=out)
        ids, X = wcs(s, tr); ok = [k for k, i in enumerate(common) if i < len(X)]       # sanity: distance to the WCS Plug-in-Gait joint centres
        e = np.nanmean([np.linalg.norm(out[ok, j] - X[[common[k] for k in ok], ids.index(nm)], axis=1) for nm, j in JC.items()])
        rows.append(dict(sub=s, trial=tr, frames=len(common), mpjpe_jc=float(e))); print("triangulated", s, tr, len(common), f"MPJPE {e:.1f} mm", flush=True)
    pd.DataFrame(rows).to_csv(OUT / ("tri_sanity_full_20261104.csv" if SET == "2cam" else "tri_sanity_full_3cam_20261105.csv"), index=False)


if __name__ == "__main__":
    main()
