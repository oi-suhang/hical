# Part of the HiCal code release. Research-stage name: arm_stage_20261103.py (see docs/MODULE_MAP.md).
"""Where do the arm POINT distances come from?  Stage-by-stage 3-D distance of the shoulder, elbow and wrist to the mocap
markers, both datasets, LOSO test trials, current best arm variant A+G (hical.positions.arms):
  S1 keypoints   : triangulated video keypoints (OpenCap released HRNet 2-cam TRC; SUMediPose our Halpe26 2-cam triangulation)
  S2 enhancer    : v0.3 enhancer markers (raw video markers)
  S3 corrected   : A+G markers (personal arm-marker calibration + gross-error gate)
  S4 IK model    : model markers after the IK of A+G
Points: shoulder = shoulder marker (keypoint RShoulder), elbow = mean of lateral/medial elbow markers (keypoint RElbow), wrist = mean of
radial/ulnar wrist markers (keypoint RWrist); mocap = the same combinations of the measured markers.
Per point and stage: mean distance, constant part (|trial-mean offset vector|), time-varying part, share of frames > 100 mm.
Output: outputs/arm_20261103/stage.md, stage.csv.  Usage: python -m hical.positions.arm_stages"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
os.environ["HICAL_M_ARM"] = "1"
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.arms as AG  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

VAR = "A+G"; FAIL = 100.0
PTS = {"shoulder": ("{v}_shoulder_study", None, "{c}_Shoulder", None, "{C}Shoulder"),
       "elbow": ("{v}_lelbow_study", "{v}_melbow_study", "{c}_elbow_lat", "{c}_elbow_med", "{C}Elbow"),
       "wrist": ("{v}_lwrist_study", "{v}_mwrist_study", "{c}_wrist_radius", "{c}_wrist_ulna", "{C}Wrist")}


def keypoints(ds, s, tr):
    """{name: (t, X (N,3) in OpenSim metres)} of the triangulated video keypoints."""
    if ds == "OpenCap":
        t, K = read_trc(DATA / s / "MarkerData/Video/HRNet/2-cameras" / f"{tr}_videoAndMocap.trc")
        return {n: (t, K[n]) for n in K}
    import hical.preprocessing.sumedipose_ik as P
    z = np.load(P.TRI / f"{s}{tr}_2cam.npz"); t = z["idx"] / P.FS
    return {n: (t, P.to_os(z["X"][:, j])) for n, j in P.H26.items()}


def job(a):
    ds, s, tr = a; d = AG.D(ds); tt = d["grid"](s, tr)[::d["evstep"]]; _, _, mtrc = AG.mocap_src(ds, s, tr)
    iv = lambda t, X: np.stack([np.interp(tt, t, X[:, k]) for k in range(3)], 1)
    tm, TM = read_trc(mtrc); KP = keypoints(ds, s, tr); _, RAW = read_trc(AG.raw_src(ds, s, tr)[2]); traw, _ = read_trc(AG.raw_src(ds, s, tr)[2])
    trcA, mA = AG.variant_src(ds, s, tr, VAR); tA, CA = read_trc(trcA)
    names = [f"{v}_{x}_study" for v in ("r", "L") for x in ("shoulder", "lelbow", "melbow", "lwrist", "mwrist")]
    _, MKM = AG.poses(mA, read_mot(AG.mot_path(ds, s, tr, VAR)), tt, names)
    rows = []
    for v, c, C in (("r", "R", "R"), ("L", "L", "L")):
        for p, (va, vb, ma, mb, kp) in PTS.items():
            f = lambda x: x.format(v=v, c=c, C=C) if x else None
            mo = iv(tm, TM[f(ma)]) if mb is None else (iv(tm, TM[f(ma)]) + iv(tm, TM[f(mb)])) / 2
            two = lambda src, t_: iv(t_, src[f(va)]) if vb is None else (iv(t_, src[f(va)]) + iv(t_, src[f(vb)])) / 2
            st = {"S1 keypoints": iv(*KP[f(kp)]), "S2 enhancer": two(RAW, traw), "S3 corrected": two(CA, tA),
                  "S4 IK model": MKM[f(va)] if vb is None else (MKM[f(va)] + MKM[f(vb)]) / 2}
            for k, X in st.items():
                D = (X - mo) * 1000; ok = np.isfinite(D).all(1); D = D[ok]; dist = np.linalg.norm(D, axis=1); m = D.mean(0)
                rows.append(dict(ds=ds, s=s, trial=tr, side=v, point=p, stage=k, dist=dist.mean(), const=np.linalg.norm(m),
                                 varying=np.linalg.norm(D - m, axis=1).mean(), fail=(dist > FAIL).mean(), dist_nofail=dist[dist <= FAIL].mean() if (dist <= FAIL).any() else np.nan,
                                 off_x=m[0], off_y=m[1], off_z=m[2]))
    return rows


if __name__ == "__main__":
    jobs = [(ds, s, tr) for ds in AG.DSS for s in AG.D(ds)["subs"] for tr in AG.meta(ds, s)["tests"]]
    with ProcessPoolExecutor(6) as ex:
        R = [r for o in ex.map(job, jobs) for r in o]
    df = pd.DataFrame(R); df.to_csv(AG.OUT / "stage.csv", index=False)
    L = ["# Arm point distance to the mocap markers, stage by stage (A+G, LOSO test trials; trial means, both sides)\n"]
    for ds in AG.DSS:
        g = df[df.ds == ds].groupby(["point", "stage"])[["dist", "const", "varying", "fail", "dist_nofail"]].mean()
        L += [f"\n## {ds}\n", "| point | stage | mean distance (mm) | constant offset (mm) | time-varying (mm) | frames > 100 mm | mean distance without those frames (mm) |", "|---|---|---|---|---|---|---|"]
        for (p, k), r in g.iterrows():
            L.append(f"| {p} | {k} | {r.dist:.1f} | {r.const:.1f} | {r.varying:.1f} | {r.fail:.1%} | {r.dist_nofail:.1f} |")
    (AG.OUT / "stage.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
