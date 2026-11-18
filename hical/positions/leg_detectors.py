# Part of the HiCal code release. Research-stage name: leg_det_20261104.py (see docs/MODULE_MAP.md).
"""Pelvis / lower-limb point distances by detector, on the arm detector pilot frames (hical.positions.arm_detectors: 27 SUMediPose test
trials of the 10-subject set, C2+C3, every 3rd frame).  SynthPose-huge already detected all 52 anatomical markers there; this evaluates
the pelvis, hip, knee, ankle and foot points with the same split as the arm table (participant x activity -> participant -> mean):
  kp         : RTMPose body keypoints (the pipeline's 2-D source, triangulated)        - joint-centre points only
  rtmx       : RTMPose-x                                                                - joint-centre points only
  enhancer   : v0.3 marker enhancer output (the current video markers)
  calibrated : enhancer + person marker calibration + gross-error gate (arm_20261103 gateA, i.e. what IK sees in A+G)
  synth      : SynthPose-huge markers, uncalibrated
Truth = SUMediPose mocap markers (knee / ankle = mean of lateral + medial = joint centre; hip = Plug-in-Gait HJC).
Output outputs/hical.positions.arm_detectors/legs_summary.md, legs_eval.csv.  Usage: python -m hical.positions.leg_detectors"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["HICAL_M_ARM"] = "1"
sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.arm_detectors as AD  # noqa: E402
import hical.preprocessing.sumedipose_ik as P  # noqa: E402
import hical.positions.sumedipose_positions as SM  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

OUT = AD.OUT; GATE = Path(f"{_hp.OUT}/arm_20261103/SUMediPose/gateA")
PT = {"ASIS": {"synth": ["{c}_ASIS"], "mk": ["{v}.ASIS_study"], "moc": ["{v}.ASIS"]},
      "PSIS": {"synth": ["{c}_PSIS"], "mk": ["{v}.PSIS_study"], "moc": ["{v}.PSIS"]},
      "hip (HJC)": {"kp": ["{C}Hip"], "rtmx": ["{C}_Hip"], "synth": ["{C}_Hip"], "mk": ["{C}HJC_study"], "moc": ["{C}_HJC"]},
      "knee": {"kp": ["{C}Knee"], "rtmx": ["{C}_Knee"], "synth": ["{c}_knee", "{c}_mknee"], "mk": ["{v}_knee_study", "{v}_mknee_study"], "moc": ["{v}_knee", "{v}_mknee"]},
      "ankle": {"kp": ["{C}Ankle"], "rtmx": ["{C}_Ankle"], "synth": ["{c}_ankle", "{c}_mankle"], "mk": ["{v}_ankle_study", "{v}_mankle_study"], "moc": ["{v}_ankle", "{v}_mankle"]},
      "heel": {"kp": ["{C}Heel"], "synth": ["{c}_calc"], "mk": ["{v}_calc_study"], "moc": ["{v}_calc"]},
      "toe": {"synth": ["{c}_toe"], "mk": ["{v}_toe_study"], "moc": ["{v}_toe"]},
      "5th metatarsal": {"synth": ["{c}_5meta"], "mk": ["{v}_5meta_study"], "moc": ["{v}_5meta"]}}
ORDER = ["kp", "rtmx", "enhancer", "calibrated", "synth"]


def main():
    jobs = json.load(open(OUT / "jobs.json")); smap = json.load(open(f"{_hp.SUMEDI_META}/subject_map.json"))
    cams = json.load(open(f"{_hp.OUT}/sumedi/cams.json")); det = {}
    for nm in ("rtmx", "synth"):
        z = np.load(OUT / f"{nm}.npz"); det[nm] = (list(z["names"]), AD.triangulate(jobs, z["kp"], z["score"], smap, cams)); print("triangulated", nm, flush=True)
    rows = []
    for (s, tr) in sorted({(j["s"], j["tr"]) for j in jobs}):
        grid = SM.grid(s, tr); tm, TM = read_trc(SM.SU / s / f"{tr}_mocap.trc"); tr_raw, RAW = read_trc(SM.SU / s / f"{tr}_video_2cam.trc")
        tc, COR = read_trc(GATE / s / f"{tr}.trc")
        z = np.load(P.TRI / f"{s}{tr}_2cam.npz"); kpi = {int(i): k for k, i in enumerate(z["idx"])}
        ji = np.array(sorted({j["index"] for j in jobs if j["s"] == s and j["tr"] == tr}))
        for side, (C, c, v) in {"r": ("R", "r", "r"), "l": ("L", "l", "L")}.items():
            for p, d in PT.items():
                f = lambda lst: [x.format(C=C, c=c, v=v) for x in lst]
                for src in ORDER:
                    if src in det:
                        if src not in d:
                            continue
                        names, tri = det[src]; idx, X = tri[(s, tr)]; t = idx / P.FS
                        pts = P.to_os(np.mean([X[:, names.index(n)] for n in f(d[src])], 0))
                    elif src == "kp":
                        if "kp" not in d:
                            continue
                        idx = np.array(sorted(set(kpi) & set(ji.tolist()))); t = idx / P.FS
                        pts = P.to_os(np.mean([z["X"][[kpi[i] for i in idx], P.H26[n]] for n in f(d["kp"])], 0))
                    else:
                        t = ji / P.FS; tt_, Q = (tr_raw, RAW) if src == "enhancer" else (tc, COR)
                        pts = np.mean([np.stack([np.interp(t, tt_, Q[n][:, k]) for k in range(3)], 1) for n in f(d["mk"])], 0)
                    keep = np.isin(np.round(t * P.FS).astype(int), np.round(grid * P.FS).astype(int)) & np.isfinite(pts).all(1)
                    moc = np.mean([np.stack([np.interp(t, tm, TM[n][:, k]) for k in range(3)], 1) for n in f(d["moc"])], 0)
                    keep &= np.isfinite(moc).all(1); D = (pts - moc)[keep] * 1000
                    if len(D) < 10:
                        continue
                    dist = np.linalg.norm(D, axis=1); mu = D.mean(0)
                    rows.append(dict(s=s, trial=tr, act=SM.act(tr), side=side, point=p, source=src, dist=dist.mean(), const=np.linalg.norm(mu),
                                     varying=np.linalg.norm(D - mu, axis=1).mean(), fail=(dist > 100).mean(), n=len(D)))
    df = pd.DataFrame(rows); df.to_csv(OUT / "legs_eval.csv", index=False)
    g = df.groupby(["point", "source", "s", "act"])[["dist", "const", "varying", "fail"]].mean().groupby(["point", "source", "s"]).mean().groupby(["point", "source"]).mean()
    L = ["# SUMediPose pelvis / lower-limb points vs mocap markers by source (27 test trials, C2+C3, every 3rd frame; participant-level means)\n",
         "| point | source | mean distance (mm) | constant offset (mm) | time-varying (mm) | frames > 100 mm |", "|---|---|---|---|---|---|"]
    for p in PT:
        for src in ORDER:
            if (p, src) in g.index:
                r = g.loc[(p, src)]; L.append(f"| {p} | {src} | {r.dist:.1f} | {r.const:.1f} | {r.varying:.1f} | {r.fail:.1%} |")
    (OUT / "legs_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
