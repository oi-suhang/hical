# Part of the HiCal code release. Research-stage name: s4b_restart_3cam_20261020.py (see docs/MODULE_MAP.md).
"""1-s video-only IK restarts for SUMediPose walk (A1) with the 3cam set (C1+C2+C3), for the config-generality check (cx16).
Same procedure as hical.preprocessing.sumedipose_walk_ik.job; outputs outputs/s4/S*/A1D*_3cam_W1_###.mot."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
import hical.preprocessing.sumedipose_walk_ik as S4  # noqa: E402
from hical.preprocessing.opencap_io import read_mot  # noqa: E402


def job(args):
    s, tr = args
    import hical.preprocessing.sumedipose_ik as P
    b = S4.IK / f"S{s}" / tr; trc = Path(f"{b}_video_3cam.trc"); od = S4.OUT / f"S{s}"; od.mkdir(parents=True, exist_ok=True)
    t = read_mot(Path(f"{b}_video_3cam.mot"))["time"]
    for i, a in enumerate(np.arange(t[0], t[-1], 1.0)):
        mot = od / f"{tr}_3cam_W1_{i:03d}.mot"
        if not mot.exists():
            S4.ik_err(P.VID / "IK/DJ1_setup_ik.xml", S4.IK / f"S{s}" / "model_video_3cam.osim", trc, a, min(a + 1 - 1 / 60, t[-1]), mot)
    return s, tr


if __name__ == "__main__":
    jobs = [(s, tr) for s in S4.C5.SUBS for tr in ("A1D1", "A1D2") if Path(f"{S4.IK}/S{s}/{tr}_video_3cam.trc").exists()]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(job, jobs):
            print("done", *r, flush=True)
