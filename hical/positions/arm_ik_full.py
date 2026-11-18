# Part of the HiCal code release. Research-stage name: arm_w5_full_20261104.py (see docs/MODULE_MAP.md).
"""Tail of full-set step 5: arm IK weight x5 on top of A+G, then the arm IK evaluation (floor, A+G, A+G w5), for
SUMediPose with SUMEDI_SET=full.  Same code as the driver's step 5 after AG.main('all'), which finished (outputs/arm_full_20261104/
summary.md); the w5 pool broke on a worker start-up failure, so this reruns it with fewer workers.  Existing IK files are kept.
Output: outputs/arm_full_20261104/ik_eval.csv, ik_summary.csv.  Usage: SUMEDI_SET=full python -m hical.positions.arm_ik_full"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

os.environ["SUMEDI_SET"] = "full"; sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.arms as AG  # noqa: E402
import hical.positions.arm_ik as AI  # noqa: E402

AI.VARS = ["A+G w5"]; NW = 3

if __name__ == "__main__":
    jobs = [("SUMediPose", s, tr) for s in AG.D("SUMediPose")["subs"] for tr in AG.meta("SUMediPose", s)["tests"]]
    with ProcessPoolExecutor(NW) as ex:
        list(ex.map(AI.ik_job, [j + ("A+G w5",) for j in jobs]))
    print("w5 IK done", flush=True)
    with ProcessPoolExecutor(NW) as ex:
        df = pd.DataFrame(list(ex.map(AI.eval_job, [j + (v,) for j in jobs for v in ["floor", "A+G", "A+G w5"]])))
    df.to_csv(AG.OUT / "ik_eval.csv", index=False)
    cols = ["shoulder_mm", "elbow_mm", "wrist_mm", "arm_joint_mm", "leg_joint_mm", "angle_rmse", "arm_dir_deg"]
    g = df.groupby(["variant", "s", "act"])[cols].mean().groupby(["variant", "s"]).mean().groupby("variant").mean()
    print(g.round(2).to_string()); g.round(2).to_csv(AG.OUT / "ik_summary.csv"); print("ARM W5 DONE", flush=True)
