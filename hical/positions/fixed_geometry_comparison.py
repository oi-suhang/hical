# Part of the HiCal code release. Research-stage name: ms_compare_20261102.py (see docs/MODULE_MAP.md).
"""Fixed-geometry comparison (the body model is held fixed so that gains are attributable).  Every variant runs on the
person's mocap-scaled model (MS, hical.positions.reference_scaled_model) with the video markers placed from the corresponding static trial:
  MS-raw    : uncorrected markers                      MS-pers : offset-only personal marker calibration (static + dynamic)
  MS-MP     : MS-pers static/model + pose-dependent dynamic markers (outputs/marker_cal_20261102/MP-pers/<trial>.trc)
each alone and + HiCal coordinate tasks W = 0.03.  Output: outputs/marker_cal_20261102/ms_compare.csv.  Usage: python -m hical.positions.fixed_geometry_comparison"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.marker_calibration as MC  # noqa: E402
import hical.positions.reference_scaled_model as MM  # noqa: E402

if __name__ == "__main__":
    od = MC.OUT / "MS-MP"; od.mkdir(exist_ok=True); shutil.copy(MC.OUT / "MS-pers" / "model.osim", od / "model.osim")
    with ProcessPoolExecutor(4) as ex:
        ev = list(ex.map(MM.ik, [("MS-MP", tr, W) for tr in MC.TESTS for W in (0, 0.03)]))
    with ProcessPoolExecutor(4) as ex:
        df = pd.DataFrame(list(ex.map(MC.evaluate, ev)))
    old = pd.read_csv(MC.OUT / "mocap_model.csv"); keep = old.variant.str.startswith("MS-") | old.variant.isin(["raw"])
    df = pd.concat([old[keep], df], ignore_index=True); df.to_csv(MC.OUT / "ms_compare.csv", index=False)
    cols = ["trial", "variant", "angle_rmse", "joint_true_mm", "femur_r_true_mm", "tibia_r_true_mm", "talus_r_true_mm", "toes_r_true_mm", "marker_true_mm"]
    print(df[cols].round(2).sort_values(["trial", "variant"]).to_string(index=False))
