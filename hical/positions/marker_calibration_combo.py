# Part of the HiCal code release. Research-stage name: marker_cal_combo_20261102.py (see docs/MODULE_MAP.md).
"""Combination pilot: marker-level calibration (geometry/scaling, hical.positions.marker_calibration) + HiCal angles as IK
coordinate tasks (as hical.positions.ik_coordinate_tasks).  For M-pers and M-act: IK on the corrected markers with the re-scaled model, plus coordinate
tasks pulling the 18 evaluated angles toward the HiCal output (outputs/anim_20261102/<trial>_final.mot; HiCal was fitted on the RAW
pipeline angles, not re-trained for the corrected pipeline), weight W swept.
Output: outputs/marker_cal_20261102/<variant>/<trial>_hc_W<W>.mot, combo.csv.  Usage: python -m hical.positions.marker_calibration_combo"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.marker_calibration as MC  # noqa: E402

K, H, osim, read_mot = MC.K, MC.H, MC.osim, MC.read_mot
VARS = ["M-pers", "M-act"]; WGRID = [0.03, 0.1, 0.3, 1, 3, 10]


def solve(job):
    v, tr, W = job; od = MC.OUT / v; mot = od / f"{tr}_hc_W{W}.mot"
    if not mot.exists():
        tt = read_mot(K.ANIM / f"{tr}_mocap.mot")["time"]
        tool = osim.InverseKinematicsTool(str(K.SETUP / f"{tr}_setup_ik.xml")); m = osim.Model(str(od / "model.osim")); tool.setModel(m)
        ts = tool.getIKTaskSet()
        for c in H.ROT:
            k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(float(W)); k.setValueType(osim.IKCoordinateTask.FromFile); ts.cloneAndAppend(k)
        tool.set_coordinate_file(str(K.ANIM / f"{tr}_final.mot"))
        tool.setMarkerDataFileName(str(od / f"{tr}.trc")); tool.setStartTime(float(tt[0])); tool.setEndTime(float(tt[-1]))
        tool.setOutputMotionFileName(str(mot)); tool.set_report_errors(False); tool.setResultsDir(str(od)); tool.run()
    return (tr, f"{v} + HiCal W{W}", mot, od / "model.osim")


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        ev = list(ex.map(solve, [(v, tr, W) for v in VARS for tr in MC.TESTS for W in WGRID]))
    with ProcessPoolExecutor(8) as ex:
        df = pd.DataFrame(list(ex.map(MC.evaluate, ev)))
    base = pd.read_csv(MC.OUT / "pilot.csv"); df = pd.concat([base, df], ignore_index=True); df.to_csv(MC.OUT / "combo.csv", index=False)
    print(df[["trial", "variant", "angle_rmse", "joint_true_mm", "tibia_r_true_mm", "marker_true_mm"]].round(2).sort_values(["trial", "variant"]).to_string(index=False))
