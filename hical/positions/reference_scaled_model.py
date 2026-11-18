# Part of the HiCal code release. Research-stage name: mocap_model_20261102.py (see docs/MODULE_MAP.md).
"""Mocap-scaled body model for the video IK.  In the HiCal use case the new user is calibrated once WITH mocap, so the
mocap-scaled model of that person exists.  Here the video pipeline keeps the dataset video scale setup but replaces the measurement-based
scaling by the mocap model's own body scale factors ("manualScale"; factors read from the mocap model's geometry scale factors), so segment
sizes and joint-centre locations equal the mocap model's; MarkerPlacer then places the 43 video "_study" markers from the video static trial.
Variants (subject3, squats1 + DJ1): MS-raw (uncorrected video markers), MS-pers (personal marker calibration, M-pers trc files), each alone
and + HiCal coordinate tasks W = 0.03.  Evaluated as hical.positions.marker_calibration.evaluate (truth = mocap-scaled model + mocap IK).
Output: outputs/marker_cal_20261102/MS-<x>/..., mocap_model.csv.  Usage: python -m hical.positions.reference_scaled_model"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.marker_calibration as MC  # noqa: E402

K, H, osim, read_mot, DATA = MC.K, MC.H, MC.osim, MC.read_mot, MC.DATA
S = MC.TEST_S; MOC = DATA / S / "OpenSimData/Mocap"; VDIR = DATA / S / "OpenSimData/Video/HRNet/2-cameras"
STATIC = {"MS-raw": MC.V / S / "static1_v03.trc", "MS-pers": MC.OUT / "M-pers" / "static.trc"}
DYN = {"MS-raw": lambda tr: MC.V / S / tr / "V03OFF.trc", "MS-pers": lambda tr: MC.OUT / "M-pers" / f"{tr}.trc",
       "MS-MP": lambda tr: MC.OUT / "MP-pers" / f"{tr}.trc"}      # pose-dependent markers on the MS-pers model (hical.positions.fixed_geometry_comparison)


def scale_factors(model_path):
    m = osim.Model(str(model_path)); out = {}
    for i in range(m.getBodySet().getSize()):
        b = m.getBodySet().get(i)
        if b.getPropertyByName("attached_geometry").size():
            out[b.getName()] = b.get_attached_geometry(0).get_scale_factors().to_numpy()
    return out


def build(name):
    od = MC.OUT / name; od.mkdir(exist_ok=True)
    gen = VDIR / "Model" / f"{MC.MODEL_STEM}_generic.osim"; g0 = scale_factors(gen); sm = scale_factors(next((MOC / "Model").glob("*_scaled.osim")))
    sf = {b: sm[b] / g0[b] for b in sm if b in g0}     # generic geometry carries its own display scale -> body factor = ratio
    xml = "".join(f'<Scale name="{b}"><scales> {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}</scales><segment>{b}</segment><apply>true</apply></Scale>' for b, v in sf.items())
    (od / "mocap_scales.xml").write_text(f'<?xml version="1.0" encoding="UTF-8" ?><OpenSimDocument Version="40000"><ScaleSet name="mocap"><objects>{xml}'
                                          f'</objects><groups /></ScaleSet></OpenSimDocument>')
    tool = osim.ScaleTool(str(VDIR / "Model" / f"{MC.MODEL_STEM}_setup_scale.xml")); tool.getGenericModelMaker().setModelFileName(str(gen))
    msc = tool.getModelScaler(); order = osim.ArrayStr(); order.append("manualScale"); msc.setScalingOrder(order); msc.setScaleSetFile(str(od / "mocap_scales.xml"))
    msc.setMarkerFileName(str(STATIC[name])); tool.getMarkerPlacer().setMarkerFileName(str(STATIC[name]))
    msc.setOutputModelFileName(str(od / "model_scaled_only.osim")); tool.getMarkerPlacer().setOutputModelFileName(str(od / "model.osim"))
    tool.getMarkerPlacer().setOutputMotionFileName(str(od / "static.mot")); tool.setPathToSubject(""); tool.run()
    m = osim.Model(str(od / "model.osim")); mm = osim.Model(str(next((MOC / "Model").glob("*_scaled.osim"))))
    hip = lambda x: x.getJointSet().get("hip_r").get_frames(0).get_translation().to_numpy() * 1000
    print(name, "hip_r offset video-model", hip(m).round(1), "mocap model", hip(mm).round(1), flush=True)
    return name


def ik(job):
    name, tr, W = job; od = MC.OUT / name; mot = od / (f"{tr}.mot" if W == 0 else f"{tr}_hc_W{W}.mot")
    if not mot.exists():
        tt = read_mot(K.ANIM / f"{tr}_mocap.mot")["time"]
        tool = osim.InverseKinematicsTool(str(K.SETUP / f"{tr}_setup_ik.xml")); m = osim.Model(str(od / "model.osim")); tool.setModel(m)
        if W > 0:
            ts = tool.getIKTaskSet()
            for c in H.ROT:
                k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(float(W)); k.setValueType(osim.IKCoordinateTask.FromFile); ts.cloneAndAppend(k)
            tool.set_coordinate_file(str(K.ANIM / f"{tr}_final.mot"))
        tool.setMarkerDataFileName(str(DYN[name](tr))); tool.setStartTime(float(tt[0])); tool.setEndTime(float(tt[-1]))
        tool.setOutputMotionFileName(str(mot)); tool.set_report_errors(False); tool.setResultsDir(str(od)); tool.run()
    return (tr, name if W == 0 else f"{name} + HiCal W{W}", mot, od / "model.osim")


if __name__ == "__main__":
    for n in STATIC:
        build(n)
    with ProcessPoolExecutor(8) as ex:
        ev = list(ex.map(ik, [(n, tr, W) for n in STATIC for tr in MC.TESTS for W in (0, 0.03)]))
    with ProcessPoolExecutor(6) as ex:
        df = pd.DataFrame(list(ex.map(MC.evaluate, ev)))
    old = pd.read_csv(MC.OUT / "combo.csv"); keep = old.variant.isin(["raw", "hical+IK W0.03", "M-pers", "M-pers + HiCal W0.03"])
    df = pd.concat([old[keep], df], ignore_index=True); df.to_csv(MC.OUT / "mocap_model.csv", index=False)
    print(df[["trial", "variant", "angle_rmse", "joint_true_mm", "femur_r_true_mm", "tibia_r_true_mm", "talus_r_true_mm", "marker_true_mm"]].round(2)
          .sort_values(["trial", "variant"]).to_string(index=False))
