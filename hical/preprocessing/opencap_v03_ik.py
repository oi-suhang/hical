# Part of the HiCal code release. Research-stage name: v03off_run_20261018.py (see docs/MODULE_MAP.md).
"""Official-style v0.3 reproduction: v0.3 enhancer on the full released keypoint sequences (60 Hz from TRC
start, back to TRC times) for the static trial and dynamic trials; model re-scaled with the v0.3 static markers using the dataset's own
video scale setup (MarkerPlacer as configured); IK with the dataset's video IK setup. HRNet 2 cameras.
Output: outputs/v03off/<sub>/model_v03.osim, outputs/v03off/<sub>/<trial>/V03OFF.{trc,mot}"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
SRC = Path(f"{_hp.OUT}/pose2sim/opencap_ik_bias_correction_20261010")
OUT = Path(f"{_hp.OUT}/v03off")
KP = ["Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip", "RKnee", "LKnee", "RAnkle", "LAnkle",
      "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe", "RElbow", "LElbow", "RWrist", "LWrist"]


def enhance_full(trc_path, enh, h, mass):
    from scipy.interpolate import interp1d
    from hical.preprocessing.opencap_keypoint_errors import read_trc
    tv, M = read_trc(trc_path)
    tn = np.arange(tv[0], tv[-1] + 1e-9, 1 / 60.0); tn = tn[tn <= tv[-1]]
    kp = {k: interp1d(tv, M[k], axis=0)(tn) for k in KP}
    out = enh(kp, h, mass); m = (tv >= tn[0]) & (tv <= tn[-1])
    return tv[m], {r: interp1d(tn, v, axis=0)(tv[m]) for r, v in out.items()}


def process(s):
    import yaml
    from hical.preprocessing.opencap_v01_ik import write_trc
    from hical.preprocessing.marker_enhancer import MarkerEnhancer
    from hical.preprocessing.opencap_ideal_keypoints import DATA, MODEL_STEM, osim
    od = OUT / s; od.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load(open(DATA / s / "sessionMetadata.yaml")); h, mass = float(meta["height_m"]), float(meta["mass_kg"])
    enh = MarkerEnhancer("v0.3"); vdir = DATA / s / "OpenSimData/Video/HRNet/2-cameras"
    model = od / "model_v03.osim"
    if not model.exists():
        t, mk = enhance_full(DATA / s / "MarkerData/Video/HRNet/2-cameras/static1_videoAndMocap.trc", enh, h, mass)
        st = od / "static1_v03.trc"; write_trc(st, t, mk, 100)
        tool = osim.ScaleTool(str(vdir / "Model" / f"{MODEL_STEM}_setup_scale.xml"))
        tool.getGenericModelMaker().setModelFileName(str(vdir / "Model" / f"{MODEL_STEM}_generic.osim"))
        tool.getModelScaler().setMarkerFileName(str(st)); tool.getMarkerPlacer().setMarkerFileName(str(st))
        tool.getModelScaler().setOutputModelFileName(str(od / "model_v03_scaled_only.osim"))
        tool.getMarkerPlacer().setOutputModelFileName(str(model)); tool.getMarkerPlacer().setOutputMotionFileName(str(od / "static_v03.mot"))
        tool.setPathToSubject(""); tool.run()
        if not model.exists():
            raise RuntimeError(f"scaling failed {s}")
    for tdir in sorted((SRC / s).iterdir()):
        t = tdir.name; td = od / t; td.mkdir(exist_ok=True); mot = td / "V03OFF.mot"
        trc_in = DATA / s / "MarkerData/Video/HRNet/2-cameras" / f"{t}_videoAndMocap.trc"
        if mot.exists() or not trc_in.exists() or not (vdir / "IK" / f"{t}_setup_ik.xml").exists():
            continue
        tt, mk = enhance_full(trc_in, enh, h, mass); trc = td / "V03OFF.trc"; write_trc(trc, tt, mk, 100)
        tool = osim.InverseKinematicsTool(str(vdir / "IK" / f"{t}_setup_ik.xml")); m = osim.Model(str(model)); tool.setModel(m)
        tool.setMarkerDataFileName(str(trc)); tool.setOutputMotionFileName(str(mot)); tool.set_report_errors(False); tool.setResultsDir(str(td)); tool.run()
    print(s, "done", flush=True)


if __name__ == "__main__":
    subs = sys.argv[1:] or sorted(p.name for p in SRC.iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(process, subs))
    print("ALL DONE")
