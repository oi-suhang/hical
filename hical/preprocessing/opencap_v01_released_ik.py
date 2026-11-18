# Part of the HiCal code release. Research-stage name: f3t_run_20261018.py (see docs/MODULE_MAP.md).
"""RAW (rerun) and F3 (LOSO humerus k) IK on released v0.1 *_study
markers for HRNet 2/3/5 and OpenPose_default 2/3/5 camera configurations."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, f"{_hp.REPO}")
sys.path.insert(0, f"{_hp.REPO}")
SRC = Path(f"{_hp.OUT}/pose2sim/opencap_ik_bias_correction_20261010")
G0R = Path(f"{_hp.OUT}/g0r")
OUT = Path(f"{_hp.OUT}/f3t")
CFG = [("HRNet", "2-cameras"), ("HRNet", "3-cameras"), ("HRNet", "5-cameras"),
       ("OpenPose_default", "2-cameras"), ("OpenPose_default", "3-cameras"), ("OpenPose_default", "5-cameras")]


def f3_model(subject, det, cams, k):
    from hical.preprocessing.opencap_ideal_keypoints import DATA, osim
    out = OUT / "models" / f"{subject}_{det}_{cams}_F3.osim"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    src = glob.glob(str(DATA / subject / "OpenSimData/Video" / det / cams / "Model/*_scaled.osim"))[0]
    m = osim.Model(src); st = m.initSystem(); ss = osim.ScaleSet(); bs = m.getBodySet()
    for i in range(bs.getSize()):
        b = bs.get(i).getName(); sc = osim.Scale(); sc.setSegmentName(b)
        sc.setScaleFactors(osim.Vec3(1.0, k[b], 1.0) if b in k else osim.Vec3(1.0, 1.0, 1.0)); sc.setApply(True); ss.cloneAndAppend(sc)
    m.scale(st, ss, True); m.printToXML(str(out)); return out


def ik(subject, det, cams, trial, model_path, trc, mot):
    from hical.preprocessing.opencap_ideal_keypoints import DATA, osim
    tool = osim.InverseKinematicsTool(str(DATA / subject / "OpenSimData/Video" / det / cams / "IK" / f"{trial}_setup_ik.xml"))
    model = osim.Model(str(model_path)); tool.setModel(model)
    tool.setMarkerDataFileName(str(trc)); tool.setOutputMotionFileName(str(mot)); tool.set_report_errors(False); tool.setResultsDir(str(Path(mot).parent))
    tool.run()


def process(subject):
    import hical.preprocessing.opencap_humerus_scale as F3
    from hical.preprocessing.opencap_v01_ik import write_trc
    from hical.preprocessing.marker_enhancer import LOWER_V1, UPPER_V1
    from hical.preprocessing.opencap_ideal_keypoints import DATA
    from hical.preprocessing.opencap_keypoint_errors import read_trc
    k = F3.k_loso(subject, F3.ratios()); resp = LOWER_V1[1] + UPPER_V1[1]
    for det, cams in CFG:
        mdir = DATA / subject / "OpenSimData/Video" / det / cams / "Model"
        if not mdir.exists():
            continue
        f3m = f3_model(subject, det, cams, k); raw_m = glob.glob(str(mdir / "*_scaled.osim"))[0]
        for tdir in sorted((SRC / subject).iterdir()):
            t = tdir.name; od = OUT / subject / t; od.mkdir(parents=True, exist_ok=True); tag = f"{det}_{cams}"
            setup = DATA / subject / "OpenSimData/Video" / det / cams / "IK" / f"{t}_setup_ik.xml"
            rel = DATA / subject / "MarkerData/Video" / det / cams / f"{t}_videoAndMocap.trc"
            if not setup.exists() or not rel.exists():
                continue
            if (det, cams) == ("HRNet", "2-cameras") and (G0R / subject / t / "A1.trc").exists():
                trc = G0R / subject / t / "A1.trc"
            else:
                trc = od / f"{tag}_v01.trc"
                if not trc.exists():
                    tv, M = read_trc(rel)
                    if not all(r in M for r in resp):
                        continue
                    write_trc(trc, tv, {r: M[r] for r in resp}, 100)
            for cond, mp in (("RAW", raw_m), ("F3", f3m)):
                mot = od / f"{tag}_{cond}.mot"
                if not mot.exists():
                    ik(subject, det, cams, t, mp, trc, mot)
        print(subject, det, cams, "k", {b: round(v, 4) for b, v in k.items()}, flush=True)


if __name__ == "__main__":
    subs = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(process, subs))
    print("ALL DONE")
