# Part of the HiCal code release. Research-stage name: ik_hical_truth_20261102.py (see docs/MODULE_MAP.md).
"""Truth-based position check for the IK re-solve. The earlier position metrics compared against (a) the v0.3 video markers
(themselves biased estimates) and (b) a reference skeleton = mocap angles on the video model with the raw pelvis translation. Here every
variant is compared with MEASURED truth in the lab frame (the videoAndMocap TRCs are already in the mocap frame):
  joint_true_mm : hip/knee/ankle/toe joint centres of the video model (each variant) vs those of the mocap-scaled model driven by the
                  mocap IK (includes a constant model-scaling difference shared by all variants)
  marker_true_mm: RMS distance of the video-model markers to the MEASURED mocap markers with the same name (video name minus "_study")
  marker_video_mm: RMS distance to the v0.3 video markers (what IK minimises)
Output: outputs/hical.positions.ik_coordinate_tasks/truth.csv.  Usage: python -m hical.positions.ik_truth"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.positions.ik_coordinate_tasks as K  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

VARS = ["raw", "hical-posthoc"] + [f"ik-W{w}" for w in (0.03, 0.1, 0.3, 1, 10)]
MOC = DATA / K.FO.S / "OpenSimData/Mocap"; STEP = 2


def model_of(path):
    m = osim.Model(str(path)); st = m.initSystem(); cs = m.getCoordinateSet()
    return m, st, {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}


def poses(m, st, co, v, tt, markers):
    """joint centres (N,J,3) and model marker positions {name: (N,3)} for coordinate file v on grid tt."""
    cols = [c for c in v if c != "time" and c in co and not c.endswith("_beta")]; full = {c: np.interp(tt, v["time"], v[c]) for c in cols}
    B = m.getBodySet(); MS = m.getMarkerSet(); P = np.zeros((len(tt), len(K.JOINTS), 3)); MK = {n: np.zeros((len(tt), 3)) for n in markers}
    for i in range(len(tt)):
        for c in cols:
            co[c].setValue(st, np.radians(full[c][i]) if co[c].getMotionType() == 1 else full[c][i], False)
        m.assemble(st); m.realizePosition(st)
        P[i] = [B.get(j).getPositionInGround(st).to_numpy() for j in K.JOINTS]
        for n in markers:
            MK[n][i] = MS.get(n).getLocationInGround(st).to_numpy()
    return P, MK


def job(a):
    tr, name = a
    tt = read_mot(K.ANIM / f"{tr}_mocap.mot")["time"][::STEP]
    mm, ms, mc = model_of(next((MOC / "Model").glob("*_scaled.osim")))
    Ptrue, _ = poses(mm, ms, mc, read_mot(MOC / "IK" / f"{tr}.mot"), tt, [])
    vm, vs, vc = model_of(K.MODEL)
    tv, VMK = read_trc(K.FO.V / K.FO.S / tr / "V03OFF.trc"); tm, TMK = read_trc(DATA / K.FO.S / "MarkerData/Mocap" / f"{tr}.trc")
    names = [n for n in VMK if vm.getMarkerSet().contains(n)]; pair = {n: n.replace("_study", "") for n in names if n.replace("_study", "") in TMK}
    src = {"raw": K.FO.V / K.FO.S / tr / "V03OFF.mot", "hical-posthoc": K.ANIM / f"{tr}_final.mot"}.get(name) or K.OUT / f"{tr}_{name[3:]}.mot"
    P, MK = poses(vm, vs, vc, read_mot(src), tt, names)
    iv = lambda t, X: np.stack([np.interp(tt, t, X[:, k]) for k in range(3)], 1)
    dv = np.stack([np.linalg.norm(MK[n] - iv(tv, VMK[n]), axis=1) for n in names], 1)
    dt = np.stack([np.linalg.norm(MK[n] - iv(tm, TMK[t]), axis=1) for n, t in pair.items()], 1)
    dj = np.linalg.norm(P - Ptrue, axis=2) * 1000
    return dict(trial=tr, variant=name, joint_true_mm=float(np.nanmean(dj)), **{f"{j}_true_mm": float(np.nanmean(dj[:, k])) for k, j in enumerate(K.JOINTS)},
                marker_true_mm=float(np.sqrt(np.nanmean(dt ** 2)) * 1000), marker_video_mm=float(np.sqrt(np.nanmean(dv ** 2)) * 1000), n_pair=len(pair))


if __name__ == "__main__":
    with ProcessPoolExecutor(14) as ex:
        df = pd.DataFrame(list(ex.map(job, [(tr, v) for tr in K.TRIALS for v in VARS])))
    df.to_csv(K.OUT / "truth.csv", index=False)
    print(df[["trial", "variant", "joint_true_mm", "tibia_r_true_mm", "talus_r_true_mm", "marker_true_mm", "marker_video_mm", "n_pair"]].round(2).to_string(index=False))
