# Part of the HiCal code release. Research-stage name: ik_hical_20261102.py (see docs/MODULE_MAP.md).
"""Option A: kinematically consistent HiCal by re-solving IK with the video markers PLUS coordinate tasks that pull the 18
evaluated angles toward the HiCal output.  Pilot on the two trials of Fig. 3 / Fig. S3 (subject3 squats1 + DJ1; HiCal series from
outputs/anim_20261102/<trial>_final.mot, calibration = one other trial per activity).
Objective per frame: sum_m w_m |marker_m - v0.3 marker_m|^2 (dataset video IK setup, weights 5-60, metres) + W * sum_c (q_c - q_c^HiCal)^2
(radians), W swept over WGRID; W = 0 reproduces the raw video IK.
Metrics per variant, all on the same video-scaled model:
  angles  : mean over 18 DOFs of RMSE vs mocap IK angles (paper-style per-trial value)
  joints  : mean 3-D distance of hip/knee/ankle/toe joint centres to the reference skeleton (mocap angles + raw video pelvis translation,
            as in the animation), per joint and pooled
  markers : unweighted RMS distance of the model markers to the v0.3 video markers (geometric consistency with the observations)
Variants: raw (V03OFF.mot), hical-posthoc (HiCal angles, raw translations), ik-W (this script).
Output: outputs/hical.positions.ik_coordinate_tasks/<trial>_W<W>.mot, summary.csv.  Usage: python -m hical.positions.ik_coordinate_tasks"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.figures.overlay as FO  # noqa: E402
import hical.core.model as H  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

ANIM = Path(f"{_hp.OUT}/anim_20261102"); OUT = Path(f"{_hp.OUT}/ik_hical_20261102"); OUT.mkdir(parents=True, exist_ok=True)
WGRID = [0, 0.03, 0.1, 0.3, 1, 3, 10, 100, 1000, 10000, 100000]; TRIALS = ["squats1", "DJ1"]
JOINTS = ["femur_r", "tibia_r", "talus_r", "toes_r", "femur_l", "tibia_l", "talus_l", "toes_l"]
MODEL = FO.V / FO.S / "model_v03.osim"; SETUP = DATA / FO.S / "OpenSimData/Video/HRNet/2-cameras/IK"


def solve(tr, W, tt):
    mot = OUT / f"{tr}_W{W}.mot"
    if mot.exists():
        return mot
    tool = osim.InverseKinematicsTool(str(SETUP / f"{tr}_setup_ik.xml")); m = osim.Model(str(MODEL)); tool.setModel(m)
    ts = tool.getIKTaskSet()
    if W > 0:
        for c in H.ROT:
            k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(float(W)); k.setValueType(osim.IKCoordinateTask.FromFile)
            ts.cloneAndAppend(k)
        tool.set_coordinate_file(str(ANIM / f"{tr}_final.mot"))
    tool.setMarkerDataFileName(str(FO.V / FO.S / tr / "V03OFF.trc")); tool.setStartTime(float(tt[0])); tool.setEndTime(float(tt[-1]))
    tool.setOutputMotionFileName(str(mot)); tool.set_report_errors(False); tool.setResultsDir(str(OUT)); tool.run()
    return mot


def pose_metrics(model, state, coords, mk_names, full, tm, mk):
    """full: {coord: (N,) degrees/metres} on the time grid tm; mk: {marker: (N,3) m}. Returns joint positions and marker RMS per frame."""
    MS = model.getMarkerSet(); B = model.getBodySet(); N = len(tm); P = {j: np.zeros((N, 3)) for j in JOINTS}; rms = np.zeros(N)
    for i in range(N):
        for c, v in full.items():
            co = coords.get(c)
            if co is not None:
                co.setValue(state, np.radians(v[i]) if co.getMotionType() == 1 else v[i], False)
        model.assemble(state); model.realizePosition(state)
        for j in JOINTS:
            P[j][i] = B.get(j).getPositionInGround(state).to_numpy()
        d = [np.linalg.norm(MS.get(n).getLocationInGround(state).to_numpy() - mk[n][i]) for n in mk_names if np.isfinite(mk[n][i]).all()]
        rms[i] = np.sqrt(np.mean(np.square(d)))
    return P, rms


def _solve(job):
    tr, W = job; solve(tr, W, read_mot(ANIM / f"{tr}_mocap.mot")["time"]); return job


def _eval(job):
    """one (trial, variant): metrics against the reference skeleton; every worker builds its own model."""
    tr, name = job
    model = osim.Model(str(MODEL)); state = model.initSystem(); cs = model.getCoordinateSet()
    coords = {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}
    ref = read_mot(ANIM / f"{tr}_mocap.mot"); tt = ref["time"][::STEP]; Y = np.stack([ref[c][::STEP] for c in H.ROT], 1)
    tv, MK = read_trc(FO.V / FO.S / tr / "V03OFF.trc"); MK = {n: np.stack([np.interp(tt, tv, v[:, k]) for k in range(3)], 1) for n, v in MK.items()}
    names = [n for n in MK if model.getMarkerSet().contains(n)]
    coord_names = [c for c in ref if c != "time" and c in coords and not c.endswith("_beta")]
    src = {"raw": FO.V / FO.S / tr / "V03OFF.mot", "hical-posthoc": ANIM / f"{tr}_final.mot"}.get(name) or OUT / f"{tr}_{name[3:]}.mot"
    v = read_mot(src); hc = read_mot(ANIM / f"{tr}_final.mot")
    Pref, _ = pose_metrics(model, state, coords, names, {c: ref[c][::STEP] for c in coord_names}, tt, MK)
    full = {c: np.interp(tt, v["time"], v[c]) for c in coord_names if c in v}
    X = np.stack([full[c] for c in H.ROT], 1); P, rms = pose_metrics(model, state, coords, names, full, tt, MK)
    dj = {j: float(np.linalg.norm(P[j] - Pref[j], axis=1).mean() * 1000) for j in JOINTS}
    return dict(trial=tr, variant=name, angle_rmse=float(np.sqrt(((X - Y) ** 2).mean(0)).mean()),
                joint_mm=float(np.mean(list(dj.values()))), marker_rms_mm=float(rms.mean() * 1000),
                dev_from_hical=float(np.sqrt(((X - np.stack([np.interp(tt, hc["time"], hc[c]) for c in H.ROT], 1)) ** 2).mean(0)).mean()),
                **{f"{j}_mm": v_ for j, v_ in dj.items()}, **{f"rmse_{c}": float(np.sqrt(((X[:, k] - Y[:, k]) ** 2).mean())) for k, c in enumerate(H.ROT)})


def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(14) as ex:
        list(ex.map(_solve, [(tr, W) for tr in TRIALS for W in WGRID]))
        rows = list(ex.map(_eval, [(tr, n) for tr in TRIALS for n in ["raw", "hical-posthoc"] + [f"ik-W{W}" for W in WGRID]]))
    df = pd.DataFrame(rows); df.to_csv(OUT / "summary.csv", index=False)
    print(df[["trial", "variant", "angle_rmse", "dev_from_hical", "joint_mm", "tibia_r_mm", "marker_rms_mm"]].round(2).to_string(index=False))


STEP = 2   # metrics on every 2nd frame (100 Hz grid -> 50 Hz)

if __name__ == "__main__":
    main()
