# Part of the HiCal code release. Research-stage name: sumedi_ik_20261019.py (see docs/MODULE_MAP.md).
"""SUMediPose video and mocap kinematics with the OpenCap toolchain.
Coordinates: WCS is left-handed (y up, subject faces -z, +x = subject's left) -> OpenSim right-handed metres
(x forward = -z, y up, z right = -x).
Video: triangulated Halpe26 (outputs/sumedi/tri) -> uniform 60 Hz (linear gap fill) -> 12 Hz low-pass -> v0.3 enhancer ->
       scale (OpenCap video setup, static = first 1 s of squat A3D1) -> IK (OpenCap video IK setup).
Mocap: Plug-in-Gait markers mapped to OpenCap mocap names -> scale (OpenCap mocap setup, same static window) -> IK.
Output outputs/sumedi/ik/S<s>/<trial>_{video_2cam,video_3cam,mocap}.mot"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
TRI = Path(f"{_hp.OUT}/sumedi/tri"); OUT = Path(f"{_hp.OUT}/" + ("sumedi_synth/ik" if __import__("os").environ.get("HICAL_SRC") == "synth" else "sumedi/ik"))
REF = Path(f"{_hp.OPENCAP}/subject2/OpenSimData")
VID, MOC = REF / "Video/HRNet/2-cameras", REF / "Mocap"
SUBS = [1, 3, 6, 7, 11, 13, 17, 19, 24, 25]; TRIALS = [f"A{a}D{d}" for a in (1, 3, 8) for d in (1, 2)]; FS = 60.0
if __import__("os").environ.get("SUMEDI_SET") == "full":     # all subjects with video, repetitions D1-D3 (missing trials skipped)
    SUBS = [s for s in range(1, 29) if s not in (5, 10, 22)]; TRIALS = [f"A{a}D{d}" for a in (1, 3, 8) for d in (1, 2, 3)]
H26 = {"Neck": 18, "RShoulder": 6, "LShoulder": 5, "RHip": 12, "LHip": 11, "midHip": 19, "RKnee": 14, "LKnee": 13, "RAnkle": 16,
       "LAnkle": 15, "RHeel": 25, "LHeel": 24, "RSmallToe": 23, "LSmallToe": 22, "RBigToe": 21, "LBigToe": 20, "RElbow": 8,
       "LElbow": 7, "RWrist": 10, "LWrist": 9}
PIG = {"C7": "C7", "RSHO": "R_Shoulder", "LSHO": "L_Shoulder", "RASI": "r.ASIS", "LASI": "L.ASIS", "RPSI": "r.PSIS", "LPSI": "L.PSIS",
       "RHJC": "R_HJC", "LHJC": "L_HJC", "RKNE": "r_knee", "MKNER": "r_mknee", "LKNE": "L_knee", "MKNEL": "L_mknee", "RANK": "r_ankle",
       "RMMED": "r_mankle", "LANK": "L_ankle", "LMMED": "L_mankle", "RTOE": "r_toe", "LTOE": "L_toe", "RHEE": "r_calc", "LHEE": "L_calc",
       "R_Foot_Out": "r_5meta", "L_Foot_Out": "L_5meta", "RELB": "R_elbow_lat", "MElbowR": "R_elbow_med", "LELB": "L_elbow_lat",
       "MElbowL": "L_elbow_med", "RWRA": "R_wrist_radius", "RWRB": "R_wrist_ulna", "LWRA": "L_wrist_radius", "LWRB": "L_wrist_ulna"}
STATIC = ("A3D1", 0, 60)          # static window: first 1 s of the squat trial (A8D1 when a subject has no squat video, e.g. S2)


def to_os(X):
    return np.stack([-X[..., 2], X[..., 1], -X[..., 0]], -1) / 1000.0


def fill(idx, X, grid):
    """linear gap fill on a uniform frame grid; returns (len(grid), ...) with NaN where a series has <2 valid samples."""
    out = np.full((len(grid),) + X.shape[1:], np.nan); flat = X.reshape(len(X), -1); of = out.reshape(len(grid), -1)
    for k in range(flat.shape[1]):
        ok = np.isfinite(flat[:, k])
        if ok.sum() >= 2:
            of[:, k] = np.interp(grid, idx[ok], flat[ok, k])
    return out


def lowpass(X, fc=12.0):
    b, a = butter(4, fc / (FS / 2)); flat = X.reshape(len(X), -1).copy()
    for k in range(flat.shape[1]):
        if np.isfinite(flat[:, k]).all() and len(flat) > 15:
            flat[:, k] = filtfilt(b, a, flat[:, k])
    return flat.reshape(X.shape)


def wcs_markers(s, tr):
    d = json.loads(zipfile.ZipFile(f"{_hp.SUMEDI}/WCS/S{s}.zip").read(f"S{s}{tr}.json")); ids = d[0]["point_ids"]
    n = max(f["frame_num"] for f in d) + 1; X = np.full((n, len(ids), 3), np.nan)
    for f in d:
        X[f["frame_num"]] = [p if p is not None else [np.nan] * 3 for p in f["xyz"]]
    grid = np.arange(n, dtype=float); X = fill(grid[np.isfinite(X).any((1, 2))], X[np.isfinite(X).any((1, 2))], grid)
    return grid, {PIG[p]: to_os(X[:, ids.index(p)]) for p in PIG if p in ids}


def scale(setup_dir, trc, t0, t1, mass, out):
    from hical.preprocessing.opencap_ideal_keypoints import MODEL_STEM, osim
    tool = osim.ScaleTool(str(setup_dir / "Model" / f"{MODEL_STEM}_setup_scale.xml")); tool.setSubjectMass(mass)
    tool.getGenericModelMaker().setModelFileName(str(setup_dir / "Model" / f"{MODEL_STEM}_generic.osim"))
    tr = osim.ArrayDouble(); tr.append(t0); tr.append(t1)
    for x in (tool.getModelScaler(), tool.getMarkerPlacer()):
        x.setMarkerFileName(str(trc)); x.setTimeRange(tr)
    tool.getModelScaler().setOutputModelFileName(str(out.with_name(out.stem + "_scaledonly.osim")))
    tool.getMarkerPlacer().setOutputModelFileName(str(out)); tool.getMarkerPlacer().setOutputMotionFileName(str(out.with_suffix(".static.mot")))
    tool.setPathToSubject(""); tool.run()
    return out.exists()


def ik(setup_xml, model, trc, t0, t1, mot):
    from hical.preprocessing.opencap_ideal_keypoints import osim
    tool = osim.InverseKinematicsTool(str(setup_xml)); m = osim.Model(str(model)); tool.setModel(m)
    tool.setMarkerDataFileName(str(trc)); tool.setStartTime(t0); tool.setEndTime(t1); tool.setOutputMotionFileName(str(mot))
    tool.set_report_errors(False); tool.setResultsDir(str(mot.parent)); tool.run()


def process(s):
    import pandas as pd
    from hical.preprocessing.opencap_v01_ik import write_trc
    from hical.preprocessing.marker_enhancer import MarkerEnhancer
    od = OUT / f"S{s}"; od.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(f"{_hp.SUMEDI_META}/subject_info.tab", sep=None, engine="python").set_index("subject").loc[f"S{s}"]
    h, mass = float(info.height) / 100.0, float(info.weight); enh = MarkerEnhancer("v0.3")
    # ---------- mocap ----------
    have = set(zipfile.ZipFile(f"{_hp.SUMEDI}/WCS/S{s}.zip").namelist())
    trials = [tr for tr in TRIALS if f"S{s}{tr}.json" in have and (TRI / f"S{s}{tr}_2cam.npz").exists()]
    mtrc = {}
    for tr in trials:
        grid, M = wcs_markers(s, tr); f = od / f"{tr}_mocap.trc"
        if not f.exists():
            write_trc(f, grid / FS, M, 60)
        mtrc[tr] = (f, grid)
    st, a, b = STATIC
    if st not in mtrc:
        st = "A8D1"
    mm = od / "model_mocap.osim"
    if not mm.exists():
        scale(MOC, mtrc[st][0], a / FS, (b - 1) / FS, mass, mm)
    for tr in trials:
        mot = od / f"{tr}_mocap.mot"
        if not mot.exists():
            g = mtrc[tr][1]; ik(MOC / "IK/DJ1_setup_ik.xml", mm, mtrc[tr][0], g[0] / FS, g[-1] / FS, mot)
    # ---------- video ----------
    for cs in ("2cam", "3cam"):
        vtrc = {}
        for tr in trials:
            if not (TRI / f"S{s}{tr}_{cs}.npz").exists():
                continue
            z = np.load(TRI / f"S{s}{tr}_{cs}.npz"); idx, X = z["idx"].astype(float), z["X"]
            if len(idx) < 30:
                continue
            grid = np.arange(idx.min(), idx.max() + 1); Xg = lowpass(fill(idx, X, grid))
            kp = {n: to_os(Xg[:, j]) for n, j in H26.items()}
            if any(not np.isfinite(v).all() for v in kp.values()):
                print(f"S{s} {tr} {cs}: missing keypoint series, skipped", flush=True); continue
            f = od / f"{tr}_video_{cs}.trc"
            if not f.exists():                                       # existing enhancer outputs are kept (reproducibility of earlier runs)
                mk = enh(kp, h, mass); write_trc(f, grid / FS, mk, 60)
            vtrc[tr] = (f, grid)
        if st not in vtrc:
            continue
        vm = od / f"model_video_{cs}.osim"
        if not vm.exists():
            g = vtrc[st][1]; a2 = max(a, g[0]); scale(VID, vtrc[st][0], a2 / FS, (a2 + 59) / FS, mass, vm)
        for tr, (f, g) in vtrc.items():
            mot = od / f"{tr}_video_{cs}.mot"
            if not mot.exists():
                ik(VID / "IK/DJ1_setup_ik.xml", vm, f, g[0] / FS, g[-1] / FS, mot)
    print("S", s, "done", flush=True)


if __name__ == "__main__":
    subs = [int(x) for x in sys.argv[1:]] or SUBS
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(process, subs))
    print("ALL DONE")
