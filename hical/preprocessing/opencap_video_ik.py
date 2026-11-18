# Part of the HiCal code release. Research-stage name: opencap_ik_bias_correction_20261010.py (see docs/MODULE_MAP.md).
"""OpenSim IK joint-angle effect of keypoint bias correction (OpenCap LabValidation).

Pipeline per subject x dynamic trial (HRNet, 2 cameras):
  keypoints -> v0.3 marker enhancer (PyTorch port, Keras parity 2.4e-7)
  -> OpenSim IK with the dataset's own video IK setup (weights, time window)
     on the dataset's video-scaled model -> joint angles vs mocap IK.
Conditions (keypoint input):
  REAL        triangulated video keypoints (baseline)
  REAL_LOSO   REAL minus a leave-one-subject-out bias, defined in a body frame built
              from the subject's own REAL keypoints (no ground truth at test time);
              bias = mean over other subjects' trials of the same keypoint and action
  IDEAL       mocap-IK forward-kinematics keypoints (upper bound, no keypoint error)
Also reported: STORED = OpenCap's released video IK (original enhancer), rotational DOFs.
Scaling is fixed (released video-scaled model) for all conditions.
"""

from __future__ import annotations
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(_hp.OUT) / "pose2sim" / "opencap_ik_bias_correction_20261010"
FS = 60.0
ROT = ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
       "knee_angle_r", "ankle_angle_r", "subtalar_angle_r", "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
       "knee_angle_l", "ankle_angle_l", "subtalar_angle_l", "lumbar_extension", "lumbar_bending", "lumbar_rotation"]
TRANS = ["pelvis_tx", "pelvis_ty", "pelvis_tz"]
MODEL = "LaiArnoldModified2017_poly_withArms_weldHand_scaled.osim"


def body_frames(kp):
    o = kp["midHip"]
    x = kp["RHip"] - kp["LHip"]; x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = kp["Neck"] - o; y = y - (y * x).sum(1, keepdims=True) * x; y = y / np.linalg.norm(y, axis=1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], 1)


def load_trial(subject, trial):
    from hical.preprocessing.opencap_ideal_keypoints import DATA, ideal_keypoints
    from hical.preprocessing.opencap_keypoint_errors import KEYPOINTS, read_trc
    path = DATA / subject / "MarkerData" / "Video" / "HRNet" / "2-cameras" / f"{trial}_videoAndMocap.trc"
    if not path.exists():
        return None
    t_ik, ideal = ideal_keypoints(subject, trial, KEYPOINTS)
    t_v, trc = read_trc(path)
    idx = np.array([int(np.argmin(np.abs(t_v - t))) for t in t_ik])
    if np.any(np.abs(t_v[idx] - t_ik) > 1e-3) or len(t_ik) < 60:
        return None
    real = {k: trc[k][idx] for k in KEYPOINTS}
    if not all(np.isfinite(v).all() for v in real.values()):
        return None
    return t_ik, ideal, real


def write_trc(path, t, markers):
    names = list(markers)
    with open(path, "w") as f:
        f.write(f"PathFileType\t4\t(X/Y/Z)\t{path.name}\n")
        f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        f.write(f"{FS}\t{FS}\t{len(t)}\t{len(names)}\tmm\t{FS}\t1\t{len(t)}\n")
        f.write("Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t\n")
        f.write("\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(len(names))) + "\n\n")
        for i, ti in enumerate(t):
            vals = "\t".join(f"{1000 * markers[n][i, j]:.5f}" for n in names for j in range(3))
            f.write(f"{i + 1}\t{ti:.6f}\t{vals}\n")


def read_mot(path):
    lines = open(path).read().splitlines()
    h = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    cols = lines[h + 1].split()
    data = np.array([[float(v) for v in l.split()] for l in lines[h + 2:] if l.strip()])
    return {c: data[:, i] for i, c in enumerate(cols)}


def run_ik(subject, trial, trc_path, out_mot):
    from hical.preprocessing.opencap_ideal_keypoints import DATA, osim
    vdir = DATA / subject / "OpenSimData" / "Video" / "HRNet" / "2-cameras"
    tool = osim.InverseKinematicsTool(str(vdir / "IK" / f"{trial}_setup_ik.xml"))
    model = osim.Model(str(vdir / "Model" / MODEL))
    tool.setModel(model)
    tool.setMarkerDataFileName(str(trc_path))
    tool.setOutputMotionFileName(str(out_mot))
    tool.set_report_errors(False)
    tool.setResultsDir(str(out_mot.parent))
    tool.run()


def angle_errors(mot_path, ref, t_ref, rot_only=False):
    est = read_mot(mot_path)
    out = {}
    for c in ROT + ([] if rot_only else TRANS):
        if c not in est or c not in ref:
            continue
        lo, hi = max(est["time"][0], t_ref[0]), min(est["time"][-1], t_ref[-1])
        m = (t_ref >= lo) & (t_ref <= hi)
        e = np.interp(t_ref[m], est["time"], est[c]) - ref[c][m]
        scale = 1000.0 if c in TRANS else 1.0
        out[c] = float(np.sqrt(np.mean(e ** 2)) * scale)
    return out


def process_subject(args):
    subject, biases = args
    import yaml
    from scipy.interpolate import interp1d
    from hical.preprocessing.marker_enhancer import MarkerEnhancer
    from hical.preprocessing.opencap_ideal_keypoints import DATA
    from hical.preprocessing.opencap_keypoint_errors import KEYPOINTS, action_of
    enhancer = MarkerEnhancer("v0.3")
    meta = yaml.safe_load(open(DATA / subject / "sessionMetadata.yaml"))
    h, mass = float(meta["height_m"]), float(meta["mass_kg"])
    rows = []
    trials = sorted(p.stem for p in (DATA / subject / "OpenSimData" / "Mocap" / "IK").glob("*.mot") if not p.stem.startswith("static"))
    for trial in trials:
        loaded = load_trial(subject, trial)
        if loaded is None or not (DATA / subject / "OpenSimData" / "Video" / "HRNet" / "2-cameras" / "IK" / f"{trial}_setup_ik.xml").exists():
            continue
        t_ik, ideal, real = loaded
        act = action_of(trial)
        R = body_frames(real)
        corr = {}
        for k in KEYPOINTS:
            others = [b for (s, kk, a), b in biases.items() if s != subject and kk == k and a == act]
            pred = np.mean(others, 0) / 1000.0 if others else np.zeros(3)
            corr[k] = real[k] - np.einsum("tji,j->ti", R, pred)  # body -> lab: R^T b
        ref = read_mot(DATA / subject / "OpenSimData" / "Mocap" / "IK" / f"{trial}.mot")
        tn = np.arange(t_ik[0], t_ik[-1] - 1e-9, 1 / FS)
        tdir = OUT / subject / trial
        tdir.mkdir(parents=True, exist_ok=True)
        for cond, kp in (("REAL", real), ("REAL_LOSO", corr), ("IDEAL", ideal)):
            kp60 = {k: interp1d(t_ik, kp[k], axis=0)(tn) for k in KEYPOINTS}
            markers = enhancer(kp60, h, mass)
            trc = tdir / f"{cond}.trc"
            write_trc(trc, tn, markers)
            mot = tdir / f"{cond}.mot"
            run_ik(subject, trial, trc, mot)
            rows.append({"subject": subject, "trial": trial, "action": act, "condition": cond,
                         **angle_errors(mot, ref, ref["time"])})
        stored = DATA / subject / "OpenSimData" / "Video" / "HRNet" / "2-cameras" / "IK" / f"{trial}.mot"
        if stored.exists():
            rows.append({"subject": subject, "trial": trial, "action": act, "condition": "STORED_OPENCAP",
                         **angle_errors(stored, ref, ref["time"], rot_only=True)})
        print(subject, trial, flush=True)
    return rows


def collect_biases():
    """Per (subject, keypoint, action): mean body-frame bias (mm) over that subject's trials, REAL-keypoint frame."""
    from hical.preprocessing.opencap_ideal_keypoints import DATA
    from hical.preprocessing.opencap_keypoint_errors import KEYPOINTS, action_of
    acc = {}
    for subject in sorted(p.name for p in DATA.glob("subject*")):
        for p in sorted((DATA / subject / "OpenSimData" / "Mocap" / "IK").glob("*.mot")):
            if p.stem.startswith("static"):
                continue
            loaded = load_trial(subject, p.stem)
            if loaded is None:
                continue
            _, ideal, real = loaded
            R = body_frames(real)
            for k in KEYPOINTS:
                eb = np.einsum("tij,tj->ti", R, 1000 * (real[k] - ideal[k])).mean(0)
                acc.setdefault((subject, k, action_of(p.stem)), []).append(eb)
    return {key: np.mean(v, 0) for key, v in acc.items()}


def main():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    biases = collect_biases()
    print("biases", len(biases), f"t={time.time() - t0:.0f}s", flush=True)
    from hical.preprocessing.opencap_ideal_keypoints import DATA
    subjects = sorted(p.name for p in DATA.glob("subject*"))
    rows = []
    with ProcessPoolExecutor(min(6, len(subjects))) as ex:
        for r in ex.map(process_subject, [(s, biases) for s in subjects]):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "trial_dof_rmse.csv", index=False)
    df["rot_mean_deg"] = df[ROT].mean(1)
    df["trans_mean_mm"] = df[TRANS].mean(1)
    subj = df.groupby(["condition", "subject"])[["rot_mean_deg", "trans_mean_mm"] + ROT].mean()
    summary = subj.groupby("condition").mean()
    by_action = df.groupby(["condition", "action"])["rot_mean_deg"].mean().unstack()
    a = subj.xs("REAL", level="condition")["rot_mean_deg"]
    b = subj.xs("REAL_LOSO", level="condition")["rot_mean_deg"]
    d = a - b
    boots = [np.random.default_rng(i).choice(d.values, len(d)).mean() for i in range(5000)]
    res = {"real_rot_mean_deg": float(a.mean()), "loso_rot_mean_deg": float(b.mean()),
           "improvement_deg": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "subjects_improved": int((d > 0).sum()), "subjects": int(len(d)), "elapsed_s": time.time() - t0}
    summary.to_csv(OUT / "summary_subject_macro.csv"); by_action.to_csv(OUT / "by_action_rot_mean.csv")
    json.dump(res, open(OUT / "decision.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(summary[["rot_mean_deg", "trans_mean_mm"]].round(2).to_string())
    print(summary[ROT].T.round(2).to_string())
    print(by_action.round(2).to_string())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
