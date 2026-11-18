# Part of the HiCal code release. Research-stage name: opencap_keypoint_error_structure_20261010.py (see docs/MODULE_MAP.md).
"""Structure of real triangulated video-keypoint errors on OpenCap LabValidation.

Real keypoints: MarkerData/Video/<detector>/<n>-cameras/<trial>_videoAndMocap.trc
Ideal keypoints: forward kinematics of mocap IK on a model carrying the OpenCap
video-keypoint virtual markers (the enhancer training-data definition).

Per subject x trial x keypoint, error e(t) = real - ideal (3D, mm) is split into
  bias  : time mean over the trial (systematic offset)
  slow  : zero-phase 4th-order Butterworth < 2 Hz of (e - bias) (drift)
  fast  : remainder (jitter)
Reported as per-axis RMS, to compare with the enhancer's training noise
(i.i.d. Gaussian, 18 mm per axis per frame; Falisse et al. 2025).
"""

from __future__ import annotations
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hical.preprocessing.opencap_ideal_keypoints import DATA, ideal_keypoints  # noqa: E402

OUT = Path(_hp.OUT) / "pose2sim" / "opencap_keypoint_error_structure_20261010"
KEYPOINTS = ["Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip", "RKnee", "LKnee", "RAnkle", "LAnkle",
             "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe", "RElbow", "LElbow", "RWrist", "LWrist"]
DETECTORS = ("HRNet", "OpenPose_default")
CAMERAS = ("2-cameras", "3-cameras", "5-cameras")
FS = 100.0


def read_trc(path):
    lines = open(path).read().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n]
    data = np.array([[float(v) if v else np.nan for v in l.split("\t")] for l in lines[5:] if l.strip()])
    return data[:, 1], {n: data[:, 2 + 3 * i:5 + 3 * i] / 1000.0 for i, n in enumerate(names)}


def action_of(trial):
    t = trial.lower()
    return "dropjump" if t.startswith("dj") else "squat" if t.startswith("squat") else "sts" if t.startswith("sts") else "walking"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b, a = butter(4, 2.0 / (FS / 2))
    rows, t0 = [], time.time()
    for subject in sorted(p.name for p in DATA.glob("subject*")):
        trials = sorted(p.stem for p in (DATA / subject / "OpenSimData" / "Mocap" / "IK").glob("*.mot")
                        if not p.stem.startswith("static"))
        for trial in trials:
            try:
                t_ik, ideal = ideal_keypoints(subject, trial, KEYPOINTS)
            except Exception as exc:
                print("skip", subject, trial, exc, flush=True)
                continue
            for det in DETECTORS:
                for cams in CAMERAS:
                    path = DATA / subject / "MarkerData" / "Video" / det / cams / f"{trial}_videoAndMocap.trc"
                    if not path.exists():
                        continue
                    t_v, trc = read_trc(path)
                    idx = np.array([int(np.argmin(np.abs(t_v - t))) for t in t_ik])
                    ok = np.abs(t_v[idx] - t_ik) < 1e-3
                    if ok.sum() < 30:
                        continue
                    for k in KEYPOINTS:
                        if k not in trc:
                            continue
                        e = 1000.0 * (trc[k][idx][ok] - ideal[k][ok])
                        if not np.isfinite(e).all():
                            continue
                        bias = e.mean(0)
                        r = e - bias
                        slow = filtfilt(b, a, r, axis=0) if len(r) > 30 else np.zeros_like(r)
                        fast = r - slow
                        rows.append({"subject": subject, "trial": trial, "action": action_of(trial),
                                     "detector": det, "cameras": cams, "keypoint": k, "frames": int(ok.sum()),
                                     "total_rms": float(np.sqrt(np.mean(e ** 2))),
                                     "bias_rms": float(np.sqrt(np.mean(bias ** 2))),
                                     "slow_rms": float(np.sqrt(np.mean(slow ** 2))),
                                     "fast_rms": float(np.sqrt(np.mean(fast ** 2))),
                                     "mean_norm_mm": float(np.mean(np.linalg.norm(e, axis=1)))})
            print(f"{subject} {trial} rows={len(rows)} t={time.time() - t0:.0f}s", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "keypoint_error_components.csv", index=False)
    comp = ["total_rms", "bias_rms", "slow_rms", "fast_rms", "mean_norm_mm"]
    by_setting = df.groupby(["detector", "cameras"])[comp].mean()
    by_action = df[(df.detector == "HRNet") & (df.cameras == "2-cameras")].groupby("action")[comp].mean()
    by_kp = df[(df.detector == "HRNet") & (df.cameras == "2-cameras")].groupby("keypoint")[comp].mean()
    by_setting.to_csv(OUT / "by_setting.csv"); by_action.to_csv(OUT / "by_action_hrnet2.csv"); by_kp.to_csv(OUT / "by_keypoint_hrnet2.csv")
    share = (df.bias_rms ** 2 / df.total_rms ** 2).median()
    summary = {"rows": len(df), "training_noise_per_axis_rms_mm": 18.0,
               "median_bias_variance_share": float(share),
               "hrnet2_mean_components_mm": by_setting.loc[("HRNet", "2-cameras")].round(2).to_dict(),
               "elapsed_s": time.time() - t0}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(by_setting.round(1).to_string()); print(by_action.round(1).to_string()); print(by_kp.round(1).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
