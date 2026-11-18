# Part of the HiCal code release. Research-stage name: g0r_run_20261017.py (see docs/MODULE_MAP.md).
"""Two-level reproduction of the released video IK.
A1: released TRC (*_study columns) -> IK.  A2: v0.1 on the full TRC sequence at 60 Hz from TRC start -> back to 100 Hz -> IK."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, f"{_hp.REPO}")
SRC = Path(f"{_hp.OUT}/pose2sim/opencap_ik_bias_correction_20261010")
OUT = Path(f"{_hp.OUT}/g0r")
KP = ["Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip", "RKnee", "LKnee", "RAnkle", "LAnkle",
      "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe", "RElbow", "LElbow", "RWrist", "LWrist"]


def write_trc(path, t, markers, rate):
    names = list(markers)
    with open(path, "w") as f:
        f.write(f"PathFileType\t4\t(X/Y/Z)\t{path.name}\n")
        f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        f.write(f"{rate}\t{rate}\t{len(t)}\t{len(names)}\tmm\t{rate}\t1\t{len(t)}\n")
        f.write("Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t\n")
        f.write("\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(len(names))) + "\n\n")
        for i, ti in enumerate(t):
            f.write(f"{i + 1}\t{ti:.6f}\t" + "\t".join(f"{1000 * markers[n][i, j]:.5f}" for n in names for j in range(3)) + "\n")


def process(subject):
    import yaml
    from scipy.interpolate import interp1d
    from hical.preprocessing.marker_enhancer import MarkerEnhancer, LOWER_V1, UPPER_V1
    from hical.preprocessing.opencap_ideal_keypoints import DATA
    from hical.preprocessing.opencap_keypoint_errors import read_trc
    from hical.preprocessing.opencap_video_ik import run_ik
    enh = MarkerEnhancer("v0.1"); resp = LOWER_V1[1] + UPPER_V1[1]
    meta = yaml.safe_load(open(DATA / subject / "sessionMetadata.yaml"))
    for tdir in sorted((SRC / subject).iterdir()):
        t = tdir.name
        trc = DATA / subject / "MarkerData/Video/HRNet/2-cameras" / f"{t}_videoAndMocap.trc"
        od = OUT / subject / t; od.mkdir(parents=True, exist_ok=True)
        if (od / "A2.mot").exists() or not trc.exists():
            continue
        tv, M = read_trc(trc)
        nan = sum(int((~np.isfinite(M[k])).any(1).sum()) for k in KP)
        write_trc(od / "A1.trc", tv, {r: M[r] for r in resp}, 100)
        run_ik(subject, t, od / "A1.trc", od / "A1.mot")
        tn = np.arange(tv[0], tv[-1] + 1e-9, 1 / 60.0); tn = tn[tn <= tv[-1]]
        kp = {k: interp1d(tv, M[k], axis=0)(tn) for k in KP}
        out = enh(kp, float(meta["height_m"]), float(meta["mass_kg"]))
        m = (tv >= tn[0]) & (tv <= tn[-1])
        write_trc(od / "A2.trc", tv[m], {r: interp1d(tn, out[r], axis=0)(tv[m]) for r in resp}, 100)
        run_ik(subject, t, od / "A2.trc", od / "A2.mot")
        print(subject, t, "nan_kp_frames", nan, flush=True)


if __name__ == "__main__":
    subs = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(process, subs))
    print("ALL DONE")
