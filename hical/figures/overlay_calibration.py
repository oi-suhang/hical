# Part of the HiCal code release. Research-stage name: overlay_calib_20261020.py (see docs/MODULE_MAP.md).
"""Find the OpenSim(video)->checkerboard rotation for OpenCap LabValidation by projecting the mocap markers expressed in the video
frame (MarkerData/Video/.../*_videoAndMocap.trc) into the synced videos; candidates = 24 axis rotations; criterion = markers
inside the image and feet below the pelvis in both cameras; writes a check image."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools, pickle, sys
from pathlib import Path
import cv2, numpy as np
D = Path(f"{_hp.OPENCAP}")


def cam(s, sess, c):
    p = pickle.load(open(D / s / f"VideoData/{sess}/{c}/cameraIntrinsicsExtrinsics.pickle", "rb")); return p


def proj(p, Xcb):
    rv, _ = cv2.Rodrigues(p["rotation"]); uv, _ = cv2.projectPoints(Xcb.reshape(-1, 1, 3).astype(float), rv, p["translation"].astype(float), p["intrinsicMat"], p["distortion"])
    return uv.reshape(-1, 2)


def read_trc(f):
    L = Path(f).read_text().splitlines(); names = [n for n in L[3].split("\t")[2:] if n]
    A = np.array([[float(x) if x else np.nan for x in l.split("\t")[:2 + 3 * len(names)]] for l in L[5:] if l.strip()])
    return A[:, 1], {n: A[:, 2 + 3 * i:5 + 3 * i] for i, n in enumerate(names)}


def rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, perm[i]] = sg[i]
            if np.isclose(np.linalg.det(R), 1):
                out.append(R)
    return out


if __name__ == "__main__":
    s, tr, sess = "subject3", "squats1", "Session0"
    t, M = read_trc(D / s / f"MarkerData/Video/HRNet/2-cameras/{tr}_videoAndMocap.trc")
    pts = {k: M[k] for k in ["r.ASIS", "L.ASIS", "r_ankle", "L_ankle", "r_knee", "L_knee", "C7"]}
    i = 300; X = np.stack([v[i] for v in pts.values()])                       # mm, video OpenSim frame
    cams = {c: cam(s, sess, c) for c in ["Cam1", "Cam3"]}; best = []
    for R in rotations():
        sc = 0; ok = True
        for c, p in cams.items():
            uv = proj(p, X @ R.T); w, h = 720, 1280
            inside = ((uv[:, 0] > 0) & (uv[:, 0] < w) & (uv[:, 1] > 0) & (uv[:, 1] < h)).mean()
            feet_below = uv[2:4, 1].mean() > uv[0:2, 1].mean() > uv[6, 1]
            sc += inside + (1 if feet_below else 0)
        best.append((sc, R))
    best.sort(key=lambda x: -x[0]); R = best[0][1]; print("score", best[0][0], "next", best[1][0]); print(R)
    np.save(f"{_hp.OUT}/paper/paper_figs/overlay/R_os2cb.npy", R)
    for c, p in cams.items():
        cap = cv2.VideoCapture(str(D / s / f"VideoData/{sess}/{c}/{tr}/{tr}_syncdWithMocap.avi")); fr = int(round(t[i] * 60))
        for _ in range(fr + 1):
            ok, img = cap.read()
        allX = np.stack([v[i] for v in M.values() if np.isfinite(v[i]).all()]); uv = proj(p, allX @ R.T)
        for u in uv:
            cv2.circle(img, (int(u[0]), int(u[1])), 4, (0, 255, 0), -1)
        cv2.imwrite(f"{_hp.OUT}/paper/paper_figs/overlay/check_{c}.jpg", img); print(c, "frame", fr, "t", t[i])
