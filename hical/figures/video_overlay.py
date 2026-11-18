# Part of the HiCal code release. Research-stage name: cx31_video_overlay_20261108.py (see docs/MODULE_MAP.md).
"""Real-video overlay of the mocap, raw-pipeline and HiCal skeletons for the example participant (cx29
selection.json: squat, sit-to-stand and drop-jump test trials, key frames = mesh_frames).  Resumable: every stage caches its
output and skips finished work, so it can be killed and restarted at any point (runner queue "vis" in hical.pipelines.extra_experiments).
Stages (python -m hical.figures.video_overlay <stage>):
  kp      RTMPose (rtmlib BodyWithFeet, halpe26, CPU so the GPU queue is not disturbed) on every frame of the synced videos,
          Cam1 + Cam3; saved every 50 frames to visual/video/kp_<trial>_<cam>.npz and resumed from there.
  fk      joint centres by forward kinematics on the mocap-scaled model for every frame of each trial, for mocap, raw and HiCal
          (18 evaluated DOFs from each method, all other coordinates from mocap IK, as in cx29/cx30a) -> fk_<trial>.npz.
  reg     time offset per trial (synced video frame = round(60 t) + offset; coarse: cross-correlation of the image height of the
          2D hip midpoint with the mocap pelvis height; refined jointly) and a rigid registration mocap ground -> checkerboard frame
          (rotation vector + translation), fitted ONLY on the mocap skeleton against the 2D keypoints (hips, knees, ankles, heels,
          toes; robust loss; left/right swap tolerated), so the registration favours neither video method -> reg.json.
  render  project the three skeletons at each key frame on both cameras, blur the face, crop -> overlay_<act>_<cam>.png.
"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

for p in [f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)

ROOT = Path(f"{_hp.OUT}/exp_20261107"); VIS = ROOT / "visual"; OUT = VIS / "video"
DATA = Path(f"{_hp.OPENCAP}"); SESS = "Session0"; CAMS = ["Cam1", "Cam3"]
ACT = ("squat", "sts", "dj")
JN = ["pelvis", "femur_r", "femur_l", "tibia_r", "tibia_l", "talus_r", "talus_l", "calcn_r", "calcn_l", "toes_r", "toes_l", "torso",
      "humerus_r", "humerus_l", "ulna_r", "ulna_l", "hand_r", "hand_l", "head"]
BONES = [("pelvis", "femur_r"), ("pelvis", "femur_l"), ("femur_r", "tibia_r"), ("femur_l", "tibia_l"), ("tibia_r", "talus_r"), ("tibia_l", "talus_l"),
         ("talus_r", "calcn_r"), ("talus_l", "calcn_l"), ("calcn_r", "toes_r"), ("calcn_l", "toes_l"), ("pelvis", "torso"), ("torso", "neck"),
         ("neck", "head"), ("neck", "humerus_r"), ("neck", "humerus_l"), ("humerus_r", "ulna_r"), ("humerus_l", "ulna_l"), ("ulna_r", "hand_r"), ("ulna_l", "hand_l")]
FIT = ["femur_r", "femur_l", "tibia_r", "tibia_l", "talus_r", "talus_l", "calcn_r", "calcn_l", "toes_r", "toes_l"]
KPI = [12, 11, 14, 13, 16, 15, 25, 24, 21, 20]                     # halpe26: R/L hip, knee, ankle, heel, big toe
WFIT = np.array([0.5, 0.5, 1, 1, 1, 1, 0.7, 0.7, 0.5, 0.5])        # keypoint != joint centre at hips / heels / toes
SWAP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]


def sel():
    S = json.loads((VIS / "selection.json").read_text(encoding="utf-8")); return S["participant"], S["trials"], S["mesh_frames"]


def video(s, tr, cam):
    return DATA / s / f"VideoData/{SESS}/{cam}/{tr}/{tr}_syncdWithMocap.avi"


def campar(s, cam):
    return pickle.load(open(DATA / s / f"VideoData/{SESS}/{cam}/cameraIntrinsicsExtrinsics.pickle", "rb"))


def proj(p, X):
    rv, _ = cv2.Rodrigues(p["rotation"]); uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3).astype(float), rv, p["translation"].astype(float), p["intrinsicMat"], p["distortion"])
    return uv.reshape(-1, 2)


# ---------------- kp ----------------
def stage_kp():
    from rtmlib import BodyWithFeet
    s, trials, _ = sel(); OUT.mkdir(parents=True, exist_ok=True); det = None
    for a in ACT:
        tr = trials[a]
        for cam in CAMS:
            f = OUT / f"kp_{tr}_{cam}.npz"; cap = cv2.VideoCapture(str(video(s, tr, cam))); n = int(cap.get(7))
            K, done = (np.load(f)["K"], int(np.load(f)["done"])) if f.exists() else (np.full((n, 26, 3), np.nan), 0)
            if done >= n:
                continue
            det = det or BodyWithFeet(mode="balanced", backend="onnxruntime", device="cpu")
            for i in range(n):
                if i < done:
                    cap.grab(); continue
                ok, im = cap.read()
                if not ok:
                    break
                kp, sc = det(im)
                if kp is not None and len(kp):
                    j = int(np.argmax([(q[:, 1].max() - q[:, 1].min()) for q in kp])); K[i] = np.c_[kp[j], sc[j]]
                if (i + 1) % 50 == 0:
                    np.savez(f, K=K, done=i + 1); print(tr, cam, i + 1, "/", n, flush=True)
            np.savez(f, K=K, done=n); print(tr, cam, "done", flush=True)


# ---------------- fk ----------------
def stage_fk():
    import hical.positions.opencap_positions as F10
    import hical.core.model as H
    from hical.preprocessing.opencap_io import read_mot
    from hical.preprocessing.opencap_ideal_keypoints import osim
    s, trials, _ = sel(); OUT.mkdir(parents=True, exist_ok=True); z = np.load(ROOT / "frames/opencap" / f"{s}.npz", allow_pickle=True)
    mdl = next((DATA / s / "OpenSimData/Mocap/Model").glob("*_scaled.osim")); m = osim.Model(str(mdl)); st = m.initSystem()
    cs = m.getCoordinateSet(); bs = m.getBodySet(); tor = bs.get("torso"); coords = [cs.get(j) for j in range(cs.getSize())]
    for a in ACT:
        tr = trials[a]; f = OUT / f"fk_{tr}.npz"
        if f.exists():
            continue
        ik = read_mot(DATA / s / "OpenSimData/Mocap/IK" / f"{tr}.mot"); tg = F10.time_grid(s, tr); idx = [int(np.argmin(np.abs(ik["time"] - x))) for x in tg]
        P = np.zeros((3, len(tg), len(JN) + 1, 3))
        for mi, meth in enumerate(("ref", "raw", "final")):
            X = z[f"{tr}|{meth}"]
            for i, r in enumerate(idx):
                for c in coords:
                    nm = c.getName()
                    if nm in ik:
                        v = X[i, H.ROT.index(nm)] if nm in H.ROT else ik[nm][r]
                        c.setValue(st, v if c.getMotionType() == 2 else np.deg2rad(v), False)
                m.realizePosition(st)
                for j, b in enumerate(JN[:-1]):
                    q = bs.get(b).getPositionInGround(st); P[mi, i, j] = [q.get(0), q.get(1), q.get(2)]
                q = tor.findStationLocationInGround(st, osim.Vec3(0, 0.62, 0)); P[mi, i, len(JN) - 1] = [q.get(0), q.get(1), q.get(2)]
                P[mi, i, -1] = (P[mi, i, JN.index("humerus_r")] + P[mi, i, JN.index("humerus_l")]) / 2       # neck
        np.savez(f, P=P, t=tg); print("fk", tr, P.shape, flush=True)


# ---------------- reg ----------------
def stage_reg():
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    s, trials, _ = sel(); PAR = {c: campar(s, c) for c in CAMS}; fi = [JN.index(b) for b in FIT]
    D = {}
    for a in ACT:
        tr = trials[a]; d = np.load(OUT / f"fk_{tr}.npz"); D[tr] = dict(P=d["P"][0][:, fi] * 1000.0, pel=d["P"][0][:, 0, 1], t=d["t"], K={c: np.load(OUT / f"kp_{tr}_{c}.npz")["K"] for c in CAMS})
    offs = {}
    for tr, d in D.items():                                            # coarse offset: hip-midpoint image height vs pelvis height
        K = d["K"]["Cam1"]; hy = -(K[:, 11, 1] + K[:, 12, 1]) / 2; best = []
        for off in range(-150, 151):
            fr = np.round(d["t"] * 60).astype(int) + off; ok = (fr >= 0) & (fr < len(K))
            if ok.sum() < 30:
                continue
            b = hy[fr[ok]]; mm = np.isfinite(b)
            if mm.sum() > 30:
                best.append((np.corrcoef(d["pel"][ok][mm], b[mm])[0, 1], off))
        offs[tr] = max(best)[1]
    print("coarse offsets", offs, flush=True)

    def obs(offs, step=3):
        O = []
        for tr, d in D.items():
            for i in range(0, len(d["t"]), step):
                fr = int(round(d["t"][i] * 60)) + offs[tr]
                for c in CAMS:
                    if 0 <= fr < len(d["K"][c]):
                        k = d["K"][c][fr][KPI]
                        if np.isfinite(k).all() and k[:, 2].min() > 0.3:
                            O.append((tr, c, d["P"][i], k[:, :2]))
        return O

    def resid(x, O):
        R = Rotation.from_rotvec(x[:3]).as_matrix(); out = []
        for tr_, c, X, k in O:
            uv = proj(PAR[c], X @ R.T + x[3:]); e1 = (uv - k) * WFIT[:, None]; e2 = (uv - k[SWAP]) * WFIT[:, None]
            out.append((e1 if np.abs(e1).sum() <= np.abs(e2).sum() else e2).ravel())
        return np.concatenate(out)

    O = obs(offs); best = None
    import itertools
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            R0 = np.zeros((3, 3))
            for i in range(3):
                R0[i, perm[i]] = sg[i]
            if not np.isclose(np.linalg.det(R0), 1):
                continue
            for dep in (2500.0, 3500.0, 4500.0):
                p = PAR["Cam1"]; kc = np.nanmean(np.stack([k for tr_, c, X, k in O if c == "Cam1"]), (0, 1))
                ray = np.linalg.inv(p["intrinsicMat"]) @ np.r_[kc, 1]; Cc = -p["rotation"].T @ p["translation"].ravel()
                T0 = Cc + p["rotation"].T @ (ray / ray[2] * dep) - R0 @ np.mean([X.mean(0) for tr_, c, X, k in O], 0)
                x0 = np.r_[Rotation.from_matrix(R0).as_rotvec(), T0]
                sol = least_squares(resid, x0, args=(O[::4],), loss="soft_l1", f_scale=15, max_nfev=200)
                med = np.median(np.linalg.norm(resid(sol.x, O[::4]).reshape(-1, 2), axis=1))
                if best is None or med < best[0]:
                    best = (med, sol.x)
    x = best[1]; print("initial registration median px", round(best[0], 1), flush=True)
    for it in range(2):                                                # alternate: per-trial offset refinement, joint refit
        for tr in D:
            sc = []
            for dl in range(-8, 9):
                o2 = dict(offs); o2[tr] = offs[tr] + dl; Ot = [q for q in obs(o2) if q[0] == tr]
                sc.append((np.median(np.linalg.norm(resid(x, Ot).reshape(-1, 2), axis=1)), dl))
            offs[tr] += min(sc)[1]
        O = obs(offs, 2); x = least_squares(resid, x, args=(O,), loss="soft_l1", f_scale=15).x
    per = {}
    for tr in D:
        for c in CAMS:
            Oc = [q for q in obs(offs, 2) if q[0] == tr and q[1] == c]
            per[f"{tr}|{c}"] = float(np.median(np.linalg.norm(resid(x, Oc).reshape(-1, 2), axis=1))) if Oc else None
    json.dump(dict(rotvec=x[:3].tolist(), T=x[3:].tolist(), offsets=offs, median_px=per), open(OUT / "reg.json", "w"), indent=1)
    print("registration", per, "offsets", offs, flush=True)


# ---------------- render ----------------
def stage_render():
    from scipy.spatial.transform import Rotation
    s, trials, mf = sel(); G = json.load(open(OUT / "reg.json")); R = Rotation.from_rotvec(G["rotvec"]).as_matrix(); T = np.array(G["T"])
    COLS = {"ref": (255, 255, 255), "raw": (31, 102, 209), "final": (180, 111, 31)}        # BGR of the figure palette
    W = {"ref": 9, "raw": 4, "final": 4}; JX = JN + ["neck"]
    for a in ACT:
        tr = trials[a]; d = np.load(OUT / f"fk_{tr}.npz"); i = mf[a]; fr = int(round(d["t"][i] * 60)) + G["offsets"][tr]
        for c in CAMS:
            p = campar(s, c); cap = cv2.VideoCapture(str(video(s, tr, c)))
            for _ in range(fr + 1):
                ok, im = cap.read()
            K = np.load(OUT / f"kp_{tr}_{c}.npz")["K"][fr]; uvs = {}
            for mi, meth in enumerate(("ref", "raw", "final")):
                uvs[meth] = proj(p, d["P"][mi, i] * 1000.0 @ R.T + T)
            if np.isfinite(K[:5, :2]).all():                                       # blur the face (nose, eyes, ears): feathered ellipse
                hc = K[:5, :2].mean(0); rx = int(max(28, 0.85 * np.ptp(K[:5, 0]) + 14)); ry = int(rx * 1.3)
                mk = np.zeros(im.shape[:2], np.float32); cv2.ellipse(mk, (int(hc[0]), int(hc[1] - 0.15 * ry)), (rx, ry), 0, 0, 360, 1.0, -1)
                mk = cv2.GaussianBlur(mk, (0, 0), 6)[..., None]; im = (im * (1 - mk) + cv2.GaussianBlur(im, (0, 0), 14) * mk).astype(np.uint8)
            for meth in ("ref", "raw", "final"):
                U = uvs[meth]
                for a_, b_ in BONES:
                    A, B = U[JX.index(a_)], U[JX.index(b_)]
                    if meth == "ref":
                        cv2.line(im, tuple(int(v) for v in A), tuple(int(v) for v in B), (60, 60, 60), W[meth] + 3, cv2.LINE_AA)
                    cv2.line(im, tuple(int(v) for v in A), tuple(int(v) for v in B), COLS[meth], W[meth], cv2.LINE_AA)
            allu = np.vstack([uvs[m] for m in uvs]); (x0, y0), (x1, y1) = allu.min(0) - 70, allu.max(0) + 70
            x0, y0 = max(0, int(x0)), max(0, int(y0)); x1, y1 = min(im.shape[1], int(x1)), min(im.shape[0], int(y1))
            cv2.imwrite(str(OUT / f"overlay_{a}_{c}.png"), im[y0:y1, x0:x1])
            json.dump(dict({m: uvs[m].tolist() for m in uvs}, crop=[x0, y0, x1, y1], frame=fr), open(OUT / f"overlay_{a}_{c}.json", "w"))
            print("render", a, c, "frame", fr, flush=True)


if __name__ == "__main__":
    {"kp": stage_kp, "fk": stage_fk, "reg": stage_reg, "render": stage_render}[sys.argv[1]]()
