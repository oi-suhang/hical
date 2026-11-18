# Part of the HiCal code release. Research-stage name: fig_overlay_20261020.py (see docs/MODULE_MAP.md).
"""Real-image overlay: skeletons from three angle sets drawn on the synced OpenCap video of a held-out subject.
Body = the subject's video-scaled OpenSim model; pelvis translation/orientation and non-evaluated coordinates from the video IK,
the 18 evaluated angles from (a) mocap IK, (b) raw video pipeline, (c) HiCal-final (LOSO, calibration = one OTHER trial per
activity). Joint centres by forward kinematics -> projected with the session camera calibration; registration of the OpenSim
frame to the checkerboard frame = rotation + translation fitted on the subject's own video markers (overlay_calib5)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import cv2
import numpy as np

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.figures.overlay_calibration as OC  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim  # noqa: E402

S = "subject3"; SESS = "Session0"; OUTD = Path(f"{_hp.OUT}/paper/paper_figs/overlay"); V = Path(f"{_hp.OUT}/v03off")
# Pose of the OpenSim video frame in the checkerboard frame, used only to draw skeletons on the video (overlay figures, not in
# the paper). Other modules import this one for its constants and helpers, so a missing file is tolerated (release change).
RT = np.load(OUTD / "RT.npy") if (OUTD / "RT.npy").exists() else None
RR, TT = (RT[:, :3], RT[:, 3]) if RT is not None else (None, None)
import json; OFFS = json.load(open(OUTD / "sync_offsets.json")) if (OUTD / "sync_offsets.json").exists() else {}
COLS = {"mocap": (255, 255, 255), "raw": (60, 60, 230), "hical-final": (90, 200, 40)}        # BGR: white, red, green
BONES = [("pelvis", "femur_r"), ("femur_r", "tibia_r"), ("tibia_r", "talus_r"), ("talus_r", "toes_r"), ("pelvis", "femur_l"), ("femur_l", "tibia_l"),
         ("tibia_l", "talus_l"), ("talus_l", "toes_l"), ("pelvis", "neck")]


def fk(model, state, coords, vals):
    for name, v in vals.items():
        c = coords.get(name)
        if c is None:
            continue
        c.setValue(state, np.radians(v) if c.getMotionType() == 1 else v, False)
    model.assemble(state); model.realizePosition(state)
    P = {}
    for b in ["pelvis", "femur_r", "tibia_r", "talus_r", "toes_r", "femur_l", "tibia_l", "talus_l", "toes_l"]:
        P[b] = np.array(model.getBodySet().get(b).getPositionInGround(state).to_numpy())
    P["neck"] = np.array(model.getBodySet().get("torso").findStationLocationInGround(state, osim.Vec3(0, 0.42, 0)).to_numpy())
    return P


def trial_series(T, test, C, M):
    P = M.predict(C, [test])
    return {"mocap": test["Y"], "raw": test[H.BE], "hical-final": P["hical-final"][0]}


def main():
    T = H.load_opencap(); own = {d["t"]: d for d in T if d["s"] == S}; M = H.Final([d for d in T if d["s"] != S], H.OC_ACTS)
    cal = {"squats1": ["walking2", "squatsAsym1", "STS1", "DJ2"], "DJ1": ["walking2", "squatsAsym1", "STS1", "DJ2"]}
    model = osim.Model(str(V / S / "model_v03.osim")); state = model.initSystem(); coords = {model.getCoordinateSet().get(i).getName(): model.getCoordinateSet().get(i) for i in range(model.getCoordinateSet().getSize())}
    panels = []
    for tr in ["squats1", "DJ1"]:
        d = own[tr]; C = [own[x] for x in cal[tr]]; ser = trial_series(T, d, C, M)
        ref = read_mot(DATA / S / "OpenSimData/Mocap/IK" / f"{tr}.mot"); vid = read_mot(V / S / tr / "V03OFF.mot")
        e3 = vid; lo, hi = max(e3["time"][0], ref["time"][0]), min(e3["time"][-1], ref["time"][-1])
        tt = ref["time"][(ref["time"] >= lo) & (ref["time"] <= hi)]
        J3 = [H.ROT.index(c) for c in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")]
        gain = np.abs(ser["raw"][:, J3] - ser["mocap"][:, J3]).sum(1) - np.abs(ser["hical-final"][:, J3] - ser["mocap"][:, J3]).sum(1)
        i = int(np.argmax(gain))                                                          # illustrative frame: largest correction gain
        ti = tt[i]; vrow = {c: float(np.interp(ti, vid["time"], vid[c])) for c in vid if c != "time" and c in coords}
        sk = {}
        for m, X in ser.items():
            vals = dict(vrow); vals.update({c: X[i, j] for j, c in enumerate(H.ROT)})        # own pelvis rotations; translation from video IK
            sk[m] = fk(model, state, coords, vals)
        for cam in ["Cam1", "Cam3"]:
            p = OC.cam(S, SESS, cam); cap = cv2.VideoCapture(str(OC.D / S / f"VideoData/{SESS}/{cam}/{tr}/{tr}_syncdWithMocap.avi")); fr = int(round(ti * 60)) + OFFS[tr]
            for _ in range(fr + 1):
                ok, img = cap.read()
            for m in ["raw", "hical-final", "mocap"]:
                uv = {b: OC.proj(p, (v * 1000.0)[None] @ RR.T + TT)[0] for b, v in sk[m].items()}
                for a, b in BONES:
                    if m == "mocap":
                        cv2.line(img, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.line(img, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), COLS[m], 2 if m == "mocap" else 5, cv2.LINE_AA)
                for b in uv:
                    cv2.circle(img, tuple(int(x) for x in uv[b]), 4 if m == "mocap" else 6, COLS[m], -1, cv2.LINE_AA)
            ys = [OC.proj(p, (v * 1000.0)[None] @ RR.T + TT)[0][1] for v in sk["mocap"].values()]; xs = [OC.proj(p, (v * 1000.0)[None] @ RR.T + TT)[0][0] for v in sk["mocap"].values()]
            y0, y1 = int(max(min(ys) - 160, 0)), int(min(max(ys) + 90, img.shape[0])); xc = int(np.mean(xs)); x0 = max(xc - 230, 0); crop = img[y0:y1, x0:x0 + 460].copy()
            hdr = np.full((96, crop.shape[1], 3), 255, np.uint8)
            lab = f"{'Squat' if tr == 'squats1' else 'Drop jump'} t={ti:.2f}s (illustrative frame) - {cam}"
            cv2.putText(hdr, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            for r, m in enumerate(["mocap", "raw", "hical-final"]):
                hk, kk = ser[m][i, H.ROT.index("hip_flexion_r")], ser[m][i, H.ROT.index("knee_angle_r")]
                name = {"mocap": "Mocap (reference)", "raw": "Raw video (OpenCap v0.3)", "hical-final": "HiCal-final (ours)"}[m]
                colr = (0, 0, 0) if m == "mocap" else COLS[m]
                cv2.rectangle(hdr, (8, 34 + 20 * r), (22, 46 + 20 * r), COLS[m] if m != "mocap" else (80, 80, 80), -1)
                ak = ser[m][i, H.ROT.index("ankle_angle_r")]
                cv2.putText(hdr, f"{name}: hip {hk:5.1f} knee {kk:5.1f} ankle {ak:5.1f}", (30, 45 + 20 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colr, 1, cv2.LINE_AA)
            leg = [OC.proj(p, (sk[m][b] * 1000.0)[None] @ RR.T + TT)[0] for m in sk for b in ("femur_r", "tibia_r", "talus_r", "toes_r", "femur_l", "tibia_l", "talus_l", "toes_l")]
            lx0, ly0 = np.min(leg, 0) - 40; lx1, ly1 = np.max(leg, 0) + 40
            z = img[int(max(ly0, 0)):int(ly1), int(max(lx0, 0)):int(lx1)]
            if z.size:
                f = crop.shape[1] / z.shape[1]; z = cv2.resize(z, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                zh = np.full((z.shape[0] + 24, crop.shape[1], 3), 255, np.uint8); zh[24:, :min(z.shape[1], crop.shape[1])] = z[:, :crop.shape[1]]
                cv2.putText(zh, "zoom: both legs (hip-knee-ankle-toe)", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                crop = np.vstack([crop, zh])
            panels.append(np.vstack([hdr, crop]))
            cv2.imwrite(str(OUTD / f"overlay_{tr}_{cam}.png"), np.vstack([hdr, crop]))
        print(tr, "frame t", ti, {m: (round(ser[m][i, H.ROT.index('hip_flexion_r')], 1), round(ser[m][i, H.ROT.index('knee_angle_r')], 1)) for m in ser}, flush=True)
    h = max(p.shape[0] for p in panels); panels = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in panels]
    cv2.imwrite(str(OUTD / "fig7_real_overlay.png"), np.hstack(panels))


if __name__ == "__main__":
    main()
