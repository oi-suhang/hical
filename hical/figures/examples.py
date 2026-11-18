# Part of the HiCal code release. Research-stage name: fig_examples_final_20261020.py (see docs/MODULE_MAP.md).
"""Example figures with the FINAL method (HiCal-final + scheme stacking), OpenCap subject3 held out (LOSO), calibration = walking2,
squatsAsym1, STS1, DJ2; test trials squats1 and DJ1 (never used for calibration).
fig1_example_timeseries.png : pelvis tilt, hip flexion, knee flexion, ankle dorsiflexion (R) over time: mocap / raw / Carstensen / final.
fig7_real_overlay.png        : skeletons on the synced video (registration + per-trial sync from overlay_register), each skeleton with
                               its own pelvis orientation; pelvis anterior axis drawn to expose pelvis-hip compensation."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, f"{_hp.REPO}")
import hical.figures.overlay as FO  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.figures.overlay_calibration as OC  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402

S = "subject3"; FIG = Path(f"{_hp.OUT}/paper/paper_figs/final"); CAL = ["walking2", "squatsAsym1", "STS1", "DJ2"]; TESTS = ["squats1", "DJ1"]
COLS = {"mocap": (255, 255, 255), "raw": (60, 60, 230), "final": (200, 110, 20)}           # BGR white / red / blue
NAMES = {"mocap": "Mocap (reference)", "raw": "Raw video (OpenCap v0.3)", "final": "Final method (ours)"}


def series():
    T = H.load_opencap(); F = FA.Fold(T, S, H.OC_ACTS, {}, "opencap"); own = {d["t"]: d for d in F.own}
    C = [own[x] for x in CAL]; tests = [own[x] for x in TESTS]; P, _, _, w = F.predict(C, tests)
    print("stacking weights (HiCal share):", w, flush=True)
    import pandas as pd
    W = pd.read_csv(f"{_hp.OUT}/final/opencap/weights.csv"); W = W[(W["sub"] == S) & (W.scheme == "one-each")]
    ref = {a: W[f"w_{a}"].unique().tolist() for a in H.OC_ACTS}; print("main-run one-each weights for", S, ref, flush=True)
    assert all(ref[a] == [w[a]] for a in H.OC_ACTS), "weights differ from the main run"
    return {tr: {"mocap": d["Y"], "raw": P["raw"][i], "carstensen": P["carstensen"][i], "final": P["final"][i]} for i, (tr, d) in enumerate(zip(TESTS, tests))}


def fig1(SER):
    js = [("pelvis_tilt", "Pelvis tilt"), ("hip_flexion_r", "Hip flexion R"), ("knee_angle_r", "Knee flexion R"), ("ankle_angle_r", "Ankle dorsiflexion R")]
    col = {"mocap": "#222", "raw": "#9a9a9a", "carstensen": "#D85A30", "final": "#185FA5"}; lab = {"mocap": "Mocap", "raw": "Raw", "carstensen": "Pooled lin.+unshrunk offset", "final": "Final (ours)"}
    fig, ax = plt.subplots(2, 4, figsize=(12.5, 5.2))
    for r, tr in enumerate(TESTS):
        ser = SER[tr]; t = np.arange(len(ser["mocap"])) / 100.0
        for c, (j, nm) in enumerate(js):
            k = H.ROT.index(j); a = ax[r, c]
            for m in ["mocap", "raw", "carstensen", "final"]:
                a.plot(t, ser[m][:, k], color=col[m], lw=1.6 if m == "mocap" else 1.1, ls="--" if m == "raw" else "-", label=lab[m])
            e = {m: np.sqrt(np.mean((ser[m][:, k] - ser["mocap"][:, k]) ** 2)) for m in ["raw", "carstensen", "final"]}
            a.set_title(f"{'Squat' if r == 0 else 'Drop jump'} - {nm}\nRMSE raw {e['raw']:.1f} | pooled {e['carstensen']:.1f} | final {e['final']:.1f} deg", fontsize=8)
            a.set_xlabel("time (s)"); a.set_ylabel("deg"); a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Held-out subject (OpenCap subject3); calibration: one other trial per activity; test trials never used for calibration", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig1_example_timeseries.png", dpi=200); plt.close(fig)


def fig7(SER):
    model = FO.osim.Model(str(FO.V / S / "model_v03.osim")); state = model.initSystem(); cs = model.getCoordinateSet(); coords = {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}
    panels = []
    for tr in TESTS:
        ser = SER[tr]; ref = read_mot(DATA / S / "OpenSimData/Mocap/IK" / f"{tr}.mot"); vid = read_mot(FO.V / S / tr / "V03OFF.mot")
        lo, hi = max(vid["time"][0], ref["time"][0]), min(vid["time"][-1], ref["time"][-1]); tt = ref["time"][(ref["time"] >= lo) & (ref["time"] <= hi)]
        J = [H.ROT.index(c) for c in ("pelvis_tilt", "hip_flexion_r", "knee_angle_r", "ankle_angle_r")]
        gain = np.abs(ser["raw"][:, J] - ser["mocap"][:, J]).sum(1) - np.abs(ser["final"][:, J] - ser["mocap"][:, J]).sum(1); i = int(np.argmax(gain)); ti = tt[i]
        vrow = {c: float(np.interp(ti, vid["time"], vid[c])) for c in vid if c != "time" and c in coords}; sk = {}
        for m in ["mocap", "raw", "final"]:
            vals = dict(vrow); vals.update({c: ser[m][i, j] for j, c in enumerate(H.ROT)}); P = FO.fk(model, state, coords, vals)
            pel = model.getBodySet().get("pelvis")
            P["pel_ant"] = np.array(pel.findStationLocationInGround(state, FO.osim.Vec3(0.18, 0, 0)).to_numpy()); sk[m] = P
        for cam in ["Cam1", "Cam3"]:
            p = OC.cam(S, FO.SESS, cam); cap = cv2.VideoCapture(str(OC.D / S / f"VideoData/{FO.SESS}/{cam}/{tr}/{tr}_syncdWithMocap.avi")); fr = int(round(ti * 60)) + FO.OFFS[tr]
            for _ in range(fr + 1):
                ok, img = cap.read()
            pr = lambda v: OC.proj(p, (v * 1000.0)[None] @ FO.RR.T + FO.TT)[0]
            for m in ["raw", "final", "mocap"]:
                uv = {b: pr(v) for b, v in sk[m].items()}
                for a, b in FO.BONES + [("pelvis", "pel_ant")]:
                    th = 2 if m == "mocap" else 5
                    if m == "mocap":
                        cv2.line(img, tuple(map(int, uv[a])), tuple(map(int, uv[b])), (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.line(img, tuple(map(int, uv[a])), tuple(map(int, uv[b])), COLS[m], th, cv2.LINE_AA)
                cv2.arrowedLine(img, tuple(map(int, uv["pelvis"])), tuple(map(int, uv["pel_ant"])), COLS[m], 2 if m == "mocap" else 4, cv2.LINE_AA, tipLength=0.3)
                for b in uv:
                    cv2.circle(img, tuple(map(int, uv[b])), 4 if m == "mocap" else 6, COLS[m], -1, cv2.LINE_AA)
            pts = np.array([pr(v) for v in sk["mocap"].values()]); y0 = int(max(pts[:, 1].min() - 140, 0)); y1 = int(min(pts[:, 1].max() + 80, img.shape[0])); xc = int(pts[:, 0].mean())
            crop = img[y0:y1, max(xc - 230, 0):max(xc - 230, 0) + 460].copy(); hdr = np.full((112, crop.shape[1], 3), 255, np.uint8)
            cv2.putText(hdr, f"{'Squat' if tr == 'squats1' else 'Drop jump'} t={ti:.2f}s - {cam}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(hdr, "frame = largest improvement vs Raw (sum |err| pelvis tilt, hip, knee, ankle); arrow = pelvis anterior axis", (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            for r, m in enumerate(["mocap", "raw", "final"]):
                v = ser[m][i]; cv2.rectangle(hdr, (8, 48 + 20 * r), (22, 60 + 20 * r), COLS[m] if m != "mocap" else (80, 80, 80), -1)
                cv2.putText(hdr, f"{NAMES[m]}: pelvis tilt {v[J[0]]:5.1f} hip {v[J[1]]:5.1f} knee {v[J[2]]:5.1f} ankle {v[J[3]]:5.1f}", (28, 59 + 20 * r),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0) if m == "mocap" else COLS[m], 1, cv2.LINE_AA)
            panels.append(np.vstack([hdr, crop]))
        print(tr, "t", ti, {m: np.round(ser[m][i, J], 1).tolist() for m in ser}, flush=True)
    h = max(q.shape[0] for q in panels); panels = [np.vstack([q, np.full((h - q.shape[0], q.shape[1], 3), 255, np.uint8)]) for q in panels]
    cv2.imwrite(str(FIG / "fig7_real_overlay.png"), np.hstack(panels))


if __name__ == "__main__":
    SER = series(); fig1(SER); fig7(SER)
