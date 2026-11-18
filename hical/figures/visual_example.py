# Part of the HiCal code release. Research-stage name: cx29_fig_visual_20261108.py (see docs/MODULE_MAP.md).
"""Qualitative + trial-level figure of what HiCal changes (OpenCap).
(a) skeleton snapshots: mocap reference, raw pipeline and HiCal at four key frames of one squat trial, sagittal and frontal views;
(b) joint-angle time series of the four DOFs with the largest mean gain (per-DOF table A), one trial per activity.
Participant: the one whose HiCal gain (raw - HiCal, one-each, mean over activities; per-DOF results A) is closest to the median of
the 10 participants (tie broken toward the raw RMSE closest to the cohort mean).  Trial per activity: among that participant's test
trials (not used for calibration, draw 0 of the one-each scheme), the one with the median trial-level gain (lower middle if even).
Skeleton: forward kinematics on the dataset's mocap-scaled model (same geometry for all three); the 18 evaluated rotational DOFs
come from each method, every other coordinate (pelvis translations, arms) from mocap IK, so differences are joint angles only.
Output: outputs/exp_20261107/visual/{fig_visual.png, fig_visual.pdf, selection.json, fk.npz}.  Usage: python -m hical.figures.visual_example"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for p in [f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.positions.opencap_positions as F10  # noqa: E402
import hical.core.model as H  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402

ROOT = Path(f"{_hp.OUT}/exp_20261107"); OUT = ROOT / "visual"
MESH_SUFFIX = "_err"   # "_err": bones coloured by joint-angle error (cx30c); "": flat method colours (cx30b)
VCAM = {"squat": "Cam1", "sts": "Cam1", "dj": "Cam1"}      # camera shown in the video panel (cx31 renders Cam1 and Cam3)
ACTS = [("dj", "Drop jump"), ("squat", "Squat"), ("sts", "Sit-to-stand"), ("walk", "Walking")]
SHOW = [("pelvis_tilt", "Pelvis tilt"), ("hip_flexion_r", "Hip flexion (R)"), ("lumbar_extension", "Lumbar extension"), ("subtalar_angle_r", "Subtalar angle (R)")]
COL = {"ref": "#4a4a4a", "raw": "#D1661F", "final": "#1F6FB4"}; LAB = {"ref": "Mocap", "raw": "Raw pipeline", "final": "HiCal"}
LS = {"ref": "-", "raw": (0, (4, 2)), "final": "-"}; LW = {"ref": 2.4, "raw": 1.5, "final": 1.5}
SEG = [("pelvis", "femur_r"), ("femur_r", "tibia_r"), ("tibia_r", "talus_r"), ("calcn_r", "toes_r"), ("talus_r", "calcn_r"),
       ("pelvis", "femur_l"), ("femur_l", "tibia_l"), ("tibia_l", "talus_l"), ("talus_l", "calcn_l"), ("calcn_l", "toes_l"),
       ("pelvis", "torso"), ("torso", "neck"), ("neck", "head"), ("neck", "humerus_r"), ("humerus_r", "ulna_r"), ("ulna_r", "hand_r"),
       ("neck", "humerus_l"), ("humerus_l", "ulna_l"), ("ulna_l", "hand_l")]


def choose():
    D = pd.concat([pd.read_csv(f) for f in (ROOT / "perdof/opencap").glob("*.csv")]); D = D[D.scheme == "one-each"]
    P = D.groupby(["sub", "method"])[H.ROT].mean().mean(1).unstack(); P["gain"] = P.raw - P.final; med = P.gain.median()
    vid = {x: int(not (DATA / x / "VideoData/Session0").exists()) for x in P.index}          # tie -> participant with public videos
    P["k"] = list(zip((P.gain - med).abs().round(6), [vid[x] for x in P.index], (P.raw - P.raw.mean()).abs())); s = P.sort_values("k").index[0]
    z = np.load(ROOT / "frames/opencap" / f"{s}.npz", allow_pickle=True); cal = set(z["calib"]); trials = {}
    for a, _ in ACTS:
        g = sorted((H.rmse(z[f"{t}|raw"], z[f"{t}|ref"]) - H.rmse(z[f"{t}|final"], z[f"{t}|ref"]), t)
                   for t in [k.split("|")[0] for k in z.files if k.endswith("|act") and str(z[k]) == a] if t not in cal)
        trials[a] = g[(len(g) - 1) // 2][1]
    return s, float(P.loc[s, "gain"]), float(med), P.gain.rank()[s], z, trials


def mesh_frames(z, trials):
    """key frame per activity on the mocap reference: first peak (>= 90 % of the trial maximum) of right knee flexion (squat, drop
    jump: deepest point / landing) or right hip flexion (sit-to-stand: maximal trunk-thigh flexion around seat-off)."""
    out = {}
    for a, d in (("squat", "knee_angle_r"), ("sts", "hip_flexion_r"), ("dj", "knee_angle_r")):
        k = z[f"{trials[a]}|ref"][:, H.ROT.index(d)]; thr = k.min() + 0.9 * (k.max() - k.min()); i = int(np.argmax(k >= thr))
        while i + 1 < len(k) and k[i + 1] >= k[i]:
            i += 1
        out[a] = i
    return out


def fk(s, t, z):
    from hical.preprocessing.opencap_ideal_keypoints import osim
    mdl = next((DATA / s / "OpenSimData/Mocap/Model").glob("*_scaled.osim")); m = osim.Model(str(mdl)); st = m.initSystem()
    ik = read_mot(DATA / s / "OpenSimData/Mocap/IK" / f"{t}.mot"); tg = F10.time_grid(s, t); idx = np.array([np.argmin(np.abs(ik["time"] - x)) for x in tg])
    cs = m.getCoordinateSet(); bs = m.getBodySet(); names = [bs.get(i).getName() for i in range(bs.getSize())]
    tor = bs.get("torso"); out = {}
    for meth in ("ref", "raw", "final"):
        X = z[f"{t}|{meth}"]; P = []
        for i, r in enumerate(idx):
            for j in range(cs.getSize()):
                c = cs.get(j); n = c.getName()
                if n not in ik:
                    continue
                v = X[i, H.ROT.index(n)] if n in H.ROT else ik[n][r]
                c.setValue(st, v if c.getMotionType() == 2 else np.deg2rad(v), False)
            m.realizePosition(st); pts = {}
            for b in ["pelvis", "femur_r", "tibia_r", "talus_r", "calcn_r", "toes_r", "femur_l", "tibia_l", "talus_l", "calcn_l", "toes_l",
                      "torso", "humerus_r", "ulna_r", "hand_r", "humerus_l", "ulna_l", "hand_l"]:
                if b in names:
                    p = bs.get(b).getPositionInGround(st); pts[b] = [p.get(0), p.get(1), p.get(2)]
            for nm, loc in (("head", (0.0, 0.62, 0.0)),):
                p = tor.findStationLocationInGround(st, osim.Vec3(*loc)); pts[nm] = [p.get(0), p.get(1), p.get(2)]
            pts["neck"] = list((np.array(pts["humerus_r"]) + np.array(pts["humerus_l"])) / 2); P.append(pts)
        out[meth] = P
    return out, tg


def keyframes(z, t):
    k = z[f"{t}|ref"][:, H.ROT.index("knee_angle_r")]; n = len(k)
    pk = int(np.argmax(k[: n // 2 + n // 4])) if n > 20 else int(np.argmax(k))      # deepest point of the first repetition
    st = int(np.argmin(k[:pk + 1])); en = pk + int(np.argmin(k[pk:])); lo = k[st]; hi = k[pk]
    d = st + int(np.argmin(np.abs(k[st:pk + 1] - (lo + hi) / 2))); u = pk + int(np.argmin(np.abs(k[pk:en + 1] - (lo + hi) / 2)))
    return [st, d, pk, u], k


def main():
    OUT.mkdir(parents=True, exist_ok=True); s, gain, med, rk, z, trials = choose(); print(s, gain, med, trials); mf = mesh_frames(z, trials)
    pre = dict(participant=s, gain=gain, cohort_median_gain=med, gain_rank_of_10=float(rk), trials=trials, mesh_frames=mf)
    (OUT / "selection.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "select":
        print(json.dumps(pre, indent=1)); return
    tsq = trials["squat"]; tg = F10.time_grid(s, tsq); kf, knee = keyframes(z, tsq)
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch
    plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    CAM = json.loads((OUT / "mesh_cam.json").read_text(encoding="utf-8")); PROJ = {"sag": lambda q: (q[0], q[1]), "front": lambda q: (-q[2], q[1])}
    TH = ("torso", "humerus_r")
    DOFS = {"sag": {"pelvis_tilt": ("pelvis tilt", ("pelvis",), .15), "hip_flexion_r": ("hip flexion R", ("femur_r", "tibia_r"), .15), "hip_flexion_l": ("hip flexion L", ("femur_l", "tibia_l"), .15),
                    "knee_angle_r": ("knee flexion R", ("tibia_r",), .10), "knee_angle_l": ("knee flexion L", ("tibia_l",), .10), "ankle_angle_r": ("ankle R", ("talus_r",), .09),
                    "ankle_angle_l": ("ankle L", ("talus_l",), .09), "lumbar_extension": ("lumbar extension", TH, .13)},
            "front": {"pelvis_list": ("pelvis list", ("pelvis",), .15), "pelvis_rotation": ("pelvis rotation", ("pelvis",), .15), "hip_adduction_r": ("hip adduction R", ("femur_r", "tibia_r"), .13),
                      "hip_adduction_l": ("hip adduction L", ("femur_l", "tibia_l"), .13), "hip_rotation_r": ("hip rotation R", ("tibia_r",), .10), "hip_rotation_l": ("hip rotation L", ("tibia_l",), .10),
                      "subtalar_angle_r": ("subtalar R", ("calcn_r",), .09), "subtalar_angle_l": ("subtalar L", ("calcn_l",), .09), "lumbar_bending": ("lumbar bending", TH, .13), "lumbar_rotation": ("lumbar rotation", TH, .13)}}
    MJ = {a: json.loads((OUT / f"mesh_fk_{a}.json").read_text(encoding="utf-8")) for a in ("squat", "sts", "dj")}

    def regions(a, v, n):
        """the n DOFs (visible in this view) with the largest raw-pipeline error at this frame; a DOF whose circle would land on an
        already chosen one (same anchor, or left/right overlapping in this projection) is skipped."""
        e = MJ[a]["err"]["raw"]; out, cen = [], []
        for c in sorted(DOFS[v], key=lambda c: -abs(e[c])):
            nm, anc, rad = DOFS[v][c]; q = np.array(PROJ[v](np.mean([MJ[a]["joints"]["ref"][b] for b in anc], 0)))
            if all(np.linalg.norm(q - q2) > 0.8 * max(rad, r2) for q2, r2 in cen):
                out.append((c, nm, anc, rad)); cen.append((q, rad))
            if len(out) == n:
                break
        return out

    def mesh_axes(axs, a, v, n, fs=6.2, titles=True, aspect=None):
        J = MJ[a]; cm = CAM[f"{a}_{v}"]; sc = (cm["H"] / 2) / cm["half"]; px = lambda u, w: (cm["W"] / 2 + (u - cm["c"][0]) * sc, cm["H"] / 2 - (w - cm["c"][1]) * sc)
        ims = {m: plt.imread(OUT / f"mesh_{a}_{v}_{m}{MESH_SUFFIX}.png") for m in ("ref", "raw", "final")}; RG = regions(a, v, n)
        al = np.max([im[..., 3] for im in ims.values()], 0) > 0.02; yy, xx = np.where(al); x0, x1, y0, y1 = xx.min() - 12, xx.max() + 12, yy.min() - 8, yy.max() + 8
        cen = []
        for c, nm, anc, rad in RG:
            q = np.mean([J["joints"]["ref"][b] for b in anc], 0); cx, cy = px(*PROJ[v](q)); r_ = rad * sc; cen.append((cx, cy, r_))
            x0, x1, y0, y1 = min(x0, cx - r_ - 6), max(x1, cx + r_ + 30), min(y0, cy - r_ - 30), max(y1, cy + r_ + 6)
        if aspect:                                                          # pad the crop to a common height/width ratio
            h_, w_ = y1 - y0, x1 - x0
            if h_ / w_ < aspect:
                y0, y1 = y0 - (aspect * w_ - h_) / 2, y1 + (aspect * w_ - h_) / 2
            else:
                x0, x1 = x0 - (h_ / aspect - w_) / 2, x1 + (h_ / aspect - w_) / 2
        for ax, m in zip(axs, ("ref", "raw", "final")):
            ax.imshow(ims[m]); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
            if titles:
                ax.set_title({"ref": "Mocap", "raw": "Raw pipeline", "final": "HiCal"}[m], fontsize=7.5, color=COL[m] if m != "ref" else "#333", fontweight="bold")
            for k_, ((c, nm, anc, rad), (cx, cy, r_)) in enumerate(zip(RG, cen)):
                ax.add_patch(Circle((cx, cy), r_, fill=False, ls=(0, (3, 2)), lw=0.9, color="#222"))
                ax.text(cx + r_ * 0.8, cy - r_ * 0.8, str(k_ + 1), fontsize=5.6, ha="center", va="center", color="white", fontweight="bold",
                        bbox=dict(boxstyle="circle,pad=0.18", fc="#222", ec="none"))
            if m == "ref":
                txt = ("\n" if fs < 6 else "   ").join(f"{k_ + 1}: {nm}" for k_, (c, nm, anc, rad) in enumerate(RG))
            else:
                txt = "error  " + "   ".join(f"{k_ + 1}: {abs(J['err'][m][c]):.0f}°" for k_, (c, nm, anc, rad) in enumerate(RG))
            ax.text(0.5, -0.02, txt, transform=ax.transAxes, ha="center", va="top", fontsize=fs, color="#333" if m != "ref" else "#555")

    # ---------------- figure A: qualitative (v3) ----------------
    # A joint-angle error is the angle between two adjacent bones.  In the video IK these errors partly cancel along the chain
    # (squat example frame: pelvis tilt -4 deg, lumbar extension +7 deg -> trunk direction off by only ~2-3 deg), so whole-body
    # renders of mocap / raw / HiCal look alike at print size.  Each joint inset therefore aligns the parent bone of the three
    # models (mocap frame) and draws the child bone of each model: the angle between the lines is that joint's angle error
    # (checked: equal to the DOF error for the sagittal DOFs; frontal-plane DOFs at deep flexion do not project faithfully, so
    # only sagittal joints are shown).  Joints = the 3 sagittal DOFs with the largest raw error at the frame (rule, not picked).
    from matplotlib.patches import Wedge
    KX = 3.0            # angular deviation from mocap drawn KX times (stated in the figure and caption); printed numbers are true errors
    GON = {"pelvis_tilt": (None, (0, 1, 0), "pelvis", (0, 1, 0), "pelvis"), "lumbar_extension": ("pelvis", (0, 1, 0), "torso", (0, 1, 0), "torso")}
    for s_ in "rl":
        GON[f"hip_flexion_{s_}"] = ("pelvis", (0, -1, 0), f"femur_{s_}", (0, -1, 0), f"femur_{s_}")
        GON[f"knee_angle_{s_}"] = (f"femur_{s_}", (0, -1, 0), f"tibia_{s_}", (0, -1, 0), f"tibia_{s_}")
        GON[f"ankle_angle_{s_}"] = (f"tibia_{s_}", (0, -1, 0), f"calcn_{s_}", (1, 0, 0), f"talus_{s_}")
    NM = {"pelvis_tilt": "pelvis tilt", "lumbar_extension": "lumbar extension", "hip_flexion_r": "hip flexion R", "hip_flexion_l": "hip flexion L",
          "knee_angle_r": "knee flexion R", "knee_angle_l": "knee flexion L", "ankle_angle_r": "ankle R", "ankle_angle_l": "ankle L"}

    def rot(J, m):
        return {d["body"]: np.array(d["R"]) for d in J["poses"][m]}

    def gdirs(a, d):
        """sagittal unit directions: parent bone (from the joint towards its proximal end) and the parent-aligned child bone of each model."""
        J = MJ[a]; par, pax, ch, cax_, _ = GON[d]; Rr = rot(J, "ref"); out = {}
        Rp_r = np.eye(3) if par is None else Rr[par]; pu = -np.array(PROJ["sag"](Rp_r @ np.array(pax, float)))
        for m in ("ref", "raw", "final"):
            R = rot(J, m); Rp_m = np.eye(3) if par is None else R[par]
            u = np.array(PROJ["sag"](Rp_r @ Rp_m.T @ R[ch] @ np.array(cax_, float))); out[m] = u / np.linalg.norm(u)
        return pu / np.linalg.norm(pu), out, par is None

    def sag_dofs(a, n=3):
        e = MJ[a]["err"]["raw"]; out, used = [], []
        for d in sorted(GON, key=lambda d: -abs(e[d])):
            q = np.array(PROJ["sag"](MJ[a]["joints"]["ref"][GON[d][4]]))
            if all(np.linalg.norm(q - q2) > 0.06 for q2 in used):          # left/right joints overlap in the sagittal view
                out.append(d); used.append(q)
            if len(out) == n:
                break
        return out

    def mesh_row(axs, a, RG):
        J = MJ[a]; cm = CAM[f"{a}_sag"]; sc = (cm["H"] / 2) / cm["half"]
        px = lambda u, w: (cm["W"] / 2 + (u - cm["c"][0]) * sc, cm["H"] / 2 - (w - cm["c"][1]) * sc)
        ims = {m: plt.imread(OUT / f"mesh_{a}_sag_{m}_solo.png") for m in ("ref", "raw", "final")}
        al = np.max([im[..., 3] for im in ims.values()], 0) > 0.02; yy, xx = np.where(al)
        x0, x1, y0, y1 = xx.min() - 10, xx.max() + 10, yy.min() - 10, yy.max() + 10; h_, w_ = y1 - y0, x1 - x0; asp = 0.95
        if h_ / w_ < asp:
            y0, y1 = y0 - (asp * w_ - h_) / 2, y1 + (asp * w_ - h_) / 2
        else:
            x0, x1 = x0 - (h_ / asp - w_) / 2, x1 + (h_ / asp - w_) / 2
        for ax, m in zip(axs, ("ref", "raw", "final")):
            ax.imshow(ims[m]); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
            if m != "ref":
                ax.contour(ims["ref"][..., 3], levels=[0.5], colors="#1a1a1a", linewidths=0.5)
            for k_, d in enumerate(RG):
                cx, cy = px(*PROJ["sag"](J["joints"]["ref"][GON[d][4]]))
                ax.text(cx, cy, str(k_ + 1), fontsize=5.2, ha="center", va="center", color="white", fontweight="bold",
                        bbox=dict(boxstyle="circle,pad=0.15", fc="#222", ec="white", lw=0.5))

    def gonio(ax, a, d, k_):
        pu, U, ground = gdirs(a, d); E = MJ[a]["err"]
        if ground:
            ax.plot([0, -pu[0]], [0, -pu[1]], color="#9a9a9a", lw=0.8, ls=(0, (2, 1.5)))          # vertical reference
            pts = [-pu]
        else:
            ax.plot([0, 0.75 * pu[0]], [0, 0.75 * pu[1]], color="#b5b5b5", lw=4.0, solid_capstyle="round")  # parent bone (aligned)
            pts = [0.75 * pu]
        ang = {m: np.degrees(np.arctan2(U[m][1], U[m][0])) for m in U}
        for m in ("raw", "final"):              # exaggerate the deviation from the mocap bone by KX
            dv = (ang[m] - ang["ref"] + 180) % 360 - 180; th = np.radians(ang["ref"] + KX * dv); U[m] = np.array([np.cos(th), np.sin(th)])
        for m in ("raw", "final"):
            a0, a1 = sorted((ang["ref"], ang["ref"] + KX * ((ang[m] - ang["ref"] + 180) % 360 - 180)))
            ax.add_patch(Wedge((0, 0), 0.95, a0, a1, facecolor=COL[m], alpha=0.35, lw=0))
        ax.plot([0, U["ref"][0]], [0, U["ref"][1]], color="#1a1a1a", lw=2.2, solid_capstyle="butt", zorder=3)
        for m in ("raw", "final"):
            ax.plot([0, U[m][0]], [0, U[m][1]], color=COL[m], lw=1.1, zorder=4)
        ax.plot(0, 0, "o", ms=3, color="#222", zorder=5)
        pts += [U[m] for m in U]; P = np.array(pts + [[0, 0]]); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; r = max(hi - lo) / 2 + 0.12
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{k_ + 1}: {NM[d]}", fontsize=6.3, color="#333", pad=1)
        ax.text(0.5, -0.04, f"Raw {abs(E['raw'][d]):.0f}°\nHiCal {abs(E['final'][d]):.0f}°", transform=ax.transAxes, ha="center", va="top",
                fontsize=6.1, color="#333", linespacing=1.1)

    VD = OUT / "video"; have_vid = all((VD / f"overlay_{a}_{VCAM[a]}.png").exists() for a in ("squat", "sts", "dj"))
    figA = plt.figure(figsize=(7.1, 8.2 if have_vid else 5.6)); nr = 4 if have_vid else 3
    gA = figA.add_gridspec(nr, 1, height_ratios=[1, 1, 1, 1.4][:nr], hspace=0.28); AXS = {}
    for r, (a, lab) in enumerate((("squat", "Squat"), ("sts", "Sit-to-stand"), ("dj", "Drop jump"))):
        g = gA[r].subgridspec(1, 7, width_ratios=[1, 1, 1, 0.10, 0.78, 0.78, 0.78], wspace=0.06)
        RG = sag_dofs(a); axs = [figA.add_subplot(g[k]) for k in range(3)]; mesh_row(axs, a, RG); AXS[a] = axs
        gax = [figA.add_subplot(g[4 + k]) for k in range(3)]; AXS[a + "_g"] = gax
        for k_, d in enumerate(RG):
            gonio(gax[k_], a, d, k_)
        axs[0].text(-0.06, 0.5, lab, transform=axs[0].transAxes, rotation=90, ha="right", va="center", fontsize=7.6, fontweight="bold", color="#333")
        if r == 0:
            for ax, m in zip(axs, ("ref", "raw", "final")):
                ax.set_title({"ref": "Mocap", "raw": "Raw pipeline", "final": "HiCal"}[m], fontsize=7.5, color=COL[m] if m != "ref" else "#333",
                             fontweight="bold", pad=3)
    if have_vid:
        g3 = gA[3].subgridspec(1, 3, wspace=0.05); AXS["vid"] = []
        for k, (a, lab) in enumerate((("squat", "Squat"), ("sts", "Sit-to-stand"), ("dj", "Drop jump"))):
            ax = figA.add_subplot(g3[k]); im = plt.imread(VD / f"overlay_{a}_{VCAM[a]}.png"); ax.imshow(im)
            ax.axis("off"); ax._lab = lab; AXS["vid"].append(ax)
    for a_ in figA.axes:
        a_.apply_aspect()
    top = lambda axs: max(x.get_position().y1 for x in axs)
    ya = top(AXS["squat"] + AXS["squat_g"])
    g0, g2 = AXS["squat_g"][0].get_position(), AXS["squat_g"][2].get_position()
    figA.text((g0.x0 + g2.x1) / 2, ya + 0.022, "Joint angle at the numbered joints\n(parent bone aligned; deviation from mocap drawn 3×)", ha="center", va="bottom", fontsize=7.2,
              fontweight="bold", color="#333", linespacing=1.15)
    hs = [Patch(facecolor="#DCD6C8", edgecolor="#999"), Patch(facecolor="#E09A6E"), Patch(facecolor="#78A9D9"), Line2D([], [], color="#1a1a1a", lw=0.7),
          Line2D([], [], color="#b5b5b5", lw=4), Line2D([], [], color="#1a1a1a", lw=2.2), Line2D([], [], color=COL["raw"], lw=1.2), Line2D([], [], color=COL["final"], lw=1.2)]
    figA.legend(hs, ["Mocap", "Raw pipeline", "HiCal", "Mocap outline", "Parent bone", "Mocap bone", "Raw bone", "HiCal bone"], loc="lower center",
                bbox_to_anchor=(0.5, ya + 0.062), ncol=8, frameon=False, fontsize=6.4, handlelength=1.3, handleheight=0.8, columnspacing=1.0)
    figA.text(0.01, ya + 0.022, "a", fontsize=11, fontweight="bold")
    if have_vid:
        yc = top(AXS["vid"]); figA.text(0.01, yc + 0.03, "b", fontsize=11, fontweight="bold")
        for ax in AXS["vid"]:
            pp = ax.get_position(); figA.text((pp.x0 + pp.x1) / 2, yc + 0.006, f"{ax._lab} (Cam1)", ha="center", va="bottom", fontsize=7.2, color="#333")
        yl = min(ax.get_position().y0 for ax in AXS["vid"])
        hv = [Line2D([], [], color="#ffffff", lw=4.5, path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=6, foreground="#555")]),
              Line2D([], [], color=COL["raw"], lw=2), Line2D([], [], color=COL["final"], lw=2)]
        figA.legend(hv, ["Mocap", "Raw pipeline", "HiCal"], loc="upper center", bbox_to_anchor=(0.5, yl - 0.005), ncol=3, frameon=False, fontsize=7)
    figA.savefig(OUT / "fig_visual_A.png", dpi=300, bbox_inches="tight"); figA.savefig(OUT / "fig_visual_A.pdf", bbox_inches="tight")

    # ---------------- figure B: joint-angle curves ----------------
    fig = plt.figure(figsize=(7.1, 6.0)); gb = fig.add_gridspec(len(SHOW), len(ACTS), hspace=0.42, wspace=0.32); rows = []
    for c, (a, an) in enumerate(ACTS):
        t = trials[a]; Y = {m: z[f"{t}|{m}"] for m in ("ref", "raw", "final")}; x = np.linspace(0, 100, len(Y["ref"]))
        for r, (d, dn) in enumerate(SHOW):
            ax = fig.add_subplot(gb[r, c]); j = H.ROT.index(d)
            for m in ("ref", "raw", "final"):
                ax.plot(x, Y[m][:, j], color=COL[m], ls=LS[m], lw=LW[m], alpha=0.45 if m == "ref" else 1, zorder={"ref": 1, "raw": 2, "final": 3}[m])
            e = {m: float(np.sqrt(((Y[m][:, j] - Y["ref"][:, j]) ** 2).mean())) for m in ("raw", "final")}; rows.append(dict(act=a, trial=t, dof=d, **e))
            ax.text(0.03, 0.97, f"RMSE {e['raw']:.1f}° → {e['final']:.1f}°", transform=ax.transAxes, va="top", fontsize=6.3, color="#333")
            ax.set_xlim(0, 100); ax.tick_params(length=2, labelsize=6.5); ax.margins(y=0.25)
            if r == 0:
                ax.set_title(an, fontsize=8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{dn}\n(deg)", fontsize=7.2)
            if r == len(SHOW) - 1:
                ax.set_xlabel("Trial time (%)", fontsize=7)
            else:
                ax.set_xticklabels([])
    hl = [Line2D([], [], color=COL[m], ls=LS[m], lw=LW[m], alpha=0.45 if m == "ref" else 1) for m in ("ref", "raw", "final")]
    fig.legend(hl, [LAB[m] for m in ("ref", "raw", "final")], loc="lower right", bbox_to_anchor=(0.985, 0.93), ncol=3, frameon=False, fontsize=7.5)
    fig.savefig(OUT / "fig_visual_B.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "fig_visual_B.pdf", bbox_inches="tight")
    sel = dict(participant=s, gain=gain, cohort_median_gain=med, gain_rank_of_10=float(rk), trials=trials, mesh_frames=mf, keyframes=[float(tg[k]) for k in kf],
               trial_rmse=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
               trial_mean18={a: dict(raw=H.rmse(z[f"{trials[a]}|raw"], z[f"{trials[a]}|ref"]), final=H.rmse(z[f"{trials[a]}|final"], z[f"{trials[a]}|ref"])) for a, _ in ACTS})
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8"); print(json.dumps(sel["trial_mean18"], indent=1))


if __name__ == "__main__":
    main()
