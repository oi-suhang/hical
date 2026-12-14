# Part of the HiCal code release. Research-stage name: fig_bodymap_20261204.py (see docs/MODULE_MAP.md).
# -*- coding: utf-8 -*-
"""CMPB Figure 4 (2026-12-04, replaces the hierarchy forest plot): where on the body the error lies and how much HiCal removes.
One calibration trial per activity, all activities scored; RMSE of each degree of freedom averaged over activities within a
participant and then over participants (the numbers of Supplementary Table S10).
Per dataset (a OpenCap, b SUMediPose):
  body maps  - front view, raw pipeline and HiCal; each disc is a joint coloured by the mean RMSE of its degrees of freedom
               (lumbar: extension, bending, rotation; pelvis: tilt, list, rotation; hip: flexion, adduction, rotation;
               knee flexion; ankle dorsiflexion; subtalar angle), left and right separately; shared colour scale;
  dot plot   - each degree of freedom, left and right averaged, raw pipeline (open) to HiCal (filled).
Data: <OUT>/exp_20261107/perdof/<cfg>/<sub>.csv (hical.analyses.per_dof_and_learning_curve), scheme one-each, methods raw and final.
Usage: python -m hical.figures.body_map OUT.pdf [PREVIEW.png]   (hical.figures.make_paper writes Figure_4.pdf)"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

MM = 1 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 1.0, "xtick.major.width": 1.0, "xtick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
BLUE, GREY = "#08519C", "#7F7F7F"
ROOT = f"{_hp.OUT}/exp_20261107/perdof/"
ROT = ("pelvis_tilt pelvis_list pelvis_rotation hip_flexion_r hip_adduction_r hip_rotation_r knee_angle_r ankle_angle_r subtalar_angle_r "
       "hip_flexion_l hip_adduction_l hip_rotation_l knee_angle_l ankle_angle_l subtalar_angle_l lumbar_extension lumbar_bending lumbar_rotation").split()


def load(cfg):
    """Participant means over activities -> mean over participants, for raw and HiCal; returns two Series indexed by DOF."""
    D = pd.concat([pd.read_csv(f) for f in glob.glob(ROOT + cfg + "/*.csv")])
    D = D[D.scheme == "one-each"]
    P = D.groupby(["sub", "method"])[ROT].mean()
    return P.xs("raw", level="method").mean(), P.xs("final", level="method").mean(), D["sub"].nunique()


# joints on the body: position (front view: the participant's right on the viewer's left) and the DOFs averaged there
JOINTS = {"lumbar": ((0.0, 6.75), ["lumbar_extension", "lumbar_bending", "lumbar_rotation"]),
          "pelvis": ((0.0, 5.62), ["pelvis_tilt", "pelvis_list", "pelvis_rotation"]),
          "hip_r": ((-0.62, 5.0), ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r"]),
          "hip_l": ((0.62, 5.0), ["hip_flexion_l", "hip_adduction_l", "hip_rotation_l"]),
          "knee_r": ((-0.66, 2.85), ["knee_angle_r"]), "knee_l": ((0.66, 2.85), ["knee_angle_l"]),
          "ankle_r": ((-0.66, 0.85), ["ankle_angle_r"]), "ankle_l": ((0.66, 0.85), ["ankle_angle_l"]),
          "subtalar_r": ((-1.05, 0.12), ["subtalar_angle_r"]), "subtalar_l": ((1.05, 0.12), ["subtalar_angle_l"])}
SEGS = [((0, 8.9), (0, 8.4)), ((-0.62, 5.0), (-0.66, 2.85)), ((0.62, 5.0), (0.66, 2.85)),
        ((-0.66, 2.85), (-0.66, 0.85)), ((0.66, 2.85), (0.66, 0.85)), ((-0.66, 0.85), (-1.05, 0.12)), ((0.66, 0.85), (1.05, 0.12)),
        ((-1.12, 8.25), (-1.42, 6.75)), ((1.12, 8.25), (1.42, 6.75)), ((-1.42, 6.75), (-1.55, 5.35)), ((1.42, 6.75), (1.55, 5.35))]
TORSO = [(-1.15, 8.35), (1.15, 8.35), (0.78, 6.2), (0.88, 5.0), (-0.88, 5.0), (-0.78, 6.2)]
CMAP, NORM = plt.get_cmap("YlOrRd"), Normalize(0, 13)


def body(ax, vals, title, lr=False):
    for (x0, y0), (x1, y1) in SEGS:
        ax.plot([x0, x1], [y0, y1], color="#DCDCDC", lw=4.6, solid_capstyle="round", zorder=1)
    ax.add_patch(plt.Polygon(TORSO, closed=True, color="#E4E4E4", lw=0, zorder=1, joinstyle="round"))
    ax.add_patch(plt.Circle((0, 9.25), 0.55, color="#DCDCDC", zorder=1))
    for name, ((x, y), dofs) in JOINTS.items():
        v = float(np.mean([vals[d] for d in dofs]))
        ax.scatter([x], [y], s=70, color=CMAP(NORM(v)), edgecolor="#444444", linewidth=0.5, zorder=3)
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-0.6, 10.0); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=7, pad=2)
    if lr:
        ax.text(-1.05, -0.45, "R", ha="center", va="top", fontsize=6.5, color="#555555")
        ax.text(1.05, -0.45, "L", ha="center", va="top", fontsize=6.5, color="#555555")


ROWS = [("Lumbar extension", ["lumbar_extension"]), ("Lumbar bending", ["lumbar_bending"]), ("Lumbar rotation", ["lumbar_rotation"]), None,
        ("Pelvis tilt", ["pelvis_tilt"]), ("Pelvis list", ["pelvis_list"]), ("Pelvis rotation", ["pelvis_rotation"]), None,
        ("Hip flexion", ["hip_flexion_r", "hip_flexion_l"]), ("Hip adduction", ["hip_adduction_r", "hip_adduction_l"]),
        ("Hip rotation", ["hip_rotation_r", "hip_rotation_l"]), None,
        ("Knee flexion", ["knee_angle_r", "knee_angle_l"]), ("Ankle dorsiflexion", ["ankle_angle_r", "ankle_angle_l"]),
        ("Subtalar angle", ["subtalar_angle_r", "subtalar_angle_l"])]


def dots(ax, raw, hc, xlabel):
    y, ys, labs = 0.0, [], []
    for r in ROWS:
        if r is None:
            y += 0.5; continue
        lab, dofs = r
        a, b = float(np.mean([raw[d] for d in dofs])), float(np.mean([hc[d] for d in dofs]))
        ax.plot([b, a], [y, y], color="#C6C6C6", lw=1.6, zorder=1, solid_capstyle="butt")
        ax.plot(a, y, "o", ms=4.2, mfc="white", mec=GREY, mew=1.0, zorder=3)
        ax.plot(b, y, "o", ms=4.2, color=BLUE, mec="white", mew=0.5, zorder=4)
        ys.append(y); labs.append(lab); y += 1.0
    ax.set_yticks(ys); ax.set_yticklabels(labs); ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.6); ax.set_xlim(0, 13); ax.set_xticks(range(0, 14, 2))
    ax.spines["left"].set_visible(False)
    for xv in range(2, 14, 2):
        ax.axvline(xv, color="#EEEEEE", lw=0.6, zorder=0)
    if xlabel:
        ax.set_xlabel("RMSE (\u00b0)")



def main(out=None, preview=None):
    fig = plt.figure(figsize=(183 * MM, 118 * MM))
    H, Y = 0.36, {"opencap": 0.575, "sumedi": 0.11}
    for cfg, name, letter in [("opencap", "OpenCap", "a"), ("sumedi", "SUMediPose", "b")]:
        raw, hc, n = load(cfg)
        y0 = Y[cfg]
        b1 = fig.add_axes([0.03, y0, 0.13, H]); b2 = fig.add_axes([0.17, y0, 0.13, H])
        body(b1, raw, "Raw pipeline", lr=True); body(b2, hc, "Ours", lr=True)
        d = fig.add_axes([0.46, y0, 0.51, H])
        dots(d, raw, hc, xlabel=(cfg == "sumedi"))
        fig.text(0.012, y0 + H + 0.035, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text(0.035, y0 + H + 0.035, "%s (%d participants)" % (name, n), fontsize=7.5, va="bottom", ha="left")
        print(cfg, n, "mean18 raw %.2f HiCal %.2f" % (raw.mean(), hc.mean()))

    # colour scale of the body maps, and the key of the dot plots
    ca = fig.add_axes([0.045, 0.045, 0.24, 0.016])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=ca, orientation="horizontal", ticks=[0, 2, 4, 6, 8, 10, 12])
    cb.outline.set_linewidth(0.6); ca.tick_params(length=2, width=0.6)
    ca.set_title("Joint RMSE, mean of its degrees of freedom (\u00b0)", fontsize=6.5, pad=2)
    hs = [Line2D([0], [0], marker="o", ls="", ms=4.2, mfc="white", mec=GREY, mew=1.0),
          Line2D([0], [0], marker="o", ls="", ms=4.2, color=BLUE, mec="white", mew=0.5)]
    fig.legend(hs, ["Raw pipeline", "Ours"], loc="upper right", bbox_to_anchor=(0.975, 0.985), ncol=2, frameon=False, fontsize=7,
               handletextpad=0.3, columnspacing=1.2)

    out = out or sys.argv[1]
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    preview = preview or (sys.argv[2] if len(sys.argv) > 2 else None)
    if preview:
        fig.savefig(preview, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
