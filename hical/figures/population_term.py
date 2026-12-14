# Part of the HiCal code release. Research-stage name: fig_popterm_20261026.py (see docs/MODULE_MAP.md).
"""Figure + table for the population term (from hical.analyses.population_selection outputs).
a/b: selected candidate per activity x DOF (majority over the 10 outer folds; cell text = share of folds), per dataset.
c/d: per DOF RMSE (mean over participants of trial means, all activities): raw, selected population term, selection oracle, in-sample fit.
Output: <paper figures folder of hical.figures.paper_figures>/si/figS4_popterm.pdf|png (Supplementary Figure S1) and printed summary table."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.figures.terms as FT  # noqa: E402
import hical.figures.paper_figures as S  # noqa: E402  (style; imported last so its rcParams win)

R = Path(f"{_hp.OUT}/final/popterm")
R_SU = Path(f"{_hp.OUT}/final_sumedi_full_20261104/popterm") if S.FF.SU25 else R   # env PAPER_SU=full
DOFS = ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r",
        "subtalar_angle_r", "hip_flexion_l", "hip_adduction_l", "hip_rotation_l", "knee_angle_l", "ankle_angle_l", "subtalar_angle_l",
        "lumbar_extension", "lumbar_bending", "lumbar_rotation"]
NAME = {"pelvis_tilt": "Pelvis tilt", "pelvis_list": "Pelvis list", "pelvis_rotation": "Pelvis rotation", "lumbar_extension": "Lumbar extension",
        "lumbar_bending": "Lumbar bending", "lumbar_rotation": "Lumbar rotation"}
for sd, sn in (("r", "R"), ("l", "L")):
    NAME.update({f"hip_flexion_{sd}": f"Hip flexion {sn}", f"hip_adduction_{sd}": f"Hip adduction {sn}", f"hip_rotation_{sd}": f"Hip rotation {sn}",
                 f"knee_angle_{sd}": f"Knee flexion {sn}", f"ankle_angle_{sd}": f"Ankle dorsiflexion {sn}", f"subtalar_angle_{sd}": f"Subtalar {sn}"})
ACTN = {"walk": "Walking", "squat": "Squat", "sts": "Sit-to-stand", "dj": "Drop jump", "sqj": "Squat jump"}
CAND = ["none", "const", "lin", "ridge_1", "ridge_10", "ridge_100"]
CLAB = {"none": "None", "const": "Constant", "lin": "Linear", "ridge_1": "Ridge", "ridge_10": "Ridge", "ridge_100": "Ridge"}
CCOL = {"None": "#E6E6E6", "Constant": "#C7DCEF", "Linear": "#6BAED6", "Ridge": "#08519C"}


def summarise(cfg):
    r = R_SU if cfg == "sumedi" else R; D = pd.read_csv(r / f"{cfg}_cells.csv"); P = pd.read_csv(r / f"{cfg}_picks.csv")
    sub = D.groupby(["sub", "act", "dof", "method"]).rmse.mean().reset_index()         # trial mean per participant x activity x DOF
    best = sub[sub.method.str.startswith("cand:")].groupby(["act", "dof", "method"]).rmse.mean().reset_index()
    best = best.loc[best.groupby(["act", "dof"]).rmse.idxmin()].set_index(["act", "dof"]).method      # selection oracle: fixed choice in hindsight
    ins = sub[sub.method.str.startswith("insample:")].groupby(["sub", "act", "dof"]).rmse.min()        # best in-sample candidate (per cell)
    piv = sub.pivot_table(index=["sub", "act", "dof"], columns="method", values="rmse")
    piv["oracle_sel"] = [piv.loc[i, best.loc[(i[1], i[2])]] for i in piv.index]
    ins_b = sub[sub.method.str.startswith("insample:")].groupby(["act", "dof", "method"]).rmse.mean().reset_index()
    ins_b = ins_b.loc[ins_b.groupby(["act", "dof"]).rmse.idxmin()].set_index(["act", "dof"]).method
    piv["insample"] = [piv.loc[i, ins_b.loc[(i[1], i[2])]] for i in piv.index]
    return piv[["raw", "selected", "oracle_sel", "insample"]].reset_index(), P


def main():
    fig = plt.figure(figsize=(S.W2, 7.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.42, wspace=0.42, left=0.15, right=0.98, top=0.93, bottom=0.1)
    lines = []
    for k, cfg in enumerate(["opencap", "sumedi"]):
        V, P = summarise(cfg); acts = list(dict.fromkeys(P.act)); nf = P["sub"].nunique()
        P["lab"] = P.pick.map(CLAB)
        maj = P.groupby(["act", "dof"]).lab.agg(lambda x: x.value_counts().index[0]); share = P.groupby(["act", "dof"]).lab.agg(lambda x: x.value_counts().iloc[0] / len(x))
        a = fig.add_subplot(gs[0, k])
        for i, d in enumerate(DOFS):
            for j, act in enumerate(acts):
                lab = maj.loc[(act, d)]; a.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=CCOL[lab], ec="white", lw=0.8))
                if share.loc[(act, d)] < 1:
                    a.text(j, i, f"{share.loc[(act, d)] * nf:.0f}", ha="center", va="center", fontsize=5.5, color="white" if lab in ("Ridge", "Linear") else "black")
        a.set_xlim(-0.5, len(acts) - 0.5); a.set_ylim(len(DOFS) - 0.5, -0.5); a.set_xticks(range(len(acts))); a.set_xticklabels([ACTN[x] for x in acts], rotation=30, ha="right")
        a.set_yticks(range(len(DOFS))); a.set_yticklabels([NAME[d] for d in DOFS], fontsize=6.3); a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(f"{S.DS[cfg]}: selected population model", loc="left"); fig.canvas.draw(); bb = a.get_position(); fig.text(0.01 + 0.5 * k, bb.y1 + 0.012, "ab"[k], fontsize=8, fontweight="bold")
        # per-DOF RMSE
        b = fig.add_subplot(gs[1, k]); G = V.groupby(["sub", "dof"])[["raw", "selected", "oracle_sel", "insample"]].mean().groupby("dof").mean().loc[DOFS]
        y = np.arange(len(DOFS))
        b.hlines(y, G.selected, G.raw, color="#BBBBBB", lw=1.2)
        b.plot(G.raw, y, "o", color=S.C["raw"], ms=3.2, label="Raw")
        b.plot(G.insample, y, "|", color="#D9692A", ms=7, mew=1.4, label="Fitted including the test participant")
        b.plot(G.oracle_sel, y, "x", color="#2CA02C", ms=4, mew=1.2, label="Best choice in hindsight")
        b.plot(G.selected, y, "o", color=S.C["final"], ms=3.2, label="Selected (held-out)")
        b.set_yticks(y); b.set_yticklabels([NAME[d] for d in DOFS], fontsize=6.3); b.set_ylim(len(DOFS) - 0.5, -0.5); b.set_xlabel("RMSE without personal calibration (°)")
        b.set_title(f"{S.DS[cfg]}: error by degree of freedom", loc="left"); bb = b.get_position(); fig.text(0.01 + 0.5 * k, bb.y1 + 0.012, "cd"[k], fontsize=8, fontweight="bold")
        if k == 1:
            pass
        W = V.groupby("sub")[["raw", "selected", "oracle_sel", "insample"]].mean()
        sel_gain = FT.boot(W.raw - W.selected); gap_sel = FT.boot(W.selected - W.oracle_sel); gap_in = FT.boot(W.selected - W.insample)
        cap = (W.raw - W.selected).mean() / (W.raw - W.insample).mean()
        lines.append(f"{S.DS[cfg]}: raw {W.raw.mean():.2f} -> selected {W.selected.mean():.2f} (gain {sel_gain[0]:.3f} [{sel_gain[1]:.3f},{sel_gain[2]:.3f}] "
                     f"{int(((W.raw - W.selected) > 0).sum())}/{len(W)}); hindsight best {W.oracle_sel.mean():.2f} (gap {gap_sel[0]:.3f} [{gap_sel[1]:.3f},{gap_sel[2]:.3f}]); "
                     f"in-sample {W.insample.mean():.2f} (gap {gap_in[0]:.3f}); share of in-sample gain achieved {cap:.0%}")
        lines.append("  picks: " + P.lab.value_counts(normalize=True).round(3).to_dict().__repr__())
        lines.append("  per-DOF gain (raw-selected): " + ", ".join(f"{NAME[d]} {G.raw[d] - G.selected[d]:+.2f}" for d in DOFS))
    hs = [plt.Rectangle((0, 0), 1, 1, color=CCOL[c]) for c in CCOL]
    fig.legend(hs, list(CCOL), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), title=None)
    h2, l2 = b.get_legend_handles_labels(); fig.legend(h2, l2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3)

    out = S.OUT / "si"; fig.savefig(out / "figS4_popterm.pdf"); fig.savefig(out / "figS4_popterm.png", dpi=300)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
