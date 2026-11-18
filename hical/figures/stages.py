# Part of the HiCal code release. Research-stage name: fig_stages_scirep_20261027.py (see docs/MODULE_MAP.md).
"""Error after each correction step, in the computation order of HiCal (hical.core.quadratic.QuadG.predict, then stacking), for the revised
Scientific Reports manuscript. Steps: raw -> population term (g_a + mu_a) -> personal linear slope -> personal quadratic
term -> personal offset (BLUP) -> averaging with the P branch (= HiCal, 'final').
Sources: outputs/final/stages/<cfg>_cells.csv (intermediate states, same folds and draws as the final run, hical.analyses.stage_gains) and
outputs/final/<cfg>/cells.csv ('final'; the 'none' scheme: raw, A, final). Aggregation as in the paper: RMSE averaged over 18 DOF and over
trials, then over activities within a participant, then over participants. Paired step reductions with participant-bootstrap 95% CI (C1.boot).
Output: docs/paper_scirep_rev20261027/figures/fig3_stages.pdf|png and stages_table.md (numbers for the LaTeX table)."""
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
import hical.figures.paper_figures as FS  # noqa: E402  (journal rcParams, panel(), widths)

O = Path(f"{_hp.OUT}/final"); OUT = Path(f"{_hp.OUT}/paper/paper_scirep_rev20261027/figures")
STEPS = ["raw", "A", "A+lin", "A+lin+quad", "hical-final-q", "final"]
SLAB = ["Raw", "Population\nterm", "Personal\nlinear slope", "Personal\nquadratic", "Personal\noffset", "Averaging\n(HiCal)"]
SCH = ["none", "walk x1", "walk+squat", "one-each"]; SCOL = {"walk x1": "#9ECAE1", "walk+squat": "#4292C6", "one-each": "#08519C"}


def subj(cfg):
    st = pd.read_csv(O / "stages" / f"{cfg}_cells.csv")
    ce = pd.read_csv(O / cfg / "cells.csv")
    ce = ce[ce.method.isin(["raw", "A", "final"]) & ((ce.scheme == "none") | (ce.method == "final"))]
    D = pd.concat([st, ce])
    return D.groupby(["scheme", "method", "sub"]).rmse.mean().unstack("method")


def boot(d):
    d = np.asarray(d, float)[:, None]; lo, hi = C1.boot(d); return d.mean(), lo[0], hi[0], int((d > 0).sum()), len(d)


def main():
    md = ["# Error after each correction step (deg); step reduction = previous - current, participant-bootstrap 95% CI, n improved\n"]
    S = {cfg: subj(cfg) for cfg in ["opencap", "sumedi"]}
    for cfg, name in FS.DS.items():
        md.append(f"\n## {name}\n\n| scheme | " + " | ".join(s.replace(chr(10), ' ') for s in SLAB) + " |\n|" + "---|" * 7)
        for sc in SCH:
            g = S[cfg].loc[sc]
            md.append(f"| {sc} | " + " | ".join(f"{g[m].mean():.2f}" if m in g and g[m].notna().all() else "--" for m in STEPS) + " |")
        for sc in SCH:
            g = S[cfg].loc[sc]; prev = "raw"; parts = []
            for m in STEPS[1:]:
                if m in g and g[m].notna().all():
                    mu, lo, hi, n, N = boot(g[prev] - g[m]); parts.append(f"{m}: {mu:+.3f} [{lo:+.3f},{hi:+.3f}] {n}/{N}"); prev = m
            mu, lo, hi, n, N = boot(g["raw"] - g["final"]); parts.append(f"total: {mu:+.3f} [{lo:+.3f},{hi:+.3f}] {n}/{N}")
            md.append(f"- {sc}: " + "; ".join(parts))
    (OUT.parent / "stages_table.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))

    fig, ax = plt.subplots(2, 2, figsize=(FS.W2, 4.6), sharex=True)
    x = np.arange(len(STEPS))
    for c, (cfg, name) in enumerate(FS.DS.items()):
        a = ax[0, c]
        for dx, sc in zip((-0.1, 0.0, 0.1), ["walk x1", "walk+squat", "one-each"]):
            g = S[cfg].loc[sc][STEPS]; m = g.mean().values
            ci = np.array([C1.boot(g[[k]].values)[i][0] for k in STEPS for i in (0, 1)]).reshape(-1, 2)   # CI of the mean RMSE
            a.errorbar(x + dx, m, yerr=[m - ci[:, 0], ci[:, 1] - m], color=SCOL[sc], marker="o", ms=3.2, lw=1.2, capsize=1.8, label=FS.SCH[sc])
        a.set_title(f"{name}: mean over participants", loc="left"); a.set_ylabel("RMSE (°)" if c == 0 else ""); FS.panel(a, "ab"[c])
        a.grid(axis="y", color="#E5E5E5", lw=0.6); a.set_axisbelow(True)
        b = ax[1, c]; g = S[cfg].loc["one-each"][STEPS]
        for _, row in g.iterrows():
            b.plot(x, row.values, color="#C8C8C8", lw=0.8, marker="o", ms=2.0, zorder=1)
        b.plot(x, g.mean().values, color=SCOL["one-each"], lw=1.8, marker="o", ms=3.5, zorder=3, label="Mean")
        for i, v in enumerate(g.mean().values):
            b.text(i, v - 0.06 * (g.values.max() - g.values.min()), f"{v:.2f}", ha="center", va="top", fontsize=6.5, color=SCOL["one-each"], zorder=4,
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        b.set_title(f"{name}: one trial per activity, each participant", loc="left"); b.set_ylabel("RMSE (°)" if c == 0 else ""); FS.panel(b, "cd"[c])
        b.set_xticks(x); b.set_xticklabels(SLAB)
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.0, w_pad=1.2)
    fig.savefig(OUT / "fig3_stages.pdf"); fig.savefig(OUT / "fig3_stages.png", dpi=300); print("saved fig3_stages")


if __name__ == "__main__":
    main()
