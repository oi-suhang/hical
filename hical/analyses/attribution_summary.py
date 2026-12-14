# Part of the HiCal code release. Research-stage name: review_analyze_20261209.py (see docs/MODULE_MAP.md).
"""Numbers from the analyses added in December 2026, from the main evaluation and hical.analyses.offset_components / comparators.gru_others:
  W1  Table 2 rows (population term only, unshrunk offset, non-hierarchical comparator, oracles) and the step increments;
  W2  share of the error reduction obtained without calibration (Results and Discussion);
  W3  personally fine-tuned GRU cells, including the 'all other activities' scheme (Supplementary Table S3);
  W6  variance components and trial counts (Supplementary Table S4, Section S7);
  W7  fraction of participant x activity x DOF cells with 90% interval coverage below 0.80.
Paired differences use the participant bootstrap of the manuscript (hical.core.population.boot: percentile, participants resampled).
Output: <OUT>/review_20261209/analysis.md.  Usage: python -m hical.analyses.attribution_summary"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402

O = Path(_hp.OUT); R = O / "review_20261209"
SRC = {"opencap": O / "final/opencap", "sumedi": O / "final_sumedi_full_20261104/sumedi"}
NAME = {"opencap": "OpenCap", "sumedi": "SUMediPose"}; md = []


def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)][:, None]; lo, hi = C1.boot(d)
    return f"{d.mean():+.3f} ({lo[0]:+.3f}, {hi[0]:+.3f}); {int((d > 0).sum())}/{len(d)}"


def subj(D, acts=None):
    if acts is not None:
        D = D[D.act.isin(acts)]
    return D.groupby(["scheme", "method", "sub"]).rmse.mean().unstack("method")


def cells(cfg):
    D = pd.read_csv(SRC[cfg] / "cells.csv"); X = R / cfg / "cells_extra.csv"
    if X.exists():
        E = pd.read_csv(X); E = E[E.method == "oracle-after-pop"]; D = pd.concat([D, E])
    return D



def main():
    R.mkdir(parents=True, exist_ok=True)
    # ---------------------------------------------------------------- W1: Table 2 candidate rows and step increments
    md.append("## W1. Calibrated targets, one trial per activity (Table 2 scheme): candidate rows, paired difference comparator - Ours\n")
    for cfg in SRC:
        S = subj(cells(cfg)).loc["one-each"]
        md.append(f"\n### {NAME[cfg]} (n = {len(S)})\n\n| method | RMSE | comparator - Ours (95% CI); n Ours better |\n|---|---|---|")
        for m, lab in [("raw", "Raw"), ("A", "Population term only"), ("A+unshrunk", "Population term + unshrunk personal offset per activity"),
                       ("hical", "Population term + correlated personal offset (BLUP)"), ("hical-final", "+ personal pose slope (gated)"),
                       ("hical-final-q", "+ quadratic"), ("final-L", "Ours without quadratic (stacked)"), ("ridge-quad+stack", "Non-hierarchical (stacked)"),
                       ("oracle-trial-align", "Oracle on raw output"), ("oracle-after-pop", "Oracle after population term")]:
            if m in S.columns:
                md.append(f"| {lab} | {S[m].mean():.2f} | {boot(S[m] - S['final'])} |")
        md.append(f"| Ours | {S['final'].mean():.2f} | |")
        md.append("\nStep increments (previous minus next; positive = the step lowers error):")
        for a, b, lab in [("A+unshrunk", "hical", "offset -> correlated offset"), ("hical", "hical-final", "+ slope (incl. gate)"), ("hical-final", "hical-final-q", "+ quadratic"),
                          ("hical-final-q", "final", "+ stacking"), ("final-L", "final", "quadratic within the stacked method (manuscript 0.044/0.118)"),
                          ("hical", "final", "all pose terms + stacking over pop + correlated offset"), ("A+unshrunk", "final", "all over pop + unshrunk offset")]:
            md.append(f"- {lab}: {boot(S[a] - S[b])}")

    # ---------------------------------------------------------------- W2: calibration-free share
    md.append("\n## W2. Share of the reduction obtained without calibration\n")
    for cfg, unc in [("opencap", ["sts", "dj"]), ("sumedi", ["sqj"])]:
        D = cells(cfg); A = subj(D); g1 = A.loc["one-each"]; g0 = A.loc["none"]
        md.append(f"\n### {NAME[cfg]}\n- calibrated targets, one per activity: raw {g1['raw'].mean():.2f}, no calibration {g0['final'].mean():.2f}, Ours {g1['final'].mean():.2f}; "
                  f"calibration-free part {g1['raw'].mean() - g0['final'].mean():.2f} of {g1['raw'].mean() - g1['final'].mean():.2f} "
                  f"({(g1['raw'].mean() - g0['final'].mean()) / (g1['raw'].mean() - g1['final'].mean()) * 100:.0f}%); no calibration - Ours {boot(g0['final'] - g1['final'])}; raw - no calibration {boot(g1['raw'] - g0['final'])}")
        U = subj(D, unc); u1 = U.loc["walk+squat"]; u0 = U.loc["none"].loc[u1.index]
        md.append(f"- uncalibrated targets {unc} after walking + squat calibration: raw {u1['raw'].mean():.2f}, no calibration {u0['final'].mean():.2f}, Ours {u1['final'].mean():.2f}; "
                  f"no calibration - Ours {boot(u0['final'] - u1['final'])}; share without calibration {(u1['raw'].mean() - u0['final'].mean()) / (u1['raw'].mean() - u1['final'].mean()) * 100:.0f}%")
        W = subj(D, [a for a in D.act.unique() if a != "walk"]); w1 = W.loc["walk x1"]; w0 = W.loc["none"].loc[w1.index]
        md.append(f"- uncalibrated targets after one walking trial: raw {w1['raw'].mean():.2f}, no calibration {w0['final'].mean():.2f}, Ours {w1['final'].mean():.2f}; no calibration - Ours {boot(w0['final'] - w1['final'])}")
        Uu = pd.read_csv(SRC[cfg] / "unseen.csv"); P = Uu.groupby(["scheme", "method", "sub"]).rmse.mean().unstack("method")
        o, n = P.loc["others"], P.loc["none"].loc[P.loc["others"].index]
        md.append(f"- all other activities calibrated (each target in turn): raw {o['raw'].mean():.2f}, no calibration {n['final'].mean():.2f}, Ours {o['final'].mean():.2f}; no calibration - Ours {boot(n['final'] - o['final'])}")
        # single walking trial on calibrated walking targets (manuscript 0.97/1.30 from raw)
        Wk = subj(D, ["walk"]); k1 = Wk.loc["walk x1"]; k0 = Wk.loc["none"].loc[k1.index]
        md.append(f"- walking target, one walking trial: raw {k1['raw'].mean():.2f}, no calibration {k0['final'].mean():.2f}, Ours {k1['final'].mean():.2f}")
        # Q7: 16 % / 12 % in the limitations
        T = Uu[Uu.target == "walk"].groupby(["scheme", "method", "sub"]).rmse.mean().unstack("method")
        if "same" in T.index.get_level_values(0):
            sub = T.loc["same"].index.intersection(T.loc["others"].index)
            rw, no, ot, sa = (T.loc[x].loc[sub] for x in ("none", "none", "others", "same"))
            md.append(f"- walking target (n = {len(sub)}): raw {rw['raw'].mean():.3f}, none {no['final'].mean():.3f}, others {ot['final'].mean():.3f}, same {sa['final'].mean():.3f}; "
                      f"share vs raw {(rw['raw'].mean() - ot['final'].mean()) / (rw['raw'].mean() - sa['final'].mean()) * 100:.0f}%, vs no calibration "
                      f"{(no['final'].mean() - ot['final'].mean()) / (no['final'].mean() - sa['final'].mean()) * 100:.0f}%")

    # ---------------------------------------------------------------- W3: GRU cells
    md.append("\n## W3. Personally fine-tuned GRU\n")
    for cfg in SRC:
        files = [f for f in ["learned_v3.csv", "learned_lite_walksquat.csv"] if (SRC[cfg] / f).exists()]
        L = pd.concat([pd.read_csv(SRC[cfg] / f).assign(src=f) for f in files])
        acts = sorted(L.act.unique()); md.append(f"\n### {NAME[cfg]} (sources {files})")
        for sc in ["walk x1", "walk+squat", "one-each"]:
            g = L[(L.scheme == sc)]
            if g.empty:
                continue
            src = g.src.iloc[0]; g = g[g.src == src]
            cal = {"walk x1": ["walk"], "walk+squat": ["walk", "squat"], "one-each": acts}[sc]
            for part, aa in [("calibrated", cal), ("not calibrated", [a for a in acts if a not in cal])]:
                if not aa:
                    continue
                h = g[g.act.isin(aa)]
                ft = h[h.method == "gru-ft"].groupby(["seed", "sub"]).rmse.mean().unstack("seed")
                fn = h[h.method == "final"].groupby("sub").rmse.mean()
                if ft.empty:
                    continue
                m = ft.mean(1); sub = m.index.intersection(fn.index)
                md.append(f"- {sc}, {part} ({','.join(aa)}): GRU-ft {m.mean():.2f} (seed means {', '.join(f'{x:.2f}' for x in ft.mean(0))}), Ours (same rows) {fn.loc[sub].mean():.2f}; GRU - Ours {boot(m.loc[sub] - fn.loc[sub])}")
        X = SRC[cfg] / "learned_others.csv"
        if X.exists():
            G = pd.read_csv(X); U = pd.read_csv(SRC[cfg] / "unseen.csv"); U = U[(U.scheme == "others")]
            ft = G[G.method == "gru-ft"].groupby(["seed", "sub"]).rmse.mean().unstack("seed"); m = ft.mean(1)
            fn = U[U.method == "final"].groupby("sub").rmse.mean(); sub = m.index.intersection(fn.index)
            md.append(f"- all other activities (new run): GRU-ft {m.mean():.2f} (seed means {', '.join(f'{x:.2f}' for x in ft.mean(0))}), Ours {fn.loc[sub].mean():.2f}; GRU - Ours {boot(m.loc[sub] - fn.loc[sub])}")

    # ---------------------------------------------------------------- W7: conditional coverage of the reference intervals
    md.append("\n## W7. 90% intervals: fraction of participant-activity-DOF cells with coverage below 0.80\n")
    for cfg in SRC:
        I = pd.read_csv(SRC[cfg] / "intervals.csv"); I = I[I.level == 0.9]; cc = [c for c in I.columns if c.startswith("cov_")]
        for sc in ["none", "walk x1", "walk+squat", "one-each"]:
            parts = []
            for m in ["hical-interval", "pooled-quantile", "stratified-quantile"]:
                g = I[(I.scheme == sc) & (I.method == m)]
                if len(g):
                    v = g[cc].to_numpy().ravel(); parts.append(f"{m} {np.mean(v < 0.8) * 100:.1f}% (mean {v.mean():.3f})")
            md.append(f"- {NAME[cfg]} {sc}: " + "; ".join(parts))

    # ---------------------------------------------------------------- W6: variance components and trials
    md.append("\n## W6. Variance components (all participants; trial-mean residuals after the population term)\n")
    for cfg in SRC:
        V = R / cfg / "vc_full.csv"
        if not V.exists():
            continue
        V = pd.read_csv(V); cs = V[V.kind == "cs"].copy(); cs["icc"] = cs.tau2 / (cs.tau2 + cs.sigma2)
        md.append(f"\n### {NAME[cfg]}\n\n| DOF | rho | " + " | ".join(f"tau ({a})" for a in cs.act.unique()) + " | " + " | ".join(f"sigma ({a})" for a in cs.act.unique()) + " | ICC range |\n|" + "---|" * (3 + 2 * cs.act.nunique()))
        for dof, g in cs.groupby("dof", sort=False):
            md.append(f"| {dof} | {g.rho.iloc[0]:.2f} | " + " | ".join(f"{np.sqrt(x):.2f}" for x in g.tau2) + " | " + " | ".join(f"{np.sqrt(x):.2f}" for x in g.sigma2) + f" | {g.icc.min():.2f}-{g.icc.max():.2f} |")
        md.append(f"\nmedian rho {cs.groupby('dof').rho.first().median():.2f} (range {cs.groupby('dof').rho.first().min():.2f} to {cs.groupby('dof').rho.first().max():.2f}); "
                  f"median ICC tau2/(tau2+sigma2) {cs.icc.median():.2f} (IQR {cs.icc.quantile(.25):.2f}-{cs.icc.quantile(.75):.2f})")
        un = V[V.kind == "un"]
        if len(un):
            rc = [c for c in un.columns if c.startswith("r_")]; md.append("unstructured activity correlation (shared over DOFs):\n\n" + un.groupby("act", sort=False)[rc].first().round(2).to_markdown())
        F = pd.read_csv(R / cfg / "vc_folds.csv"); fr = F[F.kind == "cs"].groupby(["fold", "dof"]).rho.first()
        md.append(f"\nacross folds: rho per DOF, median of fold SD {fr.groupby('dof').std().median():.3f}; folds x DOFs with rho > 0.95: {(fr > 0.95).mean() * 100:.1f}%, rho < 0.05: {(fr < 0.05).mean() * 100:.1f}%; "
                  f"tau2 < 1e-3 deg2 (boundary): {(F[F.kind == 'cs'].tau2 < 1e-3).mean() * 100:.1f}% of fold x DOF x activity")
        Tr = pd.read_csv(R / cfg / "trials.csv")
        md.append(f"\ntrials per participant and activity:\n\n" + Tr.groupby("act").n_trials.describe()[["count", "mean", "min", "max"]].round(1).to_markdown() + f"\n\ntotal trials {Tr.n_trials.sum()}")

    (R / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
