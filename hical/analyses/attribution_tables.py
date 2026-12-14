# Part of the HiCal code release. Research-stage name: review_tables_20261209.py (see docs/MODULE_MAP.md).
"""LaTeX rows for Supplementary Table S2 (attribution of the error reduction, paired) and Table S4 (variance components).
Inputs: the main evaluation (cells.csv, unseen.csv) and hical.analyses.offset_components (cells_extra.csv, vc_full.csv).
Paired differences: participant bootstrap of the manuscript (hical.core.population.boot). No-calibration comparisons are matched by
participant and activity. Output: <OUT>/review_20261209/tableS3_rows.tex (= Supplementary Table S2; the table was renumbered), tableS4_rows.tex, s3_values.csv.
Usage: python -m hical.analyses.attribution_tables"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
O = Path(_hp.OUT); R = O / "review_20261209"
SRC = {"opencap": O / "final/opencap", "sumedi": O / "final_sumedi_full_20261104/sumedi"}
UNC = {"opencap": ["sts", "dj"], "sumedi": ["sqj"]}


def bt(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; lo, hi = C1.boot(d[:, None])
    return d.mean(), lo[0], hi[0], int((d > 0).sum()), len(d)


def cell(v, dec=2):
    m, lo, hi, k, n = v; f = lambda x: (f"{x:.{dec}f}" if x >= 0 else f"$-${-x:.{dec}f}")
    return f"{f(m)} ({f(lo)}, {f(hi)}); {k}/{n}"


def load(cfg):
    D = pd.read_csv(SRC[cfg] / "cells.csv"); E = pd.read_csv(R / cfg / "cells_extra.csv")
    return pd.concat([D, E[E.method == "oracle-after-pop"]])



def main():
    rows, vals = {}, []
    for cfg in SRC:
        D = load(cfg); P = D.pivot_table(index=["scheme", "sub", "act"], columns="method", values="rmse")
        N = P.loc["none", "final"].rename("none")

        def matched(sc, acts=None, a="none", b="final"):
            S = P.loc[sc].join(N, how="inner")
            if acts is not None: S = S[S.index.get_level_values("act").isin(acts)]
            S = S.groupby("sub").mean(); return bt(S[a] - S[b])
        allacts = sorted(D.act.unique())
        r = {}
        r["cal_walk"] = matched("walk x1"); r["cal_ws_unc"] = matched("walk+squat", UNC[cfg]); r["cal_ws_all"] = matched("walk+squat")
        r["cal_one"] = matched("one-each")
        U = pd.read_csv(SRC[cfg] / "unseen.csv"); Uo = U[U.scheme == "others"].groupby(["sub", "target"]).apply(lambda g: g.set_index("method").rmse)
        Un = U[(U.scheme == "none") & (U.method == "final")].groupby(["sub", "target"]).rmse.mean()
        J = Uo.join(Un.rename("none"), how="inner").groupby("sub").mean(); r["cal_others"] = bt(J["none"] - J["final"])
        S1 = P.loc["one-each"].groupby("sub").mean()
        for k, m in [("pop_off", "A+unshrunk"), ("orc_raw", "oracle-trial-align"), ("orc_pop", "oracle-after-pop"), ("nonhier", "ridge-quad+stack")]:
            r[k] = bt(S1[m] - S1["final"])
        for sc, key in [("walk x1", "orc_pop_walk"), ("walk+squat", "orc_pop_ws")]:
            S = P.loc[sc].groupby("sub").mean(); r[key] = bt(S["oracle-after-pop"] - S["final"])
        rows[cfg] = r
        for k, v in r.items(): vals.append(dict(config=cfg, key=k, mean=v[0], lo=v[1], hi=v[2], better=v[3], n=v[4]))
    pd.DataFrame(vals).to_csv(R / "s3_values.csv", index=False)
    # component steps (Fig. 5 order) from the manuscript's ablation output (tables.md, one trial per activity / walking + squat)
    LAB = [("cal_walk", "Calibration trials, one walking trial (all activities scored)"),
           ("cal_ws_all", "Calibration trials, walking + squat (all activities scored)"),
           ("cal_ws_unc", "Calibration trials, walking + squat (uncalibrated targets only)"),
           ("cal_others", "Calibration trials, all other activities (each target in turn)"),
           ("cal_one", "Calibration trials, one trial per activity"),
           ("pop_off", "Population term + unshrunk personal offset"),
           ("orc_raw", "Constant-offset oracle on the raw output"),
           ("orc_pop", "Constant-offset oracle after the population term"),
           ("orc_pop_walk", "\quad same, one walking trial"), ("orc_pop_ws", "\quad same, walking + squat")]
    out = [f"{lab} & {cell(rows['opencap'][k])} & {cell(rows['sumedi'][k])} \\\\" for k, lab in LAB]
    (R / "tableS3_rows.tex").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
    # S4
    o4 = []
    V = {c: pd.read_csv(R / c / "vc_full.csv") for c in SRC}
    for c in V:
        v = V[c][V[c].kind == "cs"].copy(); v["icc"] = v.tau2 / (v.tau2 + v.sigma2); V[c] = v
    for dof in V["opencap"].dof.unique():
        parts = []
        for c in SRC:
            g = V[c][V[c].dof == dof]; t = np.sqrt(g.tau2); s = np.sqrt(g.sigma2)
            parts.append(f"{g.rho.iloc[0]:.2f} & {t.min():.1f}--{t.max():.1f} & {s.min():.1f}--{s.max():.1f} & {g.icc.min():.2f}--{g.icc.max():.2f}")
        o4.append(dof.replace("_", " ") + " & " + " & ".join(parts) + " \\\\")
    (R / "tableS4_rows.tex").write_text("\n".join(o4) + "\n", encoding="utf-8"); print("\n".join(o4))


if __name__ == "__main__":
    main()
