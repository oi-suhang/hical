# Part of the HiCal code release. Research-stage name: results_comparison_20261105.py (see docs/MODULE_MAP.md).
"""One comparison table of HiCal against existing methods, for the manuscript (main-text Table 1).
Two conditions, same calibration draws and held-out trials as the main analysis:
  all    : one calibration trial per activity, all activities scored (calibrated targets)
  notcal : one walking and one squat trial calibrated, the remaining activities scored (target not calibrated)
Methods: raw; static-pose offset; per-participant constant offsets (one constant, or one per calibrated activity; Donahue et al.
2026 style); faithful Carstensen constant- and proportional-bias models; pooled conversion with a shared random intercept;
personally fine-tuned GRU (OpenCap and the 10-participant SUMediPose subset only); HiCal; constant-offset oracle.
Aggregation as tables_by_target: participant mean over the target activities, then mean over participants; paired difference
comparator - HiCal with participant bootstrap 95% CI and number of participants for whom HiCal was better.
Sources: outputs/final/opencap, outputs/final_sumedi_full_20261104/sumedi (+ outputs/final/sumedi for the 10-participant GRU).
Output: docs/results_20261104/comparison.md and printed LaTeX rows.  Usage: python -m hical.analyses.comparison_table"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402

O = Path(f"{_hp.OUT}"); DOC = Path(f"{_hp.OUT}/paper/results_20261104")
SRC = {"opencap": O / "final/opencap", "sumedi": O / "final_sumedi_full_20261104/sumedi", "sumedi10": O / "final/sumedi"}
CAL = {"opencap": {"walk+squat": {"walk", "squat"}, "one-each": {"walk", "squat", "sts", "dj"}},
       "sumedi": {"walk+squat": {"walk", "squat"}, "one-each": {"walk", "squat", "sqj"}}}
METHODS = [("raw", "Raw pipeline"), ("static-offset", "Static-pose offset"), ("const-person", "Constant offset, one per participant"),
           ("const-act", "Constant offset, one per activity"), ("carst-BA", "Carstensen, constant bias"),
           ("carst-DA", "Carstensen, proportional bias"), ("carst-2004", "Carstensen 2004 linear conversion (AltReg)"),
           ("carst-2004p", "Carstensen 2004 + personal BLUP"), ("seq2seq", "BlazePose-Seq2Seq (Hulleck 2024), population"),
           ("pooled-shared-ri", "Pooled conversion, shared random intercept"),
           ("gru-ft", "Personally fine-tuned GRU"), ("final", "HiCal"), ("oracle-trial-align", "Constant-offset oracle")]


def cells(src):
    d = [pd.read_csv(src / "cells.csv")]
    for f, keep in (("const_baseline.csv", {"const-person", "const-act"}), ("carstensen_faithful.csv", {"carst-BA", "carst-DA"})):
        x = pd.read_csv(src / f); d.append(x[x.method.isin(keep)])
    for f in ("carst2004.csv", "carst2004p.csv", "seq2seq.csv"):   # Carstensen 2004 (cx18d), + personal BLUP
        if (src / f).exists():                                     # (cx18e), BlazePose-Seq2Seq reproduction (cx22)
            d.append(pd.read_csv(src / f))
    if (src / "learned_v3.csv").exists():
        x = pd.read_csv(src / "learned_v3.csv"); x = x[x.method == "gru-ft"]
        d.append(x.groupby(["config", "sub", "scheme", "method", "act"], as_index=False).rmse.mean())
    return pd.concat(d, ignore_index=True)


def table(src, cal):
    D = cells(src); out = {}
    for cond, sc, scored in (("all", "one-each", lambda a: True), ("notcal", "walk+squat", lambda a: a not in cal["walk+squat"])):
        g = D[(D.scheme == sc) & D.act.map(scored)]
        S = g.groupby(["sub", "method"]).rmse.mean().unstack()
        for m, _ in METHODS:
            if m not in S or S[m].isna().all():
                continue
            if m == "final":
                out[(cond, m)] = dict(rmse=S[m].dropna().mean(), n=int(S[m].notna().sum())); continue
            x = S[[m, "final"]].dropna(); rec = dict(rmse=x[m].mean(), n=len(x))
            if True:
                d = (x[m] - x["final"]).values[:, None]; lo, hi = C1.boot(d)
                rec.update(diff=d.mean(), lo=lo[0], hi=hi[0], better=int((d > 0).sum()))
            out[(cond, m)] = rec
    return out


def cell(r):
    if r is None:
        return "--", "--"
    if "diff" not in r:
        return f"\\textbf{{{r['rmse']:.2f}}}", "--"
    f = lambda v: f"${v:.2f}$" if v < 0 else f"{v:.2f}"
    return f"{r['rmse']:.2f}", f"{f(r['diff'])} ({f(r['lo'])}, {f(r['hi'])}); {r['better']}/{r['n']}"


def main():
    T = {"opencap": table(SRC["opencap"], CAL["opencap"]), "sumedi": table(SRC["sumedi"], CAL["sumedi"]),
         "sumedi10": table(SRC["sumedi10"], CAL["sumedi"])}
    md = ["# HiCal against existing methods (main-text Table 1 source)", "",
          "RMSE over 18 DOF (deg); difference = comparator - HiCal [95% CI]; better = participants for whom HiCal was better.", ""]
    tex = []
    for cond, title in (("all", "One trial per activity, all activities scored"), ("notcal", "Walking and squat calibrated, other activities scored")):
        md += [f"## {title}", "", "| method | OpenCap | diff | SUMediPose (25) | diff | SUMediPose (10, GRU only) |", "|---|---|---|---|---|---|"]
        tex.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for m, name in METHODS:
            oc, su, s10 = T["opencap"].get((cond, m)), T["sumedi"].get((cond, m)), T["sumedi10"].get((cond, m))
            if oc is None and su is None:
                continue
            a, b = cell(oc); c, e = cell(su)
            md.append(f"| {name} | {a} | {b} | {c} | {e} | {cell(s10)[0]} / {cell(s10)[1] if m != 'final' else ''} |")
            tex.append(f"{name} & {a} & {b} & {c} & {e} \\\\")
        md.append(""); tex.append("\\midrule")
    (DOC / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print("\n".join(tex))
    for k in ("all",):
        print("SU10 GRU vs HiCal:", T["sumedi10"].get((k, "gru-ft")), T["sumedi10"].get((k, "final")))


if __name__ == "__main__":
    main()
