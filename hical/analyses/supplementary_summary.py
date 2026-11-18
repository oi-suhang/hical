# Part of the HiCal code release. Research-stage name: cx28_exp_summary_20261107.py (see docs/MODULE_MAP.md).
"""Summary tables of the additional experiments (A per-DOF, E tuned Seq2Seq, F timing, G learning curve);
B (inverse dynamics) and D (waveform) write their own summaries.  Robust to unfinished runs (summarises what exists).
Output: outputs/exp_20261107/summary_A_E_F_G.md.  Usage: python -m hical.analyses.supplementary_summary"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402

ROOT = Path(f"{_hp.OUT}/exp_20261107"); O = Path(f"{_hp.OUT}")
SRC = {"opencap": O / "final/opencap", "sumedi": O / "final_sumedi_full_20261104/sumedi"}
NAMES = {"opencap": "OpenCap", "sumedi": "SUMediPose"}


def ci(d):
    d = np.asarray(d)[:, None]; lo, hi = C1.boot(d); return f"{d.mean():.2f} ({lo[0]:.2f}, {hi[0]:.2f}); {int((d > 0).sum())}/{len(d)}"


def part_a(md):
    md += ["## A. Per-DOF RMSE (deg), one trial per activity, all activities scored", "",
           "participant mean over activities, then over participants; difference raw - HiCal with participant bootstrap 95% CI; n = participants improved", ""]
    for cfg in ("opencap", "sumedi"):
        fs = sorted((ROOT / "perdof" / cfg).glob("*.csv"))
        if not fs:
            continue
        D = pd.concat([pd.read_csv(f) for f in fs]); D = D[D.scheme == "one-each"]
        P = D.groupby(["sub", "method"])[H.ROT].mean()                     # mean over activities (as the main tables)
        md += [f"### {NAMES[cfg]} ({D['sub'].nunique()} participants)", "", "| DOF | raw | HiCal | raw - HiCal |", "|---|---|---|---|"]
        for c in H.ROT + ["mean"]:
            r = P.xs("raw", level="method"); f = P.xs("final", level="method")
            a, b = (r[H.ROT].mean(1), f[H.ROT].mean(1)) if c == "mean" else (r[c], f[c])
            md.append(f"| {c} | {a.mean():.2f} | {b.mean():.2f} | {ci(a - b)} |")
        t = D.drop_duplicates("sub")[["t_fit_s", "t_correct_s", "n_train"]]
        md += ["", f"F. HiCal timing ({NAMES[cfg]}): fitting all population terms incl. inner refits {t.t_fit_s.median():.0f} s per held-out participant "
                   f"(range {t.t_fit_s.min():.0f}-{t.t_fit_s.max():.0f}, one CPU core, {int(t.n_train.iloc[0])} training participants); "
                   f"correcting one calibration draw (all test trials) {t.t_correct_s.median():.2f} s.", ""]
    return md


def part_e(md):
    md += ["## E. BlazePose-Seq2Seq with per-fold Bayesian search vs fixed configuration", ""]
    for cfg in ("opencap", "sumedi"):
        f = SRC[cfg] / "seq2seq_tuned.csv"
        if not f.exists():
            md += [f"{NAMES[cfg]}: not finished", ""]; continue
        D = pd.concat([pd.read_csv(f), pd.read_csv(SRC[cfg] / "seq2seq.csv"), pd.read_csv(SRC[cfg] / "cells.csv").query("method in ['raw', 'final']")])
        subs = sorted(pd.read_csv(f)["sub"].unique()); md += [f"### {NAMES[cfg]} ({len(subs)} participants)", "", "| condition | raw | fixed | tuned | HiCal | fixed - tuned | tuned - HiCal |", "|---|---|---|---|---|---|---|"]
        cal = {"opencap": {"walk", "squat"}, "sumedi": {"walk", "squat"}}[cfg]
        for cond, sc, keep in (("one each, all scored", "one-each", lambda a: True), ("walk+squat, others scored", "walk+squat", lambda a: a not in cal)):
            g = D[(D.scheme == sc) & D.act.map(keep) & D["sub"].isin(subs)].groupby(["sub", "method"]).rmse.mean().unstack()
            md.append(f"| {cond} | {g['raw'].mean():.2f} | {g['seq2seq'].mean():.2f} | {g['seq2seq-tuned'].mean():.2f} | {g['final'].mean():.2f} | "
                      f"{ci(g['seq2seq'] - g['seq2seq-tuned'])} | {ci(g['seq2seq-tuned'] - g['final'])} |")
        tr = pd.read_csv(SRC[cfg] / "seq2seq_tuned_train.csv")
        md += ["", "chosen configurations: layers " + str(tr.layers.value_counts().sort_index().to_dict()) + "; optimizer " + str(tr.opt.value_counts().to_dict())
               + "; loss " + str(tr["loss"].value_counts().to_dict()) + f"; units median {tr.units.median():.0f}; epochs median {tr.epochs.median():.0f}", ""]
    return md


def part_g(md):
    fs = sorted((ROOT / "lc" / "sumedi").glob("*.csv"))
    if not fs:
        return md + ["## G. Learning curve: not finished", ""]
    D = pd.concat([pd.read_csv(f) for f in fs]); full = pd.read_csv(SRC["sumedi"] / "cells.csv")
    md += ["## G. Training-set size (SUMediPose), HiCal RMSE (deg)", "", "| training participants | one each, all scored | walk+squat, others scored | participants | fit time (s, median) |", "|---|---|---|---|---|"]
    rows = []
    for n, g in D.groupby("n_train"):
        r = []
        for sc, keep in (("one-each", lambda a: True), ("walk+squat", lambda a: a not in {"walk", "squat"})):
            x = g[(g.scheme == sc) & (g.method == "final") & g.act.map(keep)]; r.append(x.groupby("sub")[H.ROT].mean().mean(1).mean())
        rows.append((n, r, g["sub"].nunique(), g.drop_duplicates("sub").t_fit_s.median()))
    for sc_full in [None]:
        a = full[(full.scheme == "one-each") & (full.method == "final")].groupby("sub").rmse.mean().mean()
        b = full[(full.scheme == "walk+squat") & (full.method == "final") & ~full.act.isin(["walk", "squat"])].groupby("sub").rmse.mean().mean()
        raw = full[(full.scheme == "one-each") & (full.method == "raw")].groupby("sub").rmse.mean().mean()
    for n, r, k, t in rows:
        md.append(f"| {n} | {r[0]:.2f} | {r[1]:.2f} | {k} | {t:.0f} |")
    md += [f"| 24 (main analysis) | {a:.2f} | {b:.2f} | 25 | |", f"| raw pipeline | {raw:.2f} | | | |", ""]
    return md


def main():
    md = ["# 2026-11-07 experiments: A, E, F, G", ""]
    md = part_a(md); md = part_e(md); md = part_g(md)
    (ROOT / "summary_A_E_F_G.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
