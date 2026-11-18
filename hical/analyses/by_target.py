# Part of the HiCal code release. Research-stage name: tables_by_target_20261025.py (see docs/MODULE_MAP.md).
"""Split results by whether the TARGET activity was calibrated (frozen v4 outputs, no refit).
Cells: per participant x calibration scheme x activity RMSE (cells.csv, carstensen_faithful.csv, learned_v3.csv averaged over seeds).
  target not calibrated: walk x1 -> non-walking activities; walk+squat -> activities other than walking and squat;
                         'others' (unseen.csv) -> every other activity calibrated once, target not (HiCal family, P branch only).
  target calibrated    : one-each -> all activities; walk x1 -> walking; walk+squat -> walking and squat.
Per participant: mean over the cells of a condition; then mean over participants; paired differences vs HiCal ('final') with
participant bootstrap 95% CI (hical.core.population.boot, same as tables.md) and number of participants for whom HiCal is better.
Output: outputs/final/by_target.csv and printed LaTeX-ready rows."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402

import hical.core.evaluation as FA  # noqa: E402

R = FA.OUT                                                          # SUMEDI_SET=full: final_sumedi_full_20261104, SUMediPose only
CFGS = ["sumedi"] if FA.H.C5.FULL else ["opencap", "sumedi"]
CAL = {"opencap": {"none": set(), "walk x1": {"walk"}, "walk+squat": {"walk", "squat"}, "one-each": {"walk", "squat", "sts", "dj"}},
       "sumedi": {"none": set(), "walk x1": {"walk"}, "walk+squat": {"walk", "squat"}, "one-each": {"walk", "squat", "sqj"}}}


def cells(cfg):
    a = pd.read_csv(R / cfg / "cells.csv")
    b = pd.read_csv(R / cfg / "carstensen_faithful.csv"); b = b[b.method != "final"]
    D = [a, b]
    if (R / cfg / "learned_v3.csv").exists():                       # GRU comparators (not run on the full SUMediPose set)
        c = pd.read_csv(R / cfg / "learned_v3.csv"); c = c[c.method.isin(["gru-ft", "gru-pop", "final+nn"])]
        D.append(c.groupby(["config", "sub", "scheme", "method", "act"], as_index=False).rmse.mean())
    D = pd.concat(D, ignore_index=True)
    D["calibrated"] = [act in CAL[cfg][sc] for act, sc in zip(D.act, D.scheme)]
    return D


def boot(d):
    d = np.asarray(d, float)[:, None]; lo, hi = C1.boot(d); return d.mean(), lo[0], hi[0], int((d > 0).sum()), len(d)


METHODS = ["raw", "carstensen", "carst-BA", "carst-DA", "pooled-shared-ri", "gru-ft", "ridge-quad+stack", "final"]
rows = []
for cfg in CFGS:
    D = cells(cfg)
    conds = [("not", "walk x1", False), ("not", "walk+squat", False), ("cal", "one-each", True), ("cal", "walk x1", True), ("cal", "walk+squat", True)]
    for kind, sc, calb in conds:
        g = D[(D.scheme == sc) & (D.calibrated == calb)]
        S = g.groupby(["sub", "method"]).rmse.mean().unstack()
        for m in METHODS:
            if m in S and S[m].notna().all():
                rec = dict(cfg=cfg, kind=kind, cond=sc, method=m, rmse=S[m].mean())
                if m != "final":
                    rec.update(zip(["diff", "lo", "hi", "nbetter", "n"], boot(S[m] - S["final"])))
                rows.append(rec)
    U = pd.read_csv(R / cfg / "unseen.csv"); U = U[U.scheme == "others"]
    S = U.groupby(["sub", "method"]).rmse.mean().unstack()
    for m in ["raw", "carstensen", "pooled-shared-ri", "ridge-quad+stack", "final"]:
        rec = dict(cfg=cfg, kind="not", cond="others", method=m, rmse=S[m].mean())
        if m != "final":
            rec.update(zip(["diff", "lo", "hi", "nbetter", "n"], boot(S[m] - S["final"])))
        rows.append(rec)
T = pd.DataFrame(rows); T.to_csv(R / "by_target.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string())
