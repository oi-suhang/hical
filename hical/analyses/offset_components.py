# Part of the HiCal code release. Research-stage name: review_exp_20261209.py (see docs/MODULE_MAP.md).
"""Analyses added in December 2026: quantities that need the fitted fold models but no inner refits.
Per outer LOSO fold (training = all other participants), M = hical.core.model.Final(train) as in hical.core.evaluation, then
  - population-term oracle: the population term A = x - g_a(x) - mu_a, followed by subtracting each test trial's own mean residual
    (the bound of any constant correction applied AFTER the population term; uses the test data, reference only);
  - checks: population term alone ('A') and the raw-output oracle ('oracle-trial-align') recomputed, to match cells.csv;
  - variance components per DOF: tau2_a (between-participant variance of the personal offset), sigma2_a (between-trial variance of
    trial means within a participant), rho (common cross-activity correlation, compound symmetry), mu_a;
  - trial counts per participant and activity.
Per-trial values are aggregated over the SAME calibration draws as hical.core.evaluation (main_schemes, seed '<cfg>|<sub>'), so the rows pair
with cells.csv.  An extra job fits the model on all participants (variance components only, plus the unstructured covariance).
Env: SUMEDI_SET=full for the 25-participant SUMediPose set; FA_WORKERS for parallel folds.
Output: <OUT>/review_20261209/<cfg>/{cells_extra,vc_folds,vc_full,trials}.csv (read by attribution_tables and attribution_summary)
Usage: python -m hical.analyses.offset_components <opencap|sumedi>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/review_20261209"); _DATA = {}


def _vc_rows(VC, acts, cfg, s, kind):
    rows = []
    for j in range(H.ND):
        S, s2, mu = VC[j]; tau = np.sqrt(np.diag(S))
        rho = float(S[0, 1] / (tau[0] * tau[1])) if len(acts) > 1 and tau[0] * tau[1] > 0 else np.nan
        for k, a in enumerate(acts):
            rows.append(dict(config=cfg, fold=s, kind=kind, dof=H.ROT[j], act=a, tau2=float(S[k, k]), sigma2=float(s2[k]), rho=rho, mu=float(mu[k]),
                             **({f"r_{acts[i]}": float(S[k, i] / (tau[k] * tau[i])) for i in range(len(acts))} if kind == "un" else {})))
    return rows


def _sub(job):
    cfg, s = job
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]; H.C8.setup(acts)
    if s is None:                                                     # all participants: variance components only
        M = H.Final(T, acts, extra=True)
        return [], _vc_rows(M.VC, acts, cfg, "all", "cs") + _vc_rows(M.VCu, acts, cfg, "all", "un"), []
    tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]
    M = H.Final(tr, acts); H.C8.setup(acts); AI = H.C5.AI
    per = {}
    for d in own:
        x, y = d[H.BE], d["Y"]; A = x - M.g[d["a"]](x) - M.mu[AI[d["a"]]]
        per[d["t"]] = {"A": H.rmse(A, y), "oracle-after-pop": H.rmse(A - (A - y).mean(0), y), "oracle-trial-align": H.rmse(x - (x - y).mean(0), y), "raw": H.rmse(x, y)}
    cells = []
    for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
        acc = defaultdict(list)
        for C in Cs:
            for d in own:
                if all(d is not c for c in C):
                    for m, v in per[d["t"]].items():
                        acc[(m, d["a"])].append(v)
        for (m, a), v in acc.items():
            cells.append(dict(config=cfg, sub=s, scheme=sc, method=m, act=a, rmse=float(np.mean(v))))
    trials = [dict(config=cfg, sub=s, act=a, n_trials=sum(d["a"] == a for d in own), frames=int(sum(len(d["Y"]) for d in own if d["a"] == a))) for a in acts]
    print(cfg, s, "done", flush=True)
    return cells, _vc_rows(M.VC, acts, cfg, s, "cs"), trials


def run(cfg):
    from concurrent.futures import ProcessPoolExecutor
    _, loader, _, _ = FA.CFG[cfg]; subs = sorted({d["s"] for d in loader()}); jobs = [(cfg, None)] + [(cfg, s) for s in subs]
    nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    od = OUT / cfg; od.mkdir(parents=True, exist_ok=True)
    vc = pd.DataFrame([r for x in res for r in x[1]])
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(od / "cells_extra.csv", index=False)
    vc[vc.fold != "all"].to_csv(od / "vc_folds.csv", index=False); vc[vc.fold == "all"].to_csv(od / "vc_full.csv", index=False)
    pd.DataFrame([r for x in res for r in x[2]]).to_csv(od / "trials.csv", index=False); print("saved", od, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
