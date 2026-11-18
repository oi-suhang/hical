# Part of the HiCal code release. Research-stage name: popterm_selection_20261026.py (see docs/MODULE_MAP.md).
"""Population term g_a: which candidate was selected for each activity x degree of freedom, how much it reduced the error of held-out
participants, and how close it is to two bounds (frozen v4 code path: hical.core.model.C5.fit_A -> hical.core.population.Model; no new method).
For every outer LOSO fold (test participant s): fit C5.fit_A on the other participants (inner LOSO picks one of none / const / lin /
ridge_1/10/100 per activity x DOF), evaluate on ALL trials of s (no calibration): RMSE per DOF of raw, the selected candidate, and every
candidate fitted on the same training participants.
Bounds (both use the test participants' results, descriptive only):
  selection oracle : per activity x DOF, the single candidate with the lowest mean outer RMSE over participants (best fixed choice in hindsight);
  in-sample fit    : each candidate refitted on ALL participants including s, best one per activity x DOF (the test participant's data used
                     for fitting: how far a population function of this form could go if it had seen the person).
Output: outputs/final/popterm/<cfg>_cells.csv, <cfg>_picks.csv; printed summaries."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/final" + ("_sumedi_full_20261104" if H.C5.FULL else "")) / "popterm"; OUT.mkdir(parents=True, exist_ok=True)
CFG = {"opencap": (H.load_opencap, H.OC_ACTS), "sumedi": (H.load_sumedi, H.SU_ACTS)}


def rmse(P, Y):
    return np.sqrt(np.mean((P - Y) ** 2, 0))


_DATA = {}


def _sub(job):
    """one held-out participant (subjects in parallel with env FA_WORKERS > 1; deterministic, output unchanged)."""
    cfg, s = job
    if cfg not in _DATA:
        load, acts = CFG[cfg]; T = load(); H.C8.setup(acts)
        _DATA[cfg] = (T, acts, {a: C1.Model([d for d in T if d["a"] == a], H.BE) for a in acts})   # in-sample fits (all participants)
    T, acts, full = _DATA[cfg]; rows, picks = [], []
    tr = [d for d in T if d["s"] != s]; te = [d for d in T if d["s"] == s]
    for a in acts:
        M = C1.Model([d for d in tr if d["a"] == a], H.BE)
        picks += [dict(cfg=cfg, sub=s, act=a, dof=H.ROT[j], pick=C1.METHODS[M.pick[j]]) for j in range(H.ND)]
        for d in [d for d in te if d["a"] == a]:
            X, Y = d[H.BE], d["Y"]
            rec = {"raw": rmse(X, Y), "selected": rmse(X - M(X), Y)}
            for m in C1.METHODS:
                rec["cand:" + m] = rmse(X - C1.Model.pred_m(M.F, m, X), Y)
                rec["insample:" + m] = rmse(X - C1.Model.pred_m(full[a].F, m, X), Y)
            for k, v in rec.items():
                rows += [dict(cfg=cfg, sub=s, act=a, t=d["t"], dof=H.ROT[j], method=k, rmse=v[j]) for j in range(H.ND)]
    print(cfg, s, flush=True)
    return rows, picks


def run(cfg):
    import os
    from concurrent.futures import ProcessPoolExecutor
    load, _ = CFG[cfg]; subs = sorted({d["s"] for d in load()}); jobs = [(cfg, s) for s in subs]
    nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    D = pd.DataFrame([r for x in res for r in x[0]]); P = pd.DataFrame([r for x in res for r in x[1]])
    D.to_csv(OUT / f"{cfg}_cells.csv", index=False); P.to_csv(OUT / f"{cfg}_picks.csv", index=False)
    return D, P


if __name__ == "__main__":
    for cfg in sys.argv[1:] or CFG:
        run(cfg)
