# Part of the HiCal code release. Research-stage name: stage_gains_20261026.py (see docs/MODULE_MAP.md).
"""Per-stage RMSE in the computation order of Final (hical.core.quadratic.QuadG.predict), for the slide right panels:
  raw -> A (population term g_a + mu_a) -> A - z beta (personal linear pose term) -> A - z beta - phi gamma (personal quadratic term)
  -> hical-final-q (personal BLUP offset estimated on the calibration residual after both pose terms) [-> final = stacking, from cells.csv].
The two no-offset intermediate states are not in outputs/final/<cfg>/cells.csv, so they are computed here with the SAME outer folds,
models (H.Final + HQ.QuadG on the training subjects) and calibration draws (hical.core.evaluation.main_schemes seed '<cfg>|<sub>').
hical-final-q here must equal the cells.csv value (checked by stage_gains_plot). Output: outputs/final/stages/<cfg>_cells.csv
Usage: python -m hical.analyses.stage_gains <opencap|sumedi>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.core.quadratic as HQ  # noqa: E402

OUT = FA.OUT / "stages"; OUT.mkdir(parents=True, exist_ok=True)       # FA.OUT follows SUMEDI_SET=full


def stages(M, Q, C, tests):
    """same arithmetic as HQ.QuadG.predict, returning the intermediate states."""
    H.C8.setup(Q.acts); AI = H.C5.AI
    A = {id(d): d[H.BE] - M.g[d["a"]](d[H.BE]) - M.mu[AI[d["a"]]] for d in list(C) + list(tests)}
    res = {id(d): A[id(d)] - d["Y"] for d in C}; bl, bq = {}, {}
    for a in Q.acts:
        cal = [d for d in C if d["a"] == a]
        if cal:
            bl[a] = M.gate[a] * H.R13.post_slope(*M.pa[a], [H.R13.slope(res[id(d)], M.z(d)) for d in cal])
            bq[a] = Q.gq[a] * Q._bq(a, Q.pa, [res[id(d)] - M.z(d) @ bl[a] for d in cal], [Q.ph(d) for d in cal])
    li = lambda d: M.z(d) @ bl[d["a"]] if d["a"] in bl else 0.0
    qu = lambda d: Q.ph(d) @ bq[d["a"]] if d["a"] in bq else 0.0
    ci = np.array([AI[d["a"]] for d in C], int)
    if C:
        rC = np.stack([np.mean(res[id(d)] - li(d) - qu(d), 0) for d in C])
        Bh = np.stack([H.C5.blup(M.VC[j][0], M.VC[j][1], ci, rC[:, j])[0] for j in range(H.ND)], 1)
    else:
        Bh = np.zeros((len(Q.acts), H.ND))
    out = {"raw": [], "A": [], "A+lin": [], "A+lin+quad": [], "hical-final-q": []}
    for d in tests:
        x = A[id(d)]; out["raw"].append(d[H.BE]); out["A"].append(x); x = x - li(d); out["A+lin"].append(x)
        x = x - qu(d); out["A+lin+quad"].append(x); out["hical-final-q"].append(x - Bh[AI[d["a"]]])
    return out


_DATA = {}


def _sub(job):
    """one held-out participant (subjects in parallel with env FA_WORKERS > 1; per-subject seeds, output unchanged)."""
    cfg, s0 = job
    _, loader, acts, _ = FA.CFG[cfg]; T = _DATA[cfg] if cfg in _DATA else _DATA.setdefault(cfg, loader()); cells = []
    for s in [s0]:
        tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; M = H.Final(tr, acts); Q = HQ.QuadG(M, tr, acts)
        for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
            acc = defaultdict(list)
            for C in Cs:
                tests = [d for d in own if all(d is not c for c in C)]
                for m, xs in stages(M, Q, C, tests).items():
                    for d, x in zip(tests, xs):
                        acc[(m, d["a"])].append(H.rmse(x, d["Y"]))
            for (m, a), v in acc.items():
                cells.append(dict(config=cfg, sub=s, scheme=sc, method=m, act=a, rmse=float(np.mean(v))))
        print(cfg, s, "done", flush=True)
    return cells


def run(cfg):
    import os
    from concurrent.futures import ProcessPoolExecutor
    _, loader, acts, _ = FA.CFG[cfg]; T = loader(); cells = []
    jobs = [(cfg, s) for s in sorted({d["s"] for d in T})]; nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    cells, = ([r for x in res for r in (x if 1 == 1 else x[i])] for i in range(1))
    pd.DataFrame(cells).to_csv(OUT / f"{cfg}_cells.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
