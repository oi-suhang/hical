# Part of the HiCal code release. Research-stage name: cx21e_learned_v3_20261022.py (see docs/MODULE_MAP.md).
"""Learned comparators and fixed 50/50 ensembles re-run against the FROZEN v3 Final (HiCal-final-Q + re-estimated stacking).
Same packed bi-GRU recipe, windows, 3 seeds and population/fine-tune schedule as cx16g (pop_nets / personal_preds); the personal
residual net is fine-tuned on the residual of the branch it corrects (final -> final+nn, final-L -> final-L+nn).
Methods: raw, hical-final, hical-final-q, final-L, final, gru-pop, gru-ft, final+nn, final-L+nn,
         ens(final) = 0.5 final + 0.5 gru-ft, ens(final+nn), ens(final-L), ens(final-L+nn),
         gru-pair = 0.5 gru-ft(seed i) + 0.5 gru-ft(seed j) (equal number of networks control; pairs (0,1),(0,2),(1,2) -> 'seed' = pair id).
Output: outputs/final/<cfg>/learned_v3.csv (same columns as learned_fixed.csv). Usage: python -m hical.comparators.gru_comparators <cfg>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.gru as E  # noqa: E402
import hical.comparators.gru_ensemble as G  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = FA.OUT                                                       # outputs/final, or final_sumedi_full_20261104 with SUMEDI_SET=full


SCHEMES = __import__("os").environ.get("LEARN_SCHEMES", "walk x1,one-each").split(","); _DATA = {}   # schemes and parallel participants by env


def _sub(job):
    """one held-out participant (env FA_WORKERS > 1: participants in parallel; every network is seeded on creation)."""
    cfg, s = job
    if cfg not in _DATA:
        name, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]; rows = []
    if True:
        F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}"); tr = F.tr
        pops = {sd: G.pop_nets(tr, F.M.R, acts, sd, 40) for sd in E.SEEDS}
        for sc in SCHEMES:
            if sc not in S:
                continue
            acc = defaultdict(list)
            for C in S[sc]:
                tests = [d for d in F.own if all(d is not c for c in C)]; P, _, _, _ = F.predict(C, tests); Pc, _, _, _ = F.predict(C, C)
                for m in ["raw", "hical-final", "hical-final-q", "final-L", "final"]:
                    for d, x in zip(tests, P[m]):
                        acc[(m, -1, d["a"])].append(H.rmse(x, d["Y"]))
                gft = {}
                for sd, (gst, zst, norms) in pops.items():
                    mx, sx, sr, _ = norms; g = E.make(sd, len(acts)); g.load_state_dict(gst)
                    gpop = [d[H.BE] - E.infer(g, d, acts, mx, sx, sr) for d in tests]
                    gft[sd], fnn = G.personal_preds(F.M, F.M.R, tr, C, tests, P["final"], Pc["final"], acts, sd, 40, gst, zst, norms)
                    _, lnn = G.personal_preds(F.M, F.M.R, tr, C, tests, P["final-L"], Pc["final-L"], acts, sd, 40, gst, zst, norms)
                    for i, d in enumerate(tests):
                        out = {"gru-pop": gpop[i], "gru-ft": gft[sd][i], "final+nn": fnn[i], "final-L+nn": lnn[i]}
                        out["ens(final)"] = 0.5 * P["final"][i] + 0.5 * gft[sd][i]; out["ens(final+nn)"] = 0.5 * fnn[i] + 0.5 * gft[sd][i]
                        out["ens(final-L)"] = 0.5 * P["final-L"][i] + 0.5 * gft[sd][i]; out["ens(final-L+nn)"] = 0.5 * lnn[i] + 0.5 * gft[sd][i]
                        for m, x in out.items():
                            acc[(m, sd, d["a"])].append(H.rmse(x, d["Y"]))
                for k, (i1, i2) in enumerate([(0, 1), (0, 2), (1, 2)]):
                    for i, d in enumerate(tests):
                        acc[("gru-pair", k, d["a"])].append(H.rmse(0.5 * (gft[E.SEEDS[i1]][i] + gft[E.SEEDS[i2]][i]), d["Y"]))
            for (m, sd, a), v in acc.items():
                rows.append(dict(config=cfg, sub=s, scheme=sc, method=m, seed=sd, act=a, rmse=float(np.mean(v))))
        print(cfg, s, "done", flush=True)
    return rows


def run(cfg):
    import os
    from concurrent.futures import ProcessPoolExecutor
    name, loader, acts, _ = FA.CFG[cfg]; jobs = [(cfg, s) for s in sorted({d["s"] for d in loader()})]; nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    pd.DataFrame([r for x in res for r in x]).to_csv(OUT / cfg / "learned_v3.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
