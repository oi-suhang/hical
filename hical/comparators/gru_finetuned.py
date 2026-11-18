# Part of the HiCal code release. Research-stage name: cx21e_learned_lite_20261105.py (see docs/MODULE_MAP.md).
"""Personally fine-tuned GRU only, to fill main-text Table 1: the same population GRU and personal fine-tuning as
hical.comparators.gru_comparators (packed bi-GRU, 2-s windows, seeds 0-2, 40 population / 30 fine-tune epochs, same seeds and learning
rates), without the residual networks and averages, which Table 1 does not use. Every network is created with its own seed
(E.make), so dropping the residual networks leaves the GRU training unchanged.
Env: LEARN_SCHEMES (comma list, default 'walk+squat'), FA_WORKERS (participants in parallel, default 1), SUMEDI_SET=full for the
25-participant SUMediPose run.
Output: <FA.OUT>/<cfg>/learned_lite_<schemes>.csv with columns config, sub, scheme, method (raw, final, gru-pop, gru-ft), seed, act, rmse.
Usage: python -m hical.comparators.gru_finetuned <opencap|sumedi> [sub ...]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.gru as E  # noqa: E402
import hical.comparators.gru_ensemble as G  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

SCHEMES = os.environ.get("LEARN_SCHEMES", "walk+squat").split(","); _DATA = {}


def _sub(job):
    cfg, s = job; t0 = time.time()
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]
    F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}"); tr = F.tr; rows = []
    pops = {}
    for sd in E.SEEDS:                                       # population GRU, as G.pop_nets but without the residual net
        mx, sx, sr = G.nets_for(tr, acts, sd, 40)
        Xg, Eg, Mg = E.windows(tr, [d[H.BE] - d["Y"] for d in tr], acts, mx, sx, sr)
        g = E.train(E.make(sd, len(acts)), Xg, Eg, Mg, 40, 2e-3, sd)
        pops[sd] = ({k: v.clone() for k, v in g.state_dict().items()}, (mx, sx, sr))
    for sc in SCHEMES:
        if sc not in S:
            continue
        acc = defaultdict(list)
        for C in S[sc]:
            tests = [d for d in F.own if all(d is not c for c in C)]; P, _, _, _ = F.predict(C, tests)
            for m in ["raw", "final"]:
                for d, x in zip(tests, P[m]):
                    acc[(m, -1, d["a"])].append(H.rmse(x, d["Y"]))
            for sd, (gst, (mx, sx, sr)) in pops.items():
                g = E.make(sd, len(acts)); g.load_state_dict(gst)
                gpop = [d[H.BE] - E.infer(g, d, acts, mx, sx, sr) for d in tests]
                f = E.make(sd, len(acts)); f.load_state_dict(gst)          # personal fine-tune, as G.personal_preds
                Xc, Ec, Mc = E.windows(C, [d[H.BE] - d["Y"] for d in C], acts, mx, sx, sr)
                f = E.train(f, Xc, Ec, Mc, 30, 3e-4, 200 + sd)
                gft = [d[H.BE] - E.infer(f, d, acts, mx, sx, sr) for d in tests]
                for i, d in enumerate(tests):
                    acc[("gru-pop", sd, d["a"])].append(H.rmse(gpop[i], d["Y"])); acc[("gru-ft", sd, d["a"])].append(H.rmse(gft[i], d["Y"]))
        for (m, sd, a), v in acc.items():
            rows.append(dict(config=cfg, sub=s, scheme=sc, method=m, seed=sd, act=a, rmse=float(np.mean(v))))
    print(cfg, s, "done", round((time.time() - t0) / 60, 1), "min", flush=True)
    return rows


def run(cfg, subs=None):
    from concurrent.futures import ProcessPoolExecutor
    _, loader, _, _ = FA.CFG[cfg]; subs = subs or sorted({d["s"] for d in loader()}); jobs = [(cfg, s) for s in subs]
    nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    out = FA.OUT / cfg / f"learned_lite_{'_'.join(x.replace('+', '').replace(' ', '') for x in SCHEMES)}{'' if len(subs) > 1 or not subs else '_' + subs[0]}.csv"
    pd.DataFrame([r for x in res for r in x]).to_csv(out, index=False); print("saved", out, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or None)
