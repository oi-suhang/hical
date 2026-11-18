# Part of the HiCal code release. Research-stage name: cx18e_carstensen2004_blup_20261106.py (see docs/MODULE_MAP.md).
"""Carstensen (2004) linear conversion WITH the same personal adaptation as the constant-bias and
proportional-bias comparators (cx18c): after the population AltReg conversion (cx18d, per fold and DOF, read from
carst2004_params.csv), the trial-mean residuals (converted video - mocap) follow the one-way model
  r_ir = delta + gamma_i + e_ir   (item i = participant x activity, replicate r = trial; REML on the training participants)
and gamma_i is predicted by BLUP from the held-out participant's calibration trials of that activity (uncalibrated activity
-> delta only), exactly as carst-BA / carst-DA. Same calibration draws and test trials as the main tables.
Output: <FA.OUT>/<cfg>/carst2004p.csv (cells format, method 'carst-2004p').  Usage: python -m hical.comparators.carstensen2004_personal <opencap|sumedi> [workers]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.carstensen_methcomp as C18  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

_DATA = {}


class Carst2004(C18.Carst):
    def __init__(self, tr, a, b):
        self.a04, self.b04 = np.asarray(a), np.asarray(b)
        super().__init__(tr, "BA")                      # BA branch = one-way REML on residual trial means; conversion below

    def convert(self, x):
        return self.a04 + self.b04 * x                    # Carstensen (2004) eq. 4.1: E(mocap | video) = alpha + beta video


def _sub(job):
    cfg, s = job
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]
        _DATA[cfg] = (loader(), acts, pd.read_csv(FA.OUT / cfg / "carst2004_params.csv"))
    T, acts, P = _DATA[cfg]
    q = P[P["sub"] == s].sort_values("dof"); assert len(q) == H.ND
    tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; M = Carst2004(tr, q.alpha.values, q.beta.values)
    rows = []
    for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
        acc = defaultdict(list)
        for C in Cs:
            tests = [d for d in own if all(d is not c for c in C)]; xs, _ = M.predict(C, tests)
            for d, x in zip(tests, xs):
                acc[d["a"]].append(H.rmse(x, d["Y"]))
        rows += [dict(config=cfg, sub=s, scheme=sc, method="carst-2004p", act=k, rmse=float(np.mean(v))) for k, v in acc.items()]
    print(cfg, s, "done", flush=True)
    return rows


def run(cfg, nw):
    _, loader, _, _ = FA.CFG[cfg]; jobs = [(cfg, s) for s in sorted({d["s"] for d in loader()})]
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    pd.DataFrame([r for x in res for r in x]).to_csv(FA.OUT / cfg / "carst2004p.csv", index=False); print("saved", FA.OUT / cfg / "carst2004p.csv")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
