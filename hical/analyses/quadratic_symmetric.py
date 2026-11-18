# Part of the HiCal code release. Research-stage name: cx21r_ridge_sym_20261022.py (see docs/MODULE_MAP.md).
"""Follow-up of CX21Q - ridge variants with the bilateral constraint (same Fold / draws / stacking weights as CX21Q).
  Q-ridge-sym    : HiCal linear block + quadratic block by ridge (alpha by inner LOSO) with shared R/L coefficients
  ridge-quad-sym : plain personal quadratic ridge (CX21Q ridge-quad) with shared R/L coefficients
Appends to the CX21Q outputs as quad_comparators_r.csv / quad_comparators_r_metrics.csv. Usage: python -m hical.analyses.quadratic_symmetric <cfg>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.derived_metrics as A17  # noqa: E402
import hical.analyses.quadratic_variants as Q21  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.core.quadratic as HQ  # noqa: E402


class RidgeQuadSym(Q21.RidgeQuad):
    def __init__(self, M, Q, tr, acts):
        ridge0 = HQ.ridge; HQ.ridge = lambda rs, Ps, al: HQ.symm(ridge0(rs, Ps, al))
        try:
            super().__init__(M, Q, tr, acts)
        finally:
            HQ.ridge = ridge0

    def predict(self, C, tests):
        ridge0 = HQ.ridge; HQ.ridge = lambda rs, Ps, al: HQ.symm(ridge0(rs, Ps, al))
        try:
            return super().predict(C, tests)
        finally:
            HQ.ridge = ridge0


def run(cfg):
    name, loader, acts, _ = FA.CFG[cfg]; T = loader(); rows, mets = [], []
    for s in sorted({d["s"] for d in T}):
        F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}")
        V = {"Q-ridge-sym": HQ.QuadG(F.M, F.tr, acts, mode="ridge", sym=True), "ridge-quad-sym": RidgeQuadSym(F.M, F.Q, F.tr, acts)}
        for sc in ["walk x1", "walk+squat", "one-each"]:
            acc = defaultdict(list)
            for di, C in enumerate(S[sc]):
                tests = [d for d in F.own if all(d is not c for c in C)]; P, _, _, w = F.predict(C, tests)
                for k, m in V.items():
                    xs = m.predict(C, tests); fx = [w[d["a"]] * x + (1 - w[d["a"]]) * c for d, x, c in zip(tests, xs, P["carstensen"])]
                    for d, x, f in zip(tests, xs, fx):
                        acc[(k, "centre", d["a"])].append(H.rmse(x, d["Y"])); acc[(k, "stacked", d["a"])].append(H.rmse(f, d["Y"]))
                        if sc == "one-each":
                            mets.append(dict(config=cfg, sub=s, draw=di, act=d["a"], t=d["t"], method=k, stage="stacked", **A17.metrics(f)))
            for (k, st, a), v in acc.items():
                rows.append(dict(config=cfg, sub=s, scheme=sc, method=k, stage=st, act=a, rmse=float(np.mean(v))))
        print(cfg, s, "done", {k: getattr(v, "alpha", None) for k, v in V.items()}, flush=True)
    od = Q21.OUT / cfg; pd.DataFrame(rows).to_csv(od / "quad_comparators_r.csv", index=False); pd.DataFrame(mets).to_csv(od / "quad_comparators_r_metrics.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
