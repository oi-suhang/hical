# Part of the HiCal code release. Research-stage name: cx21q_quad_comparators_20261022.py (see docs/MODULE_MAP.md).
"""v4 run (V4=True): Q = frozen ridge design; ablations Q-eb (v3), Q-eb-nogate, Q-ols, Q-sym (ridge + R/L sharing), Q-eb-sym;
outputs quad_comparators_v4*.csv. The v3 run (V4=False) is kept in outputs/final_v3_eb.
CX21Q: is the gain of Q due to generic quadratic capacity or to its estimation design? + bilateral (asymmetry) check.
Same Fold / draws / calibration sets as the main tables (outputs/final, v3). All centres are compared BEFORE stacking (same slot) and
after stacking with the Q weights of the main run (w, identical for all Q variants -> differences = the centre only);
hical-final and 'Q@wL' are stacked with the linear weights wL (= final-L and the fixed-weight Q).
Centres:
  hical-final        : linear HiCal-final (reference)
  Q (eb, gate)       : frozen Q (main method centre)
  Q-nogate           : same, c_q = 1
  Q-ols              : quadratic block without shrinkage (per-trial OLS, mean over trials), gate by inner LOSO
  Q-ridge            : HiCal linear block + quadratic block by ridge, alpha by the same inner LOSO (no EB, no gate)
  ridge-quad         : PLAIN personal quadratic residual ridge (non-hierarchical comparator): population term + per-activity personal
                       intercept + ridge on [z, phi_perp] (same features, same calibration trials), alpha by inner LOSO on the
                       training subjects (pairs of trials of the same subject and activity, population residuals cross-fitted);
                       no BLUP offsets, no EB slope, no gate; uncalibrated activity -> population term only.
  Q-sym              : Q with the same nonlinear coefficient for right/left DOF pairs (bilateral constraint)
Also writes athlete metrics (cx17) for the one-each scheme. Usage: python -m hical.analyses.quadratic_variants <cfg>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.derived_metrics as A17  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.core.quadratic as HQ  # noqa: E402

OUT = FA.OUT; V4 = True; SUF = "_v4" if V4 else ""


class RidgeQuad:
    def __init__(self, M, Q, tr, acts):
        self.M, self.Q, self.acts = M, Q, acts; sc = {a: np.zeros(len(HQ.ALPHA)) for a in acts}
        for s2 in sorted({d["s"] for d in tr}):
            own = [d for d in tr if d["s"] == s2]
            for a in acts:
                t = [d for d in own if d["a"] == a]
                for c1 in t:
                    for c2 in t:
                        if c1 is c2:
                            continue
                        r1, r2 = M.R[c1["t"], s2], M.R[c2["t"], s2]; F1, F2 = Q.f(c1), Q.f(c2)
                        for i, al in enumerate(HQ.ALPHA):
                            b = HQ.ridge([r1], [F1], al); ic = (r1 - F1 @ b).mean(0)
                            sc[a][i] += np.sqrt(((r2 - ic - F2 @ b) ** 2).mean(0)).mean()
        self.alpha = {a: HQ.ALPHA[int(np.argmin(v))] for a, v in sc.items()}

    def predict(self, C, tests):
        out = []
        for d in tests:
            x = d[H.BE] - self.M.g[d["a"]](d[H.BE]); cal = [c for c in C if c["a"] == d["a"]]
            if cal:
                rs = [c[H.BE] - self.M.g[c["a"]](c[H.BE]) - c["Y"] for c in cal]; Fs = [self.Q.f(c) for c in cal]
                b = HQ.ridge(rs, Fs, self.alpha[d["a"]]); ic = np.mean([(r - f @ b).mean(0) for r, f in zip(rs, Fs)], 0)
                x = x - ic - self.Q.f(d) @ b
            out.append(x)
        return out


_DATA = {}


def _sub(job):
    """one held-out participant (subjects in parallel with env FA_WORKERS > 1; per-subject seeds, output unchanged)."""
    cfg, s0 = job
    name, loader, acts, _ = FA.CFG[cfg]; T = _DATA[cfg] if cfg in _DATA else _DATA.setdefault(cfg, loader()); rows, mets, info = [], [], []
    for s in [s0]:
        F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}")
        if V4:   # v4: F.Q is the frozen ridge design; EB variants become ablations
            V = {"Q": F.Q, "Q-eb": HQ.QuadG(F.M, F.tr, acts, mode="eb"), "Q-eb-nogate": HQ.QuadG(F.M, F.tr, acts, mode="eb", gate=False),
                 "Q-ols": HQ.QuadG(F.M, F.tr, acts, mode="ols"), "Q-sym": HQ.QuadG(F.M, F.tr, acts, mode="ridge", sym=True),
                 "Q-eb-sym": HQ.QuadG(F.M, F.tr, acts, mode="eb", sym=True)}
        else:
            V = {"Q": F.Q, "Q-nogate": HQ.QuadG(F.M, F.tr, acts, mode="eb", gate=False), "Q-ols": HQ.QuadG(F.M, F.tr, acts, mode="ols"),
                 "Q-ridge": HQ.QuadG(F.M, F.tr, acts, mode="ridge"), "Q-sym": HQ.QuadG(F.M, F.tr, acts, mode="eb", sym=True)}
        RQ = RidgeQuad(F.M, F.Q, F.tr, acts)
        info.append(dict(config=cfg, sub=s, **{f"gq_{k}_{a}": v.gq[a] for k, v in V.items() for a in acts},
                         **{f"alpha_{k}_{a}": v.alpha[a] for k, v in V.items() for a in acts}, **{f"alpha_ridge-quad_{a}": RQ.alpha[a] for a in acts}))
        for sc in ["walk x1", "walk+squat", "one-each"]:
            acc = defaultdict(list)
            for di, C in enumerate(S[sc]):
                tests = [d for d in F.own if all(d is not c for c in C)]; P, _, _, w = F.predict(C, tests)
                cen = {"hical-final": P["hical-final"], **{k: v.predict(C, tests) for k, v in V.items()}, "ridge-quad": RQ.predict(C, tests)}
                cen["Q@wL"] = cen["Q"]; wl = F.last_wl
                for k, xs in cen.items():
                    ww = wl if k in ("hical-final", "Q@wL") else w                      # hical-final stacked with its own weights = final-L
                    fx = [ww[d["a"]] * x + (1 - ww[d["a"]]) * c for d, x, c in zip(tests, xs, P["carstensen"])]
                    for d, x, f in zip(tests, xs, fx):
                        acc[(k, "centre", d["a"])].append(H.rmse(x, d["Y"])); acc[(k, "stacked", d["a"])].append(H.rmse(f, d["Y"]))
                        if sc == "one-each":
                            mets.append(dict(config=cfg, sub=s, draw=di, act=d["a"], t=d["t"], method=k, stage="stacked", **A17.metrics(f)))
                if sc == "one-each":
                    for d in tests:
                        mets.append(dict(config=cfg, sub=s, draw=di, act=d["a"], t=d["t"], method="mocap", stage="ref", **A17.metrics(d["Y"])))
            for (k, st, a), v in acc.items():
                rows.append(dict(config=cfg, sub=s, scheme=sc, method=k, stage=st, act=a, rmse=float(np.mean(v))))
        print(cfg, s, "done", info[-1], flush=True)
    return rows, mets, info


def run(cfg):
    import os
    from concurrent.futures import ProcessPoolExecutor
    name, loader, acts, _ = FA.CFG[cfg]; T = loader(); rows, mets, info = [], [], []
    jobs = [(cfg, s) for s in sorted({d["s"] for d in T})]; nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    rows, mets, info = ([r for x in res for r in (x if 3 == 1 else x[i])] for i in range(3))
    od = OUT / cfg; pd.DataFrame(rows).to_csv(od / f"quad_comparators{SUF}.csv", index=False)
    pd.DataFrame(mets).to_csv(od / f"quad_comparators{SUF}_metrics.csv", index=False); pd.DataFrame(info).to_csv(od / f"quad_comparators{SUF}_info.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
