# Part of the HiCal code release. Research-stage name: cx18c_carstensen_faithful_20261021.py (see docs/MODULE_MAP.md).
"""Faithful Carstensen (MethComp BA.est / DA.reg) comparators on the joint-angle data, same Fold / draws as the main tables.
Mapping to the method-comparison design: method 1 = video pipeline, method 2 = mocap; item = subject x activity; replicate = trial
(the trial-mean difference is one replicate measurement of the item's bias); per DOF.
  carst-BA : BA.est constant-bias model on differences d_ir = delta + gamma_i + eps_ir (gamma = method-by-item interaction,
             REML; one delta per DOF as MethComp has one alpha per method). Personalised: gamma_i BLUP from the subject's calibration
             trials of that activity (no cross-activity transfer, as in the model); uncalibrated activity -> population conversion.
  carst-DA : DA.reg proportional-bias conversion (OLS of D on A over training frames, MethComp formula y2 = (y1 - a')/b'),
             then the same gamma BLUP on the residual trial means.
90% prediction intervals per MethComp sd.pred logic: sqrt(Var(gamma | C) + sigma_trial^2 + sigma_frame^2), z = 1.645.
Compared with Final on RMSE and on interval coverage/width. Usage: python -m hical.comparators.carstensen_methcomp <opencap|sumedi>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = FA.OUT; ND = H.ND; Z90 = 1.6448536


def oneway_reml(groups):
    """groups: list of arrays (replicate values per item). Model v_ir = delta + gamma_i + e_ir. Returns delta, tau2, sig2."""
    def nll(th):
        t2, s2 = np.exp(2 * th); A = B = ld = q = 0.0
        for v in groups:
            n = len(v); w = 1.0 / (s2 + n * t2) * n                              # GLS weight of the item mean
            ld += (n - 1) * np.log(s2) + np.log(s2 + n * t2); A += w; B += w * v.mean()
        d = B / A
        for v in groups:
            n = len(v); q += ((v - v.mean()) ** 2).sum() / s2 + n * (v.mean() - d) ** 2 / (s2 + n * t2)
        return 0.5 * (ld + np.log(A) + q)
    allv = np.concatenate(groups); th0 = np.log([allv.std() / 2 + 1e-6, allv.std() / 2 + 1e-6])
    r = minimize(nll, th0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=5000)); t2, s2 = np.exp(2 * r.x)
    A = B = 0.0
    for v in groups:
        n = len(v); w = n / (s2 + n * t2); A += w; B += w * v.mean()
    return B / A, t2, s2


class Carst:
    def __init__(self, tr, kind):
        self.kind = kind
        if kind == "DA":                                                         # MethComp DA.reg on training frames, per DOF
            X = np.concatenate([d[H.BE][::5] for d in tr]); Y = np.concatenate([d["Y"][::5] for d in tr]); self.ab = []
            for j in range(ND):
                b, a = np.polyfit((X[:, j] + Y[:, j]) / 2, X[:, j] - Y[:, j], 1)
                self.ab.append((a / (1 - b / 2), (1 + b / 2) / (1 - b / 2)))       # video = alpha + beta * mocap
        self.par = []; self.sfr = np.zeros(ND)
        res = {d["t"] + d["s"]: self.resid(d) for d in tr}
        for j in range(ND):
            groups = []
            for key in sorted({(d["s"], d["a"]) for d in tr}):
                v = np.array([res[d["t"] + d["s"]][:, j].mean() for d in tr if (d["s"], d["a"]) == key])
                groups.append(v)
            self.par.append(oneway_reml(groups))
            self.sfr[j] = np.mean([res[d["t"] + d["s"]][:, j].var() for d in tr])

    def convert(self, x):
        if self.kind == "BA":
            return x.copy()
        return np.stack([(x[:, j] - self.ab[j][0]) / self.ab[j][1] for j in range(ND)], 1)

    def resid(self, d):
        return self.convert(d[H.BE]) - d["Y"]                                      # converted video minus mocap

    def predict(self, C, tests):
        out, var = [], []
        for d in tests:
            cal = [c for c in C if c["a"] == d["a"]]; x = self.convert(d[H.BE]); pr = np.zeros(ND); v = np.zeros(ND)
            for j in range(ND):
                delta, t2, s2 = self.par[j]
                if cal:
                    vv = np.array([self.resid(c)[:, j].mean() for c in cal]); n = len(vv); k = n * t2 / (s2 + n * t2)
                    g = k * (vv.mean() - delta); pv = t2 * (1 - k)
                else:
                    g, pv = 0.0, t2
                pr[j] = delta + g; v[j] = pv + s2 + self.sfr[j]
            out.append(x - pr); var.append(v)
        return out, var


_DATA = {}


def _sub(job):
    """one held-out participant (subjects in parallel with env FA_WORKERS > 1; per-subject seeds, output unchanged)."""
    cfg, s0 = job
    name, loader, acts, _ = FA.CFG[cfg]; T = _DATA[cfg] if cfg in _DATA else _DATA.setdefault(cfg, loader()); rows, irows = [], []
    for s in [s0]:
        F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}")
        models = {k: Carst(F.tr, k) for k in ("BA", "DA")}
        for sc, Cs in S.items():
            acc = defaultdict(list); iacc = defaultdict(list)
            for C in Cs:
                tests = [d for d in F.own if all(d is not c for c in C)]; P, V, k, w = F.predict(C, tests)
                for d, x in zip(tests, P["final"]):
                    acc[("final", d["a"])].append(H.rmse(x, d["Y"]))
                for d, x, v in zip(tests, P["final"], V):
                    e = np.abs(x - d["Y"]); h = k[0.9] * np.sqrt(v); iacc[("final-interval", d["a"])].append(((e <= h).mean(), 2 * h.mean()))
                for kk, M in models.items():
                    xs, vs = M.predict(C, tests)
                    for d, x, v in zip(tests, xs, vs):
                        acc[(f"carst-{kk}", d["a"])].append(H.rmse(x, d["Y"]))
                        e = np.abs(x - d["Y"]); h = Z90 * np.sqrt(v); iacc[(f"carst-{kk}-PI", d["a"])].append(((e <= h).mean(), 2 * h.mean()))
            for (m, a), v in acc.items():
                rows.append(dict(config=cfg, sub=s, scheme=sc, method=m, act=a, rmse=float(np.mean(v))))
            for (m, a), v in iacc.items():
                v = np.array(v); irows.append(dict(config=cfg, sub=s, scheme=sc, method=m, act=a, cov=v[:, 0].mean(), wid=v[:, 1].mean()))
        print(cfg, s, "done", flush=True)
    return rows, irows


def run(cfg):
    import os
    from concurrent.futures import ProcessPoolExecutor
    name, loader, acts, _ = FA.CFG[cfg]; T = loader(); rows, irows = [], []
    jobs = [(cfg, s) for s in sorted({d["s"] for d in T})]; nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    rows, irows = ([r for x in res for r in (x if 2 == 1 else x[i])] for i in range(2))
    pd.DataFrame(rows).to_csv(OUT / cfg / "carstensen_faithful.csv", index=False); pd.DataFrame(irows).to_csv(OUT / cfg / "carstensen_faithful_intervals.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
