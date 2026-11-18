# Part of the HiCal code release. Research-stage name: final_all_20261020.py (see docs/MODULE_MAP.md).
"""Unified final run (one method version, one set of draws) for all tables and figures.
v4 (FROZEN, decision B): as v3 but the quadratic block of HiCal-final-Q is a ridge regression (hical.core.quadratic.QuadG default
mode="ridge", alpha by inner LOSO; outer and inner Q models identical in design). Comparator 'ridge-quad' (plain personal quadratic ridge,
hical.core.quadratic.RidgeQuad) gets the SAME stacking opportunity: own weights by the same inner LOSO ('ridge-quad+stack'). v3 outputs: outputs/final_v3_eb.
v3: FINAL METHOD = HiCal-final-Q (hical.core.quadratic.QuadG: HiCal-final + sequential quadratic personal pose term with its own EB prior
and inner-LOSO gate) followed by stacking with the pooled-linear+unshrunk-offset branch, weights RE-ESTIMATED for the Q centre by inner
LOSO (inner Q models built on train - s2 only).  'final-L' = previous final (HiCal-final, its own weights); 'final-q-fixedw' = Q centre
with the linear weights (ablation separating the Q term from the weight re-estimation).  Previous outputs: outputs/final_v2_linear.
v2: FINAL METHOD = HiCal-final (population term + correlated personal offsets + gated personal pose slopes) followed by scheme-aware
stacking with the Carstensen conversion (weights per target activity, chosen by inner LOSO for the actual calibration composition).
Per outer LOSO fold: M = Final(train); M_ng = Final(train, gate=False) (ablation); 9 inner refits M2[s2] = Final(train - s2), shared by
  - stacking weights (per calibration composition, cached),
  - interval scale k_alpha around the final centre (per composition),
Outputs (outputs/final/<config>/): cells.csv (per subject x scheme x method x activity RMSE), metrics.csv (athlete metrics per test
trial), intervals.csv, unseen.csv, design.csv, weights.csv.  Usage: python -m hical.core.evaluation <config>
configs: opencap, sumedi, opencap_v01, sumedi_3cam."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import zlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.intervals_base as C3  # noqa: E402
import hical.core.derived_metrics as A17  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.core.quadratic as HQ  # noqa: E402

GRID = [0.0, 0.25, 0.5, 0.75, 1.0]; LEVELS = [0.8, 0.9, 0.95]; N0 = 2.0
OUT = Path(f"{_hp.OUT}/final" + ("_sumedi_full_20261104" if H.C5.FULL else ""))   # full SUMediPose set never overwrites the frozen results
CFG = {"opencap": ("OpenCap", lambda: H.load_opencap(), H.OC_ACTS, True), "sumedi": ("SUMediPose", lambda: H.load_sumedi(), H.SU_ACTS, True),
       "opencap_v01": ("OpenCap-v0.1", lambda: H.load_opencap(be="v0.1"), H.OC_ACTS, False), "sumedi_3cam": ("SUMediPose-3cam", lambda: H.load_sumedi(cs="3cam"), H.SU_ACTS, False)}
METRIC_METHODS = ["raw", "carstensen", "pooled-shared-ri", "static-offset", "hical", "hical-final", "final-L", "ridge-quad+stack", "final"]


def s2w(M, tr, acts):
    out = np.zeros((len(acts), H.ND)); n = np.zeros(len(acts))
    for d in tr:
        r = M.R[d["t"], d["s"]]; k = acts.index(d["a"]); out[k] += ((r - r.mean(0)) ** 2).sum(0); n[k] += len(r) - 1
    return out / np.maximum(n, 1)[:, None]


def variances(M, C, tests, acts, S2):
    H.C8.setup(acts); AI = H.C5.AI; ci = np.array([AI[d["a"]] for d in C], int)
    PV = np.stack([H.C5.blup(M.VC[j][0], M.VC[j][1], ci, np.zeros(len(ci)))[1] if len(ci) else np.diag(M.VC[j][0]) for j in range(H.ND)], 1)
    lam = np.ones(H.ND)
    if C:
        rat = np.stack([((r := d[H.BE] - M.g[d["a"]](d[H.BE]) - d["Y"]) - r.mean(0)).var(0) / S2[AI[d["a"]]] for d in C]); lam = (N0 + rat.sum(0)) / (N0 + len(C))
    sig2 = np.stack([M.VC[j][1] for j in range(H.ND)], 1)
    return [PV[AI[d["a"]]] + lam * (sig2[AI[d["a"]]] + S2[AI[d["a"]]]) for d in tests]


def pick(own, comp, rng):
    """one concrete calibration set for a composition (multiset of activities); None if infeasible."""
    C = []
    for a, k in Counter(comp).items():
        t = [d for d in own if d["a"] == a]
        if len(t) < k:
            return None
        C += [t[i] for i in rng.choice(len(t), k, replace=False)]
    return C


class Fold:
    def __init__(self, T, s, acts, statics, cfg=""):
        self.cfg, self.s = cfg, s; self.acts = acts; self.tr = [d for d in T if d["s"] != s]; self.own = [d for d in T if d["s"] == s]; self.st = statics.get(s)
        self.tsubs = sorted({d["s"] for d in self.tr}); self.M = H.Final(self.tr, acts); self.Mng = H.Final(self.tr, acts, gate=False)
        H.C8.setup(acts)
        self.VCd = [H.C5.reml([(np.array([H.C5.AI[d["a"]] for d in self.tr if d["s"] == s2]), np.array([self.M.R[d["t"], s2][:, j].mean() for d in self.tr if d["s"] == s2])) for s2 in self.tsubs], "diag") for j in range(H.ND)]
        self.S2 = s2w(self.M, self.tr, acts); self.M2 = {}; self.S2i = {}; self.Q = HQ.QuadG(self.M, self.tr, acts); self.Q2 = {}
        self.RQ = HQ.RidgeQuad(self.M, self.Q, self.tr, acts); self.RQ2 = {}
        for s2 in self.tsubs:
            rest = [d for d in self.tr if d["s"] != s2]
            try:
                self.M2[s2] = H.Final(rest, acts); self.S2i[s2] = s2w(self.M2[s2], rest, acts); self.Q2[s2] = HQ.QuadG(self.M2[s2], rest, acts)
                self.RQ2[s2] = HQ.RidgeQuad(self.M2[s2], self.Q2[s2], rest, acts)
            except Exception:
                pass
        self.cache = {}; self.rng = np.random.default_rng(zlib.crc32(s.encode()))

    def inner(self, comp):
        """stacking weights per target activity and interval k (per level) for this calibration composition."""
        key = tuple(sorted(comp))
        if key in self.cache:
            return self.cache[key]
        err = {a: np.zeros(len(GRID)) for a in self.acts}; errq = {a: np.zeros(len(GRID)) for a in self.acts}; errr = {a: np.zeros(len(GRID)) for a in self.acts}; preds = []
        for s2, M2 in self.M2.items():
            own2 = [d for d in self.tr if d["s"] == s2]
            C = pick(own2, key, np.random.default_rng(zlib.crc32(f"{self.cfg}|{self.s}|{key}|{s2}".encode()))) if key else []   # order-independent
            if C is None:
                continue
            tests = [d for d in own2 if all(d is not c for c in C)]
            if not tests:
                continue
            P = M2.predict(C, tests); V = variances(M2, C, tests, self.acts, self.S2i[s2]); PQ = self.Q2[s2].predict(C, tests); PR = self.RQ2[s2].predict(C, tests)
            for d, xl, xh, xr, xc, v in zip(tests, P["hical-final"], PQ, PR, P["carstensen"], V):
                for i, w in enumerate(GRID):
                    err[d["a"]][i] += H.rmse(w * xl + (1 - w) * xc, d["Y"]); errq[d["a"]][i] += H.rmse(w * xh + (1 - w) * xc, d["Y"])
                    errr[d["a"]][i] += H.rmse(w * xr + (1 - w) * xc, d["Y"])
                preds.append((s2, d, xh, xc, v))
        wl = {a: GRID[int(np.argmin(v))] if v.any() else 1.0 for a, v in err.items()}
        w = {a: GRID[int(np.argmin(v))] if v.any() else 1.0 for a, v in errq.items()}
        wr = {a: GRID[int(np.argmin(v))] if v.any() else 1.0 for a, v in errr.items()}
        zs = [(s2, d["a"], np.abs(w[d["a"]] * xh + (1 - w[d["a"]]) * xc - d["Y"]) / np.sqrt(v)) for s2, d, xh, xc, v in preds]
        es = [(s2, d["a"], np.abs(w[d["a"]] * xh + (1 - w[d["a"]]) * xc - d["Y"])) for s2, d, xh, xc, v in preds]
        k = {l: C3.wquant(zs, l) if zs else 1.645 for l in LEVELS}; k.update({("q", l): C3.wquant(es, l) if es else 10.0 for l in LEVELS})
        for l in LEVELS:                                  # stratified empirical quantile per activity x DOF (stronger comparator)
            k[("qs", l)] = np.array([[C3.wquant([(s2, a, e[:, j:j + 1]) for s2, a, e in es if a == act], l) if any(a == act for _, a, _ in es) else k[("q", l)]
                                      for j in range(H.ND)] for act in self.acts])
        self.cache[key] = (w, k, wl, wr); return w, k, wl, wr

    def predict(self, C, tests):
        comp = tuple(d["a"] for d in C); w, k, wl, wr = self.inner(comp); self.last_wl = wl; self.last_wr = wr
        P = self.M.predict(C, tests, self.st); Png = self.Mng.predict(C, tests)
        H.C8.setup(self.acts); AI = H.C5.AI; ci = np.array([AI[d["a"]] for d in C], int)
        if C:
            rC = np.stack([np.mean(d[H.BE] - self.M.g[d["a"]](d[H.BE]) - self.M.mu[AI[d["a"]]] - d["Y"], 0) for d in C])
            Bd = np.stack([H.C5.blup(self.VCd[j][0], self.VCd[j][1], ci, rC[:, j])[0] for j in range(H.ND)], 1)
        else:
            Bd = np.zeros((len(self.acts), H.ND))
        P["hical-diag"] = [a - Bd[AI[d["a"]]] for a, d in zip(P["A"], tests)]
        P["slope-nogate"] = Png["hical-final"]
        P["hical-final-q"] = self.Q.predict(C, tests)
        P["final-L"] = [wl[d["a"]] * xh + (1 - wl[d["a"]]) * xc for d, xh, xc in zip(tests, P["hical-final"], P["carstensen"])]
        P["final-q-fixedw"] = [wl[d["a"]] * xh + (1 - wl[d["a"]]) * xc for d, xh, xc in zip(tests, P["hical-final-q"], P["carstensen"])]
        P["ridge-quad"] = self.RQ.predict(C, tests)
        P["ridge-quad+stack"] = [wr[d["a"]] * xh + (1 - wr[d["a"]]) * xc for d, xh, xc in zip(tests, P["ridge-quad"], P["carstensen"])]
        P["final"] = [w[d["a"]] * xh + (1 - w[d["a"]]) * xc for d, xh, xc in zip(tests, P["hical-final-q"], P["carstensen"])]
        V = variances(self.M, C, tests, self.acts, self.S2)
        return P, V, k, w


def main_schemes(own, acts, rng=None, seed=None):
    by = {a: [d for d in own if d["a"] == a] for a in acts}
    S = {"none": [[]], "walk x1": [[x] for x in by["walk"]], "walk+squat": [[x, y] for x in by["walk"] for y in by["squat"]],
         "one-each": [list(c) for c in itertools.product(*[by[a] for a in acts if by[a]])]}
    out = {}
    for k, v in S.items():
        r = np.random.default_rng(zlib.crc32(f"{seed}|{k}".encode())) if seed is not None else rng
        out[k] = [v[i] for i in r.choice(len(v), 10, replace=False)] if len(v) > 10 else v
    return out


_DATA = {}


def _sub(job):
    """one held-out participant (all schemes); returns the six row lists.  Results do not depend on the worker: every draw is
    seeded by '<cfg>|<sub>' (subjects run in parallel with env FA_WORKERS > 1; serial order and output unchanged)."""
    cfg, s0 = job; name, loader, acts, full = CFG[cfg]
    if cfg not in _DATA:
        _DATA[cfg] = (loader(), H.statics("OpenCap" if name.startswith("OpenCap") else "SUMediPose") if cfg in ("opencap", "sumedi") else {})
    T, statics = _DATA[cfg]
    cells, mets, ints, unseen, design, wts = [], [], [], [], [], []
    for s in [s0]:
        F = Fold(T, s, acts, statics, cfg); rng = np.random.default_rng(zlib.crc32(f'{cfg}|{s}'.encode()))
        # ---- main schemes (+ metrics, intervals)
        for sc, Cs in main_schemes(F.own, acts, seed=f"{cfg}|{s}").items():
            acc = defaultdict(list); iacc = defaultdict(list)
            for di, C in enumerate(Cs):
                tests = [d for d in F.own if all(d is not c for c in C)]; P, V, k, w = F.predict(C, tests)
                wts.append(dict(config=cfg, sub=s, scheme=sc, draw=di, calib=";".join(d["t"] for d in C), **{f"w_{a}": w[a] for a in acts},
                                **{f"wL_{a}": F.last_wl[a] for a in acts}, **{f"alpha_{a}": F.Q.alpha[a] for a in acts}, **{f"wR_{a}": F.last_wr[a] for a in acts}, k90=k[0.9]))
                for m, xs in P.items():
                    for d, x in zip(tests, xs):
                        acc[(m, d["a"])].append(H.rmse(x, d["Y"]))
                        if full and m in METRIC_METHODS:
                            mets.append(dict(config=cfg, sub=s, scheme=sc, draw=di, act=d["a"], t=d["t"], method=m, **A17.metrics(x)))
                if full:
                    for d in tests:
                        mets.append(dict(config=cfg, sub=s, scheme=sc, draw=di, act=d["a"], t=d["t"], method="mocap", **A17.metrics(d["Y"])))
                for d, x, v in zip(tests, P["final"], V):
                    e = np.abs(x - d["Y"])
                    for l in LEVELS:
                        a = 1 - l
                        for im, h in (("hical-interval", k[l] * np.sqrt(v)), ("pooled-quantile", np.full_like(v, k[("q", l)])), ("stratified-quantile", k[("qs", l)][acts.index(d["a"])])):
                            h = np.broadcast_to(h, e.shape)
                            iacc[(im, l, d["a"])].append(np.r_[(e <= h).mean(), 2 * h.mean(), (2 * h + (2 / a) * np.maximum(e - h, 0)).mean(), (e <= h).mean(0)])
            for (m, a), v in acc.items():
                cells.append(dict(config=cfg, sub=s, scheme=sc, method=m, act=a, rmse=float(np.mean(v))))
            for (im, l, a), v in iacc.items():
                v = np.array(v); ints.append(dict(config=cfg, sub=s, scheme=sc, method=im, level=l, act=a, cov=v[:, 0].mean(), wid=v[:, 1].mean(), score=v[:, 2].mean(),
                                                  **{f"cov_{c}": x for c, x in zip(H.ROT, v[:, 3:].mean(0))}))
        if full:
            # ---- unseen activity: target never calibrated
            by = {a: [d for d in F.own if d["a"] == a] for a in acts}
            for at in acts:
                oth = [a for a in acts if a != at and by[a]]
                sch = {"none": [[]], "others": [list(c) for c in itertools.product(*[by[a] for a in oth])]}
                if at != "walk":
                    sch["walk"] = [[x] for x in by["walk"]]
                if len(by[at]) > 1:
                    sch["same"] = [[x] for x in by[at]]
                for sc, Cs in sch.items():
                    r2 = np.random.default_rng(zlib.crc32(f"{cfg}|{s}|unseen|{at}|{sc}".encode()))
                    Cs = [Cs[i] for i in r2.choice(len(Cs), min(10, len(Cs)), replace=False)]; acc = defaultdict(list)
                    for C in Cs:
                        tests = [d for d in by[at] if all(d is not c for c in C)]; P, _, _, _ = F.predict(C, tests)
                        for m in ["raw", "carstensen", "pooled-shared-ri", "A", "hical", "hical-final", "hical-final-q", "final-L", "ridge-quad+stack", "final"]:
                            acc[m].append(np.mean([H.rmse(x, d["Y"]) for x, d in zip(P[m], tests)]))
                    for m, v in acc.items():
                        unseen.append(dict(config=cfg, sub=s, target=at, scheme=sc, method=m, rmse=float(np.mean(v))))
            # ---- design / time budget on a FIXED held-out set (one trial per activity), A-optimal vs all feasible designs
            test = {a: by[a][0] for a in acts if len(by[a]) >= 2}; pool = {a: [d for d in by[a] if d is not test.get(a)] for a in acts}
            cost = {a: np.mean([d["dur"] for d in F.tr if d["a"] == a]) for a in acts}; H.C8.setup(acts)
            for kk in range(1, len(acts) + 1):
                for comp in itertools.combinations_with_replacement(acts, kk):
                    cnt = Counter(comp)
                    if any(cnt[a] > len(pool[a]) for a in cnt):
                        continue
                    ci = np.array([H.C5.AI[a] for a in comp], int)
                    score = sum(H.C5.blup(F.M.VC[j][0], F.M.VC[j][1], ci, np.zeros(len(ci)))[1][[H.C5.AI[a] for a in test]].sum() for j in range(H.ND))
                    C = pick([d for a in pool for d in pool[a]], comp, np.random.default_rng(zlib.crc32(f"{cfg}|{s}|design|{comp}".encode()))); tests = list(test.values())
                    P, _, _, _ = F.predict(C, tests)
                    design.append(dict(config=cfg, sub=s, k=kk, design="+".join(comp), cost=sum(cost[a] for a in comp), score=score,
                                       rmse_final=float(np.mean([H.rmse(x, d["Y"]) for x, d in zip(P["final"], tests)])),
                                       rmse_finalL=float(np.mean([H.rmse(x, d["Y"]) for x, d in zip(P["final-L"], tests)])),
                                       rmse_hf=float(np.mean([H.rmse(x, d["Y"]) for x, d in zip(P["hical-final"], tests)]))))
        print(cfg, s, "done", flush=True)
    return cells, mets, ints, unseen, design, wts


def run(cfg):
    import os
    from concurrent.futures import ProcessPoolExecutor
    name, loader, acts, full = CFG[cfg]; od = OUT / cfg; od.mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, s) for s in sorted({d["s"] for d in loader()})]; nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    cells, mets, ints, unseen, design, wts = ([r for x in res for r in x[i]] for i in range(6))
    for nm, rows in [("cells", cells), ("metrics", mets), ("intervals", ints), ("unseen", unseen), ("design", design), ("weights", wts)]:
        if rows:
            pd.DataFrame(rows).to_csv(od / f"{nm}.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
