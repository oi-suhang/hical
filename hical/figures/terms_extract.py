# Part of the HiCal code release. Research-stage name: fig_terms_extract_20261023.py (see docs/MODULE_MAP.md).
"""Data for the per-term explanatory figures. Rebuilds ONE outer fold of the frozen v4 model (H.Final + HQ.QuadG, same
code and defaults as hical.core.evaluation) for one illustrative test subject per dataset and stores the intermediate quantities
(population fit, cross-fitted training trial means, variance components, personal slope/quadratic coefficients, BLUP offsets under
several calibration sets, per-frame components, final centre and interval variance). No new method, no tuning.
Calibration set = the first trial (sorted by name) of each activity; stacking weight and k90 are read from outputs/final/<cfg>/weights.csv.
Output: outputs/final/fig_terms/<cfg>.pkl.  Usage: python -m hical.figures.terms_extract <opencap|sumedi> <subject>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as F  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.core.quadratic as HQ  # noqa: E402

OUT = Path(f"{_hp.OUT}/final/fig_terms")


def main(cfg, sub):
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    _, load, acts, _ = F.CFG[cfg]; T = load(); tr = [d for d in T if d["s"] != sub]; own = [d for d in T if d["s"] == sub]
    M = H.Final(tr, acts); Q = HQ.QuadG(M, tr, acts); S2 = F.s2w(M, tr, acts); print("models", round(time.time() - t0), flush=True)
    H.C8.setup(acts); AI = H.C5.AI
    out = dict(cfg=cfg, sub=sub, acts=acts, rot=H.ROT, gate=M.gate, alpha=Q.alpha, S2=S2,
               VC=[(M.VC[j][0], M.VC[j][1], M.VC[j][2]) for j in range(H.ND)], mu=M.mu)
    # cross-fitted training trial means of the population residual
    out["train_means"] = [dict(s=d["s"], a=d["a"], t=d["t"], m=M.R[d["t"], d["s"]].mean(0)) for d in tr]
    # population term: pooled training frames per activity (every 5th frame)
    pop = {}
    for a in acts:
        rows = [d for d in tr if d["a"] == a]
        X = np.concatenate([d[H.BE][::5] for d in rows]); E = np.concatenate([(d[H.BE] - d["Y"])[::5] for d in rows])
        G = np.concatenate([M.g[a](d[H.BE])[::5] for d in rows]); S = np.concatenate([[d["s"]] * len(d[H.BE][::5]) for d in rows])
        pop[a] = dict(X=X, E=E, G=G, S=S)
    out["pop"] = pop
    # calibration sets
    by = {a: sorted([d for d in own if d["a"] == a], key=lambda d: d["t"]) for a in acts}
    C = [by[a][0] for a in acts if by[a]]; tests = [d for d in own if all(d is not c for c in C)]
    A = {id(d): d[H.BE] - M.g[d["a"]](d[H.BE]) - M.mu[AI[d["a"]]] for d in own}
    res = {id(d): A[id(d)] - d["Y"] for d in C}
    bl, bq = {}, {}
    for a in acts:
        cal = [d for d in C if d["a"] == a]
        if cal:
            bl[a] = M.gate[a] * H.R13.post_slope(*M.pa[a], [H.R13.slope(res[id(d)], M.z(d)) for d in cal])
            bl_raw = np.mean([H.R13.slope(res[id(d)], M.z(d)) for d in cal], 0)
            out.setdefault("bl_raw", {})[a] = bl_raw
            bq[a] = Q.gq[a] * Q._bq(a, Q.pa, [res[id(d)] - M.z(d) @ bl[a] for d in cal], [Q.ph(d) for d in cal])
    out["bl"], out["bq"] = bl, bq
    sl = lambda d: (Q.f(d) @ np.r_[bl[d["a"]], bq[d["a"]]]) if d["a"] in bl else 0.0

    def blup(Cs, pose=True):
        ci = np.array([AI[d["a"]] for d in Cs], int)
        if not len(ci):
            return np.zeros((len(acts), H.ND)), np.stack([np.diag(M.VC[j][0]) for j in range(H.ND)], 1)
        rC = np.stack([np.mean(res[id(d)] - (sl(d) if pose else 0.0), 0) for d in Cs])
        r = [H.C5.blup(M.VC[j][0], M.VC[j][1], ci, rC[:, j]) for j in range(H.ND)]
        return np.stack([x[0] for x in r], 1), np.stack([x[1] for x in r], 1)

    out["B"] = {"one-each": blup(C), "walk x1": blup([d for d in C if d["a"] == "walk"], pose=False), "none": blup([])}
    out["calib_means"] = {d["a"]: res[id(d)].mean(0) for d in C}
    # truth: subject's own mean residual per activity over ALL its trials (descriptive reference for the figure only)
    out["own_means"] = {a: np.mean([(A[id(d)] - d["Y"]).mean(0) for d in by[a]], 0) for a in acts if by[a]}
    # per-frame components for every own trial
    P = M.predict(C, tests); V = F.variances(M, C, tests, acts, S2); Bh = out["B"]["one-each"][0]
    W = pd.read_csv(f"{_hp.OUT}/final/{cfg}/weights.csv"); W = W[(W["sub"] == sub) & (W.scheme == "one-each")]
    calib = "+".join(d["t"] for d in C); Wr = W[W.calib == calib] if (W.calib == calib).any() else W
    w = {a: float(Wr[f"w_{a}"].iloc[0]) for a in acts}; k90 = float(Wr["k90"].iloc[0])
    out["w"], out["k90"], out["calib"] = w, k90, [d["t"] for d in C]
    fr = []
    for d, xc, v in zip(tests, P["carstensen"], V):
        a = d["a"]; z = M.z(d); f = Q.f(d)
        lin = z @ bl[a] if a in bl else np.zeros_like(d["Y"]); quad = f[:, 2:] @ bq[a] if a in bq else np.zeros_like(d["Y"])
        xh = A[id(d)] - Bh[AI[a]] - lin - quad; fin = w[a] * xh + (1 - w[a]) * xc
        fr.append(dict(t=d["t"], a=a, raw=d[H.BE], Y=d["Y"], A=A[id(d)], z=z, phi=f[:, 2:], lin=lin, quad=quad, b=Bh[AI[a]],
                       hical=xh, P=xc, final=fin, V=v, fps=d.get("fps", 100.0)))
    out["tests"] = fr
    out["calib_frames"] = [dict(t=d["t"], a=d["a"], z=M.z(d), phi=Q.ph(d), r=res[id(d)]) for d in C]
    pickle.dump(out, open(OUT / f"{cfg}.pkl", "wb")); print("done", cfg, sub, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
