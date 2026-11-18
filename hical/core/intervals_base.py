# Part of the HiCal code release. Research-stage name: cx3_uncertainty_20261018.py (see docs/MODULE_MAP.md).
"""Calibration-aware per-frame prediction intervals.
Center q' = x - g(x) - mu_a - b_hat_a (CX2 corr-shrink); V = Var(b_a|C) + sigma2_a + s2_a. Controls: no-personal variance,
fixed global RMSE interval, conditional Gaussian, conditional with inner-LOSO calibrated k_alpha. Coverage / width / interval score."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.shrinkage as C2  # noqa: E402

ACTS, ND, ROT, AI, BE = C2.ACTS, C2.ND, C2.ROT, C2.AI, C2.BE
OUT = Path(f"{_hp.OUT}/cx3"); LEVELS = [0.5, 0.8, 0.9, 0.95]
SCHEMES = [("none", 0), ("all-walking", 1), ("mixed", 3), ("same-activity", 4), ("xsess S0->walk", 3), ("xsess within-walk", 1)]
METHODS = ["no-personal-var", "global-RMSE", "cond-gauss", "cond-calibrated"]


def post_var(S, s2, ci):
    if len(ci) == 0:
        return np.diag(S).copy()
    Z = np.eye(4)[ci]; A = Z @ S @ Z.T + np.diag(s2[ci]); M = S @ Z.T
    return np.diag(S - M @ np.linalg.solve(A, M.T))


def components(train, R, tsubs):
    """REML (cs) per DOF + within-trial variance s2 per activity/DOF + global RMSE, from cross-fitted residual frames R."""
    VC = []
    for j in range(ND):
        data = [(np.array([AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs]
        VC.append(C2.reml(data, "cs"))
    s2w = np.zeros((4, ND)); n = np.zeros(4)
    for d in train:
        if d["s"] in tsubs:
            r = R[d["t"], d["s"]]; s2w[AI[d["a"]]] += ((r - r.mean(0)) ** 2).sum(0); n[AI[d["a"]]] += len(r) - 1
    s2w /= np.maximum(n, 1)[:, None]
    mu = np.stack([VC[j][2] for j in range(ND)], 1)
    g = np.sqrt(np.mean(np.concatenate([(R[d["t"], d["s"]] - mu[AI[d["a"]]]) ** 2 for d in train if d["s"] in tsubs]), 0))
    return VC, s2w, mu, g


def scheme_draws(own, rng):
    D = C2.draws(own, rng); out = {("none", 0): [[]]}
    for k in SCHEMES[1:]:
        out[k] = D[k][:25]
    return out


def evaluate(own, Gx, VC, s2w, mu, grms, D, kcal, sink, fam, s, collect_z=None):
    """sink: dict accumulating coverage/width/score; collect_z: list to append standardized errors (for k calibration)."""
    for key, Cs in D.items():
        for C in Cs:
            cal, te, _ = C2.split(C, own) if C else ([], own, False)
            ci = np.array([AI[d["a"]] for d in cal], int)
            rC = np.stack([np.mean(d[BE] - Gx[d["t"]] - d["Y"], 0) - mu[AI[d["a"]]] for d in cal]) if cal else np.zeros((0, ND))
            Bh = np.stack([C2.blup(VC[j][0], VC[j][1], ci, rC[:, j]) if len(ci) else np.zeros(4) for j in range(ND)], 1)
            PV = np.stack([post_var(VC[j][0], VC[j][1], ci) for j in range(ND)], 1)        # (4, ND)
            for d in te:
                a = AI[d["a"]]; e = d[BE] - Gx[d["t"]] - mu[a] - Bh[a] - d["Y"]          # corrected minus truth (frames x ND)
                sig2 = np.array([VC[j][1][a] for j in range(ND)])
                Vc = PV[a] + sig2 + s2w[a]; V0 = sig2 + s2w[a]
                if collect_z is not None:
                    collect_z.append((key, d["s"], d["a"], np.abs(e) / np.sqrt(Vc)))
                    continue
                w = 1.0 / len(Cs)
                for lev in LEVELS:
                    z = norm.ppf(0.5 + lev / 2); alpha = 1 - lev
                    hw = {"no-personal-var": z * np.sqrt(V0), "global-RMSE": z * grms, "cond-gauss": z * np.sqrt(Vc),
                          "cond-calibrated": kcal[key][lev] * np.sqrt(Vc)}
                    for m, h in hw.items():
                        h = np.broadcast_to(h, (ND,)); cov = (np.abs(e) <= h).mean(0)
                        over = np.maximum(np.abs(e) - h, 0); score = (2 * h + (2 / alpha) * over).mean(0)
                        kk = (fam, key[0], key[1], m, lev, s, d["a"])
                        sink["cov"][kk] += w * cov; sink["wid"][kk] += w * 2 * h; sink["score"][kk] += w * score; sink["w"][kk] += w


def wquant(zs, lev):
    """weighted quantile of |z| with equal weight per (person, activity), pooled over DOFs."""
    groups = defaultdict(list)
    for s, a, z in zs:
        groups[(s, a)].append(z.ravel())
    vals, wts = [], []
    for g, L in groups.items():
        v = np.concatenate(L); vals.append(v); wts.append(np.full(len(v), 1.0 / len(v)))
    v = np.concatenate(vals); w = np.concatenate(wts); o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(cw, lev)])


def run_outer(s):
    T = C2.T_(); rng = np.random.default_rng(int(s.replace("subject", "")) + 4242)
    train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; tsubs = sorted({d["s"] for d in train})
    sink = {k: defaultdict(lambda: np.zeros(ND)) for k in ("cov", "wid", "score")}; sink["w"] = defaultdict(float); kinfo = []
    D_own = scheme_draws(own, rng)
    for fam in ("AB", "B"):
        g = C2.fit_base(train, fam); R = {}
        for s2 in tsubs:
            gi = C2.fit_base([d for d in train if d["s"] != s2], fam)
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        VC, s2w, mu, grms = components(train, R, tsubs)
        # inner LOSO calibration of k_alpha (components re-estimated without the inner subject; residuals reused)
        zs = defaultdict(list); rin = np.random.default_rng(99)
        for s2 in tsubs:
            VCi, s2wi, mui, _ = components(train, R, [x for x in tsubs if x != s2])
            own2 = [d for d in train if d["s"] == s2]; Gx2 = {d["t"]: d[BE] - d["Y"] - R[d["t"], s2] for d in own2}   # = g_{-s2}(x)
            coll = []
            evaluate(own2, Gx2, VCi, s2wi, mui, None, scheme_draws(own2, rin), None, None, fam, s2, collect_z=coll)
            for key, ss, a, z in coll:
                zs[key].append((ss, a, z))
        kcal = {key: {lev: wquant(v, lev) for lev in LEVELS} for key, v in zs.items()}
        for key, kk in kcal.items():
            kinfo.append(dict(outer=s, fam=fam, scheme=key[0], k=key[1], **{f"k{int(l * 100)}": kk[l] for l in LEVELS}))
        Gx = {d["t"]: g[d["a"]](d[BE]) for d in own}
        evaluate(own, Gx, VC, s2w, mu, grms, D_own, kcal, sink, fam, s)
        print("outer", s, fam, "done", flush=True)
    rows = [dict(fam=k[0], scheme=k[1], k=k[2], method=k[3], level=k[4], sub=k[5], act=k[6], w=sink["w"][k],
                 **{f"cov_{c}": v for c, v in zip(ROT, sink["cov"][k] / sink["w"][k])}, **{f"wid_{c}": v for c, v in zip(ROT, sink["wid"][k] / sink["w"][k])},
                 **{f"sc_{c}": v for c, v in zip(ROT, sink["score"][k] / sink["w"][k])}) for k in sink["w"]]
    return rows, kinfo


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--summary" in sys.argv:
        R = pd.read_csv(OUT / "cx3_cells.csv"); K = pd.read_csv(OUT / "cx3_k.csv")
    else:
        subs = sorted({d["s"] for d in C2.T_()})
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(run_outer, subs))
        R = pd.DataFrame([r for rows, _ in res for r in rows]); K = pd.DataFrame([r for _, k in res for r in k])
        R.to_csv(OUT / "cx3_cells.csv", index=False); K.to_csv(OUT / "cx3_k.csv", index=False)
    for p in ("cov", "wid", "sc"):
        R[p] = R[[f"{p}_{c}" for c in ROT]].mean(1)
    # subject-level: activity-equal within subject, then mean over subjects
    S = R.groupby(["fam", "scheme", "k", "method", "level", "sub", "act"])[["cov", "wid", "sc"]].mean().groupby(["fam", "scheme", "k", "method", "level", "sub"]).mean()
    agg = S.groupby(["fam", "scheme", "k", "method", "level"]).agg(cov=("cov", "mean"), cov_worst=("cov", "min"), wid=("wid", "mean"), sc=("sc", "mean"))
    for fam in ("AB", "B"):
        print(f"\n=== family {fam}, nominal 90%: coverage (subject mean) / worst subject / mean width deg / interval score")
        a = agg.loc[fam].xs(0.9, level="level").round(3)
        print(a.unstack("method").reorder_levels([1, 0], axis=1).sort_index(axis=1).to_string())
        print(f"\n--- family {fam}, coverage at all levels (cond-calibrated / cond-gauss / no-personal-var / global-RMSE)")
        print(agg.loc[fam]["cov"].unstack("level").round(3).to_string())
    # per-DOF dispersion of coverage at 90% (AB, cond-calibrated)
    g = R[(R.fam == "AB") & (R.level == 0.9)]
    dof = g.groupby(["scheme", "k", "method", "sub", "act"])[[f"cov_{c}" for c in ROT]].mean().groupby(["scheme", "k", "method", "sub"]).mean().groupby(["scheme", "k", "method"]).mean()
    print("\nAB 90%: per-DOF coverage min / max across DOFs:\n", pd.DataFrame({"min": dof.min(1), "max": dof.max(1)}).round(3).to_string())
    g2 = R[(R.fam == "AB") & (R.level == 0.9)].copy(); g2["cov"] = g2[[f"cov_{c}" for c in ROT]].mean(1)
    print("\nAB 90% coverage by activity (cond-calibrated, cond-gauss):\n", g2[g2.method.isin(["cond-calibrated", "cond-gauss"])].groupby(["scheme", "k", "method", "act"])["cov"].mean().unstack().round(3).to_string())
    # bootstrap CI for cond-calibrated coverage and width difference vs global
    print("\nAB 90%: subject bootstrap 95% CI of coverage (cond-calibrated) and width ratio vs global-RMSE:")
    for (sch, k), gg in S.loc["AB"].xs(0.9, level="level").groupby(["scheme", "k"]):
        c = gg.xs("cond-calibrated", level="method")["cov"].values[:, None]; lo, hi = C1.boot(c)
        wr = (gg.xs("cond-calibrated", level="method")["wid"] / gg.xs("global-RMSE", level="method")["wid"]).values[:, None]; l2, h2 = C1.boot(wr)
        print(f"  {sch:18s} k={k}: coverage {c.mean():.3f} [{lo[0]:.3f}, {hi[0]:.3f}]  width ratio {wr.mean():.2f} [{l2[0]:.2f}, {h2[0]:.2f}]")
    print("\nk_alpha (calibrated) median over folds:\n", K.groupby(["fam", "scheme", "k"])[[f"k{int(l * 100)}" for l in LEVELS]].median().round(2).to_string(),
          "\n(Gaussian:", [round(norm.ppf(0.5 + l / 2), 2) for l in LEVELS], ")")


if __name__ == "__main__":
    main()
