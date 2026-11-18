# Part of the HiCal code release. Research-stage name: cx8b_activity_cov_20261019.py (see docs/MODULE_MAP.md).
"""Replace compound-symmetry activity covariance by an activity-similarity (unstructured) correlation R shared across DOFs.
Diagnostic motivating it (cx8 diag): empirical between-activity corr of subject offsets is not exchangeable
(OpenCap walk-squat/sts 0.39 vs squat-sts-dj 0.63-0.67; SUMediPose walk-squat/sqj 0.29-0.33 vs squat-sqj 0.75), while cs forces ~0.6.
Trial noise sigma_a is already activity-specific in cx5.reml (walk 3.3 vs squat 0.7 deg on SUMediPose).
Estimation (training fold only): (1) per-DOF cs REML -> tau_j, s2_j; (2) shared R by REML summed over DOFs with tau, s2 fixed;
(3) per-DOF tau_j, s2_j refit with R fixed. Everything else identical to cx8 (same test trials, designs, draws, analysis)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.offsets as C5  # noqa: E402
import hical.core.design as C8  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx8b"); BE = "v0.3"


def nll_fix(S, s2, data):
    NA = C5.NA; A = np.zeros((NA, NA)); b = np.zeros(NA); ld = 0.0; Vi = []
    for i, r in data:
        Z = np.eye(NA)[i]; V = Z @ S @ Z.T + np.diag(s2[i]); c, l = np.linalg.slogdet(V)
        if c <= 0:
            return 1e10, None
        Vinv = np.linalg.inv(V); Vi.append(Vinv); ld += l; A += Z.T @ Vinv @ Z; b += Z.T @ Vinv @ r
    A += 1e-9 * np.eye(NA); _, la = np.linalg.slogdet(A); mu = np.linalg.solve(A, b)
    return 0.5 * (ld + la + sum((r - mu[i]) @ Vv @ (r - mu[i]) for (i, r), Vv in zip(data, Vi))), mu


def corr_from(th):
    NA = C5.NA; W = np.eye(NA); W[np.tril_indices(NA, -1)] = th; L = W / np.linalg.norm(W, axis=1, keepdims=True); return L @ L.T


def reml_un(datas):
    """datas: list over DOF of [(activity idx, trial-mean residuals) per subject]. Returns per-DOF (S, s2, mu) with shared R."""
    NA = C5.NA; cs = [C5.reml(d, "cs") for d in datas]
    tau = [np.sqrt(np.diag(v[0])) for v in cs]; s2 = [v[1] for v in cs]
    f = lambda th: sum(nll_fix(np.outer(t, t) * corr_from(th), s, d)[0] for t, s, d in zip(tau, s2, datas))
    R = corr_from(minimize(f, np.full(NA * (NA - 1) // 2, 0.8), method="L-BFGS-B", options=dict(maxiter=200)).x)
    out = []
    for t, s, d in zip(tau, s2, datas):
        g = lambda th: nll_fix(np.outer(np.exp(th[:NA]), np.exp(th[:NA])) * R, np.exp(2 * th[NA:]), d)[0]
        th = minimize(g, np.r_[np.log(t), 0.5 * np.log(s)], method="L-BFGS-B", options=dict(maxiter=200)).x
        S = np.outer(np.exp(th[:NA]), np.exp(th[:NA])) * R; s2n = np.exp(2 * th[NA:]); out.append((S, s2n, nll_fix(S, s2n, d)[1]))
    return out, R


def subject_designs(name, T, acts, K, reps, kind):
    C8.setup(acts); ND = C1.ND; subs = sorted({d["s"] for d in T}); rows = []; Rs = []
    rng = np.random.default_rng(20261019)
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = sorted([d for d in T if d["s"] == s], key=lambda d: d["t"]); tsubs = sorted({d["s"] for d in train})
        g = C5.fit_A(train); R = {}
        for s2 in tsubs:
            gi = C5.fit_A([d for d in train if d["s"] != s2])
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        datas = [[(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs] for j in range(ND)]
        if kind == "cs":
            VC = [C5.reml(d, "cs") for d in datas]
        else:
            VC, Rm = reml_un(datas)
            Rs.append(dict(dataset=name, sub=s, **{f"{acts[p]}-{acts[q]}": Rm[p, q] for p, q in itertools.combinations(range(len(acts)), 2)}))
        mu = np.stack([VC[j][2] for j in range(ND)], 1)
        cost = {a: np.mean([d["dur"] for d in train if d["a"] == a]) for a in acts}
        Gx = {d["t"]: g[d["a"]](d[BE]) for d in own}
        rC_all = {d["t"]: np.mean(d[BE] - Gx[d["t"]] - d["Y"], 0) - mu[C5.AI[d["a"]]] for d in own}
        srng = np.random.default_rng(abs(hash((name, s))) % 2 ** 31)
        for rep in range(reps):
            by = {a: [d for d in own if d["a"] == a] for a in acts}
            test = {a: (by[a][rep % len(by[a])] if reps <= len(by[a]) else by[a][srng.integers(len(by[a]))]) for a in acts if by[a]}
            pool = {a: [d for d in own if d["a"] == a and d is not test.get(a)] for a in acts}
            for k in range(0, K + 1):
                for comp in itertools.combinations_with_replacement(acts, k):
                    cnt = Counter(comp)
                    if any(cnt[a] > len(pool[a]) for a in cnt):
                        continue
                    ci = np.array([C5.AI[a] for a in comp], int)
                    score = sum(C5.blup(VC[j][0], VC[j][1], ci, np.zeros(len(ci)))[1][[C5.AI[a] for a in test]].sum() for j in range(ND))
                    choices = list(itertools.product(*[list(itertools.combinations(pool[a], cnt[a])) for a in cnt])) if cnt else [()]
                    if len(choices) > 10:
                        choices = [choices[i] for i in rng.choice(len(choices), 10, replace=False)]
                    errs, wid = [], []
                    for ch in choices:
                        C = [d for grp in ch for d in grp]
                        rC = np.stack([rC_all[d["t"]] for d in C]) if C else np.zeros((0, ND))
                        out = [C5.blup(VC[j][0], VC[j][1], ci, rC[:, j]) for j in range(ND)]
                        Bh = np.stack([o[0] for o in out], 1); PV = np.stack([o[1] for o in out], 1)
                        e = [C1.rmse(d[BE] - Gx[d["t"]] - mu[C5.AI[d["a"]]] - Bh[C5.AI[d["a"]]], d["Y"]).mean() for d in test.values()]
                        errs.append(np.mean(e)); wid.append(np.mean(np.sqrt(PV[[C5.AI[a] for a in test]])))
                    rows.append(dict(dataset=name, cov=kind, sub=s, rep=rep, k=k, design="+".join(comp) if comp else "none", cost_s=sum(cost[a] for a in comp),
                                     score=score, rmse=float(np.mean(errs)), mse=float(np.mean(np.square(errs))), post_sd=float(np.mean(wid))))
        print(name, kind, s, "done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(Rs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TO = C1.load(); To = [dict(d, a={"walking": "walk", "squat": "squat", "STS": "sts", "DJ": "dj"}[d["a"]]) for d in TO]; TS = C5.load("2cam")
    Ds, Rs = [], []
    for kind in ["cs", "un"]:
        for name, T, acts, K in [("OpenCap", To, ["walk", "squat", "sts", "dj"], 4), ("SUMediPose", TS, ["walk", "squat", "sqj"], 3)]:
            D, R = subject_designs(name, T, acts, K, 2, kind); Ds.append(D); Rs.append(R)
    D = pd.concat(Ds); D.to_csv(OUT / "cx8b_designs.csv", index=False); pd.concat(Rs).to_csv(OUT / "cx8b_R.csv", index=False)
    print("\nshared R (mean over folds):\n", pd.concat(Rs).groupby("dataset").mean(numeric_only=True).round(2).to_string())
    heur = {1: {"walk": "walk"}, 2: {"walk+squat": "walk+squat", "walk x2": "walk+walk"},
            3: {"walk+squat+sts": "walk+squat+sts", "walk+squat+sqj": "walk+squat+sqj"}, 4: {"one each": "walk+squat+sts+dj"}}
    budgets = {"OpenCap": [3, 15, 30], "SUMediPose": [15, 30, 60]}
    A = pd.concat([C8.analyse(D[D["cov"] == k].drop(columns="cov"), heur, budgets).assign(cov=k) for k in ["cs", "un"]]); A.to_csv(OUT / "cx8b_summary.csv", index=False)
    print("\n=== mean RMSE: optimal design / random / post-hoc best, cs vs un\n",
          A.pivot_table(index=["dataset", "budget"], columns="cov", values=["opt_rmse", "random_rmse", "oracle_rmse", "spearman"]).round(3).to_string())
    print("\nchosen (un):\n", A[A["cov"] == "un"].groupby(["dataset", "budget"]).opt_design.agg(lambda x: x.value_counts().to_dict()).to_string())
    print("\nPaired, positive = un better (same subjects):")
    for (ds, b), g in A.groupby(["dataset", "budget"]):
        c = g[g["cov"] == "cs"].set_index("sub"); u = g[g["cov"] == "un"].set_index("sub")
        for col, lab in [("opt_rmse", "opt design un vs cs"), ("random_rmse", "random-design mean (model effect)")]:
            d = (c[col] - u[col]).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {ds:10s} {b:8s} {lab:34s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")
        d = (u.random_rmse - u.opt_rmse).values[:, None]; lo, hi = C1.boot(d)
        print(f"  {ds:10s} {b:8s} {'un: optimal vs random':34s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")


if __name__ == "__main__":
    main()
