# Part of the HiCal code release. Research-stage name: cx13_random_slope_20261020.py (see docs/MODULE_MAP.md).
"""HiCal with personal pose-dependent slopes (HiCal-RS).
Motivation (cx12): personal constant offsets are at their ceiling (HiCal ~3.03 vs oracle 2.97), but an oracle personal ridge on all
18 video angles reaches 2.60 -> the remaining personal error depends on posture. With one calibration trial a free 18-dim slope
overfits, so: low-rank pose features + empirical-Bayes shrinkage of the personal slope toward 0 (population slope is already in A).
Per activity a: z = first K principal components of the standardized 18 video angles (PCA on training subjects, centred at the
training mean of that activity). Per DOF j, residual after A: r = x - g_a(x) - y.
 - per trial OLS slope  beta_t = argmin || r_t - c - z_t beta ||  (K-vector)
 - training subjects: within-subject trial covariance W (subjects with >= 2 trials), between-subject covariance
   Omega = cov(subject-mean beta) - mean(W / n_s), eigen-clipped >= 0
 - test subject with n calibration trials of activity a: beta_post = Omega (Omega + W/n)^-1 mean(beta_t); no same-activity trial -> 0
 - intercept: HiCal cs BLUP on the trial means of (r - z beta_post) (same as cx5/cx8)
Prediction: x - g_a(x) - mu_a - b_a - z beta_post.  K in {1, 2, 3, 5}; K=2 primary. Schemes: one trial per activity
(up to 10 draws; tests on the remaining trials), walk x1. Datasets: OpenCap (v0.3), SUMediPose (2cam)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.offsets as C5  # noqa: E402
import hical.core.design as C8  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx13"); BE = "v0.3"; KS = [1, 2, 3, 5]


def pca(train_rows):
    X = np.concatenate([d[BE][::5] for d in train_rows]); m, s = X.mean(0), X.std(0) + 1e-6
    _, _, Vt = np.linalg.svd((X - m) / s, full_matrices=False); Z = ((X - m) / s) @ Vt.T
    return m, s, Vt, Z.mean(0)


def feats(x, P, K):
    m, s, Vt, zc = P
    return ((x - m) / s) @ Vt[:K].T - zc[:K]


def slope(r, z):
    A = np.c_[np.ones(len(z)), z]; return np.linalg.lstsq(A, r, rcond=None)[0][1:]          # (K, ND)


def slope_prior(by_sub, K):
    """by_sub: {s: [beta_t (K, ND)]}. Returns Omega, W: (ND, K, K)."""
    ND = C1.ND; Ws, ns, means = [], [], []
    for s, L in by_sub.items():
        B = np.stack(L); means.append(B.mean(0)); ns.append(len(L))
        if len(L) >= 2:
            Ws.append(np.stack([np.cov(B[:, :, j].T, ddof=1).reshape(K, K) for j in range(ND)]))
    W = np.mean(Ws, 0) if Ws else np.zeros((ND, K, K)); M = np.stack(means); Om = np.zeros((ND, K, K))
    for j in range(ND):
        C = np.cov(M[:, :, j].T, ddof=1).reshape(K, K) - np.mean([W[j] / n for n in ns], 0)
        w, V = np.linalg.eigh((C + C.T) / 2); Om[j] = V @ np.diag(np.clip(w, 0, None)) @ V.T
    return Om, W


def post_slope(Om, W, betas):
    if not betas:
        return None
    n = len(betas); bm = np.mean(betas, 0); K = bm.shape[0]
    return np.stack([Om[j] @ np.linalg.solve(Om[j] + W[j] / n + 1e-9 * np.eye(K), bm[:, j]) for j in range(C1.ND)], 1)


def run(name, T, acts):
    C8.setup(acts); ND = C1.ND; subs = sorted({d["s"] for d in T}); rows = []; rng = np.random.default_rng(20261020); diag = []
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; tsubs = sorted({d["s"] for d in train})
        g = C5.fit_A(train); R = {}
        for s2 in tsubs:
            gi = C5.fit_A([d for d in train if d["s"] != s2])
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        P = {a: pca([d for d in train if d["a"] == a]) for a in acts}
        prior = {}
        for K in KS:
            for a in acts:
                bs = {}
                for d in train:
                    if d["a"] == a:
                        bs.setdefault(d["s"], []).append(slope(R[d["t"], d["s"]], feats(d[BE], P[a], K)))
                prior[K, a] = slope_prior(bs, K)
                if K == 2:
                    diag.append(dict(dataset=name, sub=s, act=a, om_tr=float(np.mean([np.trace(o) for o in prior[K, a][0]])),
                                     w_tr=float(np.mean([np.trace(w) for w in prior[K, a][1]]))))
        Gx = {d["t"]: g[d["a"]](d[BE]) for d in own}; Rt = {d["t"]: d[BE] - Gx[d["t"]] - d["Y"] for d in own}
        Z = {(K, d["t"]): feats(d[BE], P[d["a"]], K) for K in KS for d in own}
        # intercept model (cs REML on training trial means) -- fit once per variant on slope-corrected training means
        by = {a: [d for d in own if d["a"] == a] for a in acts}
        sch = {"one-each": [list(c) for c in itertools.product(*[by[a] for a in acts if len(by[a]) >= 2])],
               "walk x1": [[w] for w in by["walk"]]}
        VC = [C5.reml([(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs], "cs") for j in range(ND)]
        mu = np.stack([VC[j][2] for j in range(ND)], 1)
        for sname, Cs in sch.items():
            if len(Cs) > 10:
                Cs = [Cs[i] for i in rng.choice(len(Cs), 10, replace=False)]
            for variant in ["hical"] + [f"rs{K}" for K in KS] + [f"rs{K}-noshrink" for K in (2,)]:
                errs = {a: [] for a in acts}
                for C in Cs:
                    K = int(variant[2]) if variant.startswith("rs") else 0
                    bet = {}
                    for a in acts:
                        cal = [d for d in C if d["a"] == a]
                        if K and cal:
                            bt = [slope(Rt[d["t"]], Z[K, d["t"]]) for d in cal]
                            bet[a] = np.mean(bt, 0) if variant.endswith("noshrink") else post_slope(*prior[K, a], bt)
                    sl = lambda d: Z[K, d["t"]] @ bet[d["a"]] if d["a"] in bet else 0.0
                    ci = np.array([C5.AI[d["a"]] for d in C], int)
                    rC = np.stack([np.mean(Rt[d["t"]] - sl(d), 0) - mu[C5.AI[d["a"]]] for d in C])
                    Bh = np.stack([C5.blup(VC[j][0], VC[j][1], ci, rC[:, j])[0] for j in range(ND)], 1)
                    for a in acts:
                        te = [d for d in by[a] if all(d is not c for c in C)]
                        for d in te:
                            errs[a].append(np.sqrt(((Rt[d["t"]] - mu[C5.AI[a]] - Bh[C5.AI[a]] - sl(d)) ** 2).mean(0)).mean())
                for a in acts:
                    if errs[a]:
                        rows.append(dict(dataset=name, sub=s, scheme=sname, variant=variant, act=a, rmse=float(np.mean(errs[a]))))
        print(name, s, "done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(diag)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TO = C1.load(); To = [dict(d, a={"walking": "walk", "squat": "squat", "STS": "sts", "DJ": "dj"}[d["a"]]) for d in TO]
    (D1, G1), (D2, G2) = run("OpenCap", To, ["walk", "squat", "sts", "dj"]), run("SUMediPose", C5.load("2cam"), ["walk", "squat", "sqj"])
    D = pd.concat([D1, D2]); D.to_csv(OUT / "cx13_cells.csv", index=False); G = pd.concat([G1, G2])
    pd.set_option("display.width", 220)
    print("\nslope prior (K=2): between-subject tr(Omega) vs within-subject tr(W), mean over DOF and folds:\n",
          G.groupby(["dataset", "act"])[["om_tr", "w_tr"]].mean().round(4).to_string())
    print("\n=== RMSE by activity (deg)\n", D.pivot_table(index=["dataset", "scheme", "act"], columns="variant", values="rmse").round(3).to_string())
    S = D.groupby(["dataset", "scheme", "variant", "sub"]).rmse.mean().unstack("variant")      # subject: mean over activities
    print("\n=== paper-style-ish (mean over activities within subject, then subjects)\n", S.groupby(["dataset", "scheme"]).mean().round(3).to_string())
    print("\nPaired vs hical (positive = slope version better):")
    for (ds, sc), g in S.groupby(["dataset", "scheme"]):
        for v in [c for c in g.columns if c != "hical"]:
            d = (g["hical"] - g[v]).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {ds:10s} {sc:9s} {v:12s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")


if __name__ == "__main__":
    main()
