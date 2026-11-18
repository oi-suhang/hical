# Part of the HiCal code release. Research-stage name: cx2_shrink_20261018.py (see docs/MODULE_MAP.md).
"""Shrinkage (REML variance components, BLUP) of personal offsets
toward the population prediction, vs unshrunk / diagonal / full-covariance / inner-LOSO weight selection; CX1 budgets + same-day
cross-session protocol (Session0 DJ/squat/STS -> Session1 walking, matched remaining walking trials). v0.3 backend.
e = estimate - truth; residual r = e - g(x) - mu_a; corrected = x - g(x) - mu_a - b_hat_a."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402

ACTS, ND, ROT = C1.ACTS, C1.ND, C1.ROT; AI = {a: i for i, a in enumerate(ACTS)}
OUT = Path(f"{_hp.OUT}/cx2"); BE = "v0.3"; WGRID = [0.0, 0.25, 0.5, 0.75, 1.0]
_T = None


def T_():
    global _T
    if _T is None:
        _T = C1.load()
    return _T


# ---------------- base models ----------------
def fit_base(rows, fam):
    """returns {act: callable X -> e_hat}"""
    out = {}
    for a in ACTS:
        ra = [d for d in rows if d["a"] == a]
        if fam == "B":
            subs = sorted({d["s"] for d in ra})
            c = np.mean([np.mean([np.mean(d[BE] - d["Y"], 0) for d in ra if d["s"] == s], 0) for s in subs], 0)
            out[a] = (lambda c: (lambda X: np.broadcast_to(c, X.shape)))(c)
        else:
            out[a] = C1.Model(ra, BE)
    return out


# ---------------- REML variance components ----------------
def unpack(th, kind):
    s2 = np.exp(2 * th[4:8])
    if kind == "full":
        L = np.zeros((4, 4)); L[np.tril_indices(4)] = th[8:18]; L[np.diag_indices(4)] = np.exp(L[np.diag_indices(4)]); S = L @ L.T
    else:
        tau = np.exp(th[:4]); rho = 0.0 if kind == "diag" else -1 / 3 + (4 / 3) / (1 + np.exp(-th[8]))
        S = np.outer(tau, tau) * (rho + (1 - rho) * np.eye(4))
    return S, s2


def reml(data, kind):
    """data: list of (act_idx array, r array) per subject (one DOF). Returns Sigma_b (4x4), sigma2 (4), mu (4)."""
    allr = np.concatenate([r for _, r in data]); alli = np.concatenate([i for i, _ in data])
    wv = np.mean([np.var(r[i == a], ddof=1) for i, r in data for a in range(4) if (i == a).sum() > 1] or [np.var(allr)]) + 1e-6
    sm = [np.array([r[i == a].mean() for a in range(4) if (i == a).any()]) for i, r in data]
    bv = max(np.var(np.concatenate(sm)) - wv / 3, wv * 0.1)
    def nll(th):
        S, s2 = unpack(th, kind); A = np.zeros((4, 4)); bvec = np.zeros(4); ld = 0.0; Vi = []
        for i, r in data:
            Z = np.eye(4)[i]; V = Z @ S @ Z.T + np.diag(s2[i]); c, low = np.linalg.slogdet(V)
            if c <= 0:
                return 1e10
            Vinv = np.linalg.inv(V); Vi.append(Vinv); ld += low; A += Z.T @ Vinv @ Z; bvec += Z.T @ Vinv @ r
        sa, la = np.linalg.slogdet(A + 1e-9 * np.eye(4))
        mu = np.linalg.solve(A + 1e-9 * np.eye(4), bvec); q = sum((r - mu[i]) @ Vv @ (r - mu[i]) for (i, r), Vv in zip(data, Vi))
        return 0.5 * (ld + la + q)
    th0 = np.r_[np.full(4, 0.5 * np.log(bv)), np.full(4, 0.5 * np.log(wv))]
    if kind == "cs":
        th0 = np.r_[th0, 0.0]
    elif kind == "full":
        L0 = np.eye(4) * np.sqrt(bv); L0[np.diag_indices(4)] = np.log(np.diag(L0)); th0 = np.r_[th0, L0[np.tril_indices(4)]]
    res = minimize(nll, th0, method="L-BFGS-B", options=dict(maxiter=300))
    S, s2 = unpack(res.x, kind)
    A = sum(np.eye(4)[i].T @ np.linalg.inv(np.eye(4)[i] @ S @ np.eye(4)[i].T + np.diag(s2[i])) @ np.eye(4)[i] for i, _ in data)
    bvec = sum(np.eye(4)[i].T @ np.linalg.inv(np.eye(4)[i] @ S @ np.eye(4)[i].T + np.diag(s2[i])) @ r for i, r in data)
    return S, s2, np.linalg.solve(A + 1e-9 * np.eye(4), bvec)


def blup(S, s2, ci, rc):
    Z = np.eye(4)[ci]; return S @ Z.T @ np.linalg.solve(Z @ S @ Z.T + np.diag(s2[ci]), rc)


# ---------------- calibration draws ----------------
def draws(own, rng):
    out = C1.draws(own, rng)
    by = {a: sorted([d for d in own if d["a"] == a], key=lambda d: d["t"]) for a in ACTS}
    combos = list(itertools.product(by["walking"], by["DJ"], by["squat"], by["STS"])); idx = rng.choice(len(combos), min(50, len(combos)), replace=False)
    for k in (1, 2, 3):
        out[("xsess S0->walk", k)] = [list(combos[i][1:1 + k]) + [("TEST_WALK_EXCL", combos[i][0]["t"])] for i in idx]
    out[("xsess within-walk", 1)] = [[combos[i][0], ("TEST_WALK_EXCL", combos[i][0]["t"])] for i in idx]
    return out


def split(C, own):
    """returns calibration trials, test trials (cross-session protocol: test = walking minus excluded trial)."""
    excl = [c[1] for c in C if isinstance(c, tuple)]; cal = [c for c in C if not isinstance(c, tuple)]
    names = {d["t"] for d in cal}
    if excl:
        return cal, [d for d in own if d["a"] == "walking" and d["t"] != excl[0] and d["t"] not in names], True
    return cal, [d for d in own if d["t"] not in names], False


def shared(scheme):
    return scheme != "same-activity"


# ---------------- per outer subject ----------------
def run_outer(s):
    T = T_(); rng = np.random.default_rng(abs(hash(s)) % 2 ** 32 if False else int(s.replace("subject", "")) + 20261018)
    train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; tsubs = sorted({d["s"] for d in train})
    acc = defaultdict(lambda: np.zeros(ND)); mae = defaultdict(lambda: np.zeros(ND)); wt = defaultdict(float); info = []
    D_own = draws(own, rng)
    for fam in ("B", "AB"):
        g = fit_base(train, fam)
        # cross-fitted residual frames for training subjects
        R = {}
        g_inner = {}
        for s2 in tsubs:
            gi = fit_base([d for d in train if d["s"] != s2], fam); g_inner[s2] = gi
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        VC = {}
        for kind in ("diag", "cs", "full"):
            VC[kind] = []
            for j in range(ND):
                data = [(np.array([AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs]
                VC[kind].append(reml(data, kind))
        mu = np.stack([VC["cs"][j][2] for j in range(ND)], 1)        # (4, ND) activity means of cross-fitted residuals
        for j in range(ND):
            S, s2v, _ = VC["cs"][j]; rho = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1] + 1e-12)
            info.append(dict(outer=s, fam=fam, coord=ROT[j], rho=rho, **{f"w1_{a}": S[i, i] / (S[i, i] + s2v[i]) for i, a in enumerate(ACTS)},
                             **{f"tau_{a}": np.sqrt(S[i, i]) for i, a in enumerate(ACTS)}, **{f"sig_{a}": np.sqrt(s2v[i]) for i, a in enumerate(ACTS)}))
        # inner LOSO weight selection per scheme and DOF
        wsel = {}
        rng_in = np.random.default_rng(7)
        for s2 in tsubs:
            own2 = [d for d in train if d["s"] == s2]; D2 = draws(own2, rng_in)
            mu2 = np.stack([np.mean([np.mean([R[d["t"], s3].mean(0) for d in train if d["s"] == s3 and d["a"] == a], 0) for s3 in tsubs if s3 != s2], 0) for a in ACTS])
            for key, Cs in D2.items():
                sc = wsel.setdefault(key, np.zeros((len(WGRID), ND)))
                for C in Cs[:20]:
                    cal, te, _ = split(C, own2)
                    rC = {d["t"]: R[d["t"], s2].mean(0) - mu2[AI[d["a"]]] for d in cal}
                    for d in te:
                        b = np.mean(list(rC.values()), 0) if shared(key[0]) else np.mean([rC[c["t"]] for c in cal if c["a"] == d["a"]], 0)
                        base = R[d["t"], s2] - mu2[AI[d["a"]]]
                        for wi, w in enumerate(WGRID):
                            sc[wi] += np.sqrt(np.mean((base - w * b) ** 2, 0)) / len(Cs[:20])
        wpick = {k: np.array(WGRID)[v.argmin(0)] for k, v in wsel.items()}
        for k, v in wpick.items():
            info.append(dict(outer=s, fam=fam, coord="__wpick__", scheme=k[0], k=k[1], **{c: v[j] for j, c in enumerate(ROT)}))
        # evaluate outer subject
        Gx = {d["t"]: g[d["a"]](d[BE]) for d in own}
        for key, Cs in D_own.items():
            for C in Cs:
                cal, te, xs = split(C, own)
                rC = np.stack([np.mean(d[BE] - Gx[d["t"]] - d["Y"], 0) - mu[AI[d["a"]]] for d in cal]); ci = np.array([AI[d["a"]] for d in cal])
                eC = np.stack([np.mean(d[BE] - d["Y"], 0) for d in cal])
                Bh = {kind: np.stack([blup(VC[kind][j][0], VC[kind][j][1], ci, rC[:, j]) for j in range(ND)], 1) for kind in ("diag", "cs", "full")}
                for d in te:
                    X, Y = d[BE], d["Y"]; a = AI[d["a"]]; base = X - Gx[d["t"]] - mu[a]
                    if shared(key[0]):
                        b_un = rC.mean(0); cx1 = eC.mean(0) if fam == "B" else np.mean([np.mean(c[BE] - Gx[c["t"]] - c["Y"], 0) for c in cal], 0)
                    else:
                        m = ci == a; b_un = rC[m].mean(0); cx1 = eC[m].mean(0) if fam == "B" else np.mean([np.mean(c[BE] - Gx[c["t"]] - c["Y"], 0) for c in cal if AI[c["a"]] == a], 0)
                    P = {"pop": base, "unshrunk": base - b_un, "w-select": base - wpick[key] * b_un,
                         "CX1 original": (X - cx1) if fam == "B" else (X - Gx[d["t"]] - cx1)}
                    for kind, nm in (("diag", "diag-shrink"), ("cs", "corr-shrink"), ("full", "full-shrink")):
                        P[nm] = base - Bh[kind][a]
                    for cond, Z in P.items():
                        kk = (fam, key[0], key[1], cond, s, d["a"]); w = 1.0 / len(Cs)
                        acc[kk] += w * C1.rmse(Z, Y); mae[kk] += w * np.mean(np.abs(Z - Y), 0); wt[kk] += w
        print("outer", s, fam, "done", flush=True)
    rows = [dict(fam=k[0], scheme=k[1], k=k[2], cond=k[3], sub=k[4], act=k[5], w=wt[k], **{f"r_{c}": v for c, v in zip(ROT, acc[k] / wt[k])},
                 **{f"m_{c}": v for c, v in zip(ROT, mae[k] / wt[k])}) for k in acc]
    return rows, info


def cams():
    import pickle
    rows = []
    for s in sorted({d["s"] for d in T_()}):
        P = {}
        for p in sorted(C1.DATA.joinpath(s, "VideoData").glob("Session*/Cam*/cameraIntrinsicsExtrinsics.pickle")):
            c = pickle.load(open(p, "rb")); P[(p.parent.parent.name, p.parent.name)] = c
        for cam in sorted({k[1] for k in P}):
            if ("Session0", cam) in P and ("Session1", cam) in P:
                a, b = P[("Session0", cam)], P[("Session1", cam)]
                ca = -a["rotation"].T @ a["translation"].reshape(3); cb = -b["rotation"].T @ b["translation"].reshape(3)
                Rr = a["rotation"] @ b["rotation"].T; ang = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
                rows.append(dict(sub=s, cam=cam, center_shift_mm=float(np.linalg.norm(ca - cb)), rot_deg=float(ang)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subs = sorted({d["s"] for d in T_()})
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run_outer, subs))
    R = pd.DataFrame([r for rows, _ in res for r in rows]); I = pd.DataFrame([r for _, info in res for r in info])
    R.to_csv(OUT / "cx2_cells.csv", index=False); I.to_csv(OUT / "cx2_info.csv", index=False)
    cm = cams(); cm.to_csv(OUT / "cx2_cams.csv", index=False)
    print("\nCamera change Session0 -> Session1 (per subject-camera): center shift mm median", round(cm.center_shift_mm.median()),
          "[", round(cm.center_shift_mm.min()), round(cm.center_shift_mm.max()), "], rotation deg median", round(cm.rot_deg.median(), 1),
          "[", round(cm.rot_deg.min(), 1), round(cm.rot_deg.max(), 1), "]")
    rc = [f"r_{c}" for c in ROT]; mc = [f"m_{c}" for c in ROT]; tc = [f"r_{ROT[j]}" for j in C1.TRUNK]
    R["rmse"] = R[rc].mean(1); R["mae"] = R[mc].mean(1); R["trunk"] = R[tc].mean(1)
    def paper(g, col):
        acts = [a for a in ACTS if a in set(g.act)]
        return np.mean([np.average(g[g.act == a][col], weights=g[g.act == a].w) for a in acts])
    O = pd.DataFrame([dict(zip(["fam", "scheme", "k", "cond"], key), rmse=paper(g, "rmse"), mae=paper(g, "mae"), trunk=paper(g, "trunk"))
                      for key, g in R.groupby(["fam", "scheme", "k", "cond"])])
    O.to_csv(OUT / "cx2_summary.csv", index=False)
    order = ["pop", "CX1 original", "unshrunk", "w-select", "diag-shrink", "corr-shrink", "full-shrink"]
    for fam in ("B", "AB"):
        for col in ("rmse", "trunk", "mae"):
            print(f"\n=== family {fam}: paper-style {col} (cross-session rows: walking test trials only)\n",
                  O[O.fam == fam].pivot_table(index=["scheme", "k"], columns="cond", values=col)[order].round(2).to_string())
    print("\nPaired subject-level differences (positive = first worse), bootstrap 95% CI, n improved:")
    for (fam, scheme, k), g in R.groupby(["fam", "scheme", "k"]):
        S = g.groupby(["cond", "sub", "act"]).rmse.mean().groupby(["cond", "sub"]).mean().unstack(0)
        for a_, b_ in (("unshrunk", "corr-shrink"), ("pop", "corr-shrink"), ("diag-shrink", "corr-shrink"), ("w-select", "corr-shrink")):
            d = (S[a_] - S[b_]).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {fam:2s} {scheme:18s} k={k}  {a_:>11s} - {b_:<11s}: {d.mean():+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]  {int((d > 0).sum())}/10")
    print("\nPer-DOF corr-shrink vs unshrunk (max-T p<.05 listed; negative = shrink better):")
    for (fam, scheme, k), g in R.groupby(["fam", "scheme", "k"]):
        Dm = [g[g.cond == c].groupby(["sub", "act"])[rc].mean().groupby("sub").mean().values for c in ("corr-shrink", "unshrunk")]
        X = Dm[0] - Dm[1]; t0, p = C1.maxT(X)
        print(f"  {fam} {scheme} k={k}: shrink better in {int((X.mean(0) < 0).sum())}/18; sig: " + ", ".join(f"{ROT[j]} {X.mean(0)[j]:+.2f}" for j in range(ND) if p[j] < 0.05))
    I2 = I[I.coord != "__wpick__"]
    print("\nShrinkage weight for 1 same-activity trial, tau/sigma, rho (median over outer folds and DOFs):\n",
          I2.groupby("fam")[[f"w1_{a}" for a in ACTS] + [f"tau_{a}" for a in ACTS] + [f"sig_{a}" for a in ACTS] + ["rho"]].median().round(2).T.to_string())
    print("\nrho by DOF (family AB, median over folds):\n", I2[I2.fam == "AB"].groupby("coord").rho.median().round(2).to_string())


if __name__ == "__main__":
    main()
