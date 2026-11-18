# Part of the HiCal code release. Research-stage name: cx1_ab_20261018.py (see docs/MODULE_MAP.md).
"""A (population nested DOF-wise regression, activity-specific) vs
B (personal mocap calibration constant) vs A+B (frozen f, a = mean_C[e - f(x)]), calibration budgets: all-walking k=1-3, mixed
(walking->squat->STS) k=1-3, same-activity 1 each (k=4). Matched test trials per draw. Backends: v0.3 (main), transfer to v0.1
(frozen v0.3 models/constants) and v0.1 retrained reference. e = estimate - truth."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
from hical.preprocessing.opencap_io import DATA, boot, maxT, read_mot  # noqa: E402
from hical.preprocessing.opencap_video_ik import ROT  # noqa: E402

V = Path(f"{_hp.OUT}/v03off"); F3T = Path(f"{_hp.OUT}/f3t"); OUT = Path(f"{_hp.OUT}/cx1")
ACTS = ["walking", "squat", "STS", "DJ"]; ACT = {"walking": r"walking", "squat": r"squats", "STS": r"STS", "DJ": r"DJ"}
ND = len(ROT); TRUNK = [ROT.index(c) for c in ("pelvis_tilt", "lumbar_extension", "hip_flexion_r", "hip_flexion_l")]
METHODS = ["none", "const", "lin", "ridge_1", "ridge_10", "ridge_100"]; STEP = 10


def load():
    T = []
    for tdir in sorted(V.glob("subject*/*")):
        s, t = tdir.parent.name, tdir.name; p3, p1 = tdir / "V03OFF.mot", F3T / s / t / "HRNet_2-cameras_RAW.mot"
        if not (p3.exists() and p1.exists()):
            continue
        ref = read_mot(DATA / s / "OpenSimData/Mocap/IK" / f"{t}.mot"); d = dict(s=s, t=t, a=next(k for k, rx in ACT.items() if re.match(rx, t)))
        e3, e1 = read_mot(p3), read_mot(p1)
        lo, hi = max(e3["time"][0], e1["time"][0], ref["time"][0]), min(e3["time"][-1], e1["time"][-1], ref["time"][-1])
        m = (ref["time"] >= lo) & (ref["time"] <= hi); tt = ref["time"][m]
        d["Y"] = np.stack([ref[c][m] for c in ROT], 1); d["dur"] = float(tt[-1] - tt[0])
        for k, e in (("v0.3", e3), ("v0.1", e1)):
            d[k] = np.stack([np.interp(tt, e["time"], e[c]) for c in ROT], 1)
        T.append(d)
    return T


class Model:
    """per-DOF method chosen by inner LOSO; predicts error e_hat(X)."""
    def __init__(self, rows, be):
        self.be = be; subs = sorted({d["s"] for d in rows})
        sc = np.zeros((len(METHODS), ND))
        for s2 in subs:
            tr = [d for d in rows if d["s"] != s2]; te = [d for d in rows if d["s"] == s2]; F = self.fit_all(tr)
            for i, m in enumerate(METHODS):
                sc[i] += np.mean([np.sqrt(np.mean((d[be] - self.pred_m(F, m, d[be]) - d["Y"]) ** 2, 0)) for d in te], 0)
        self.pick = sc.argmin(0); self.F = self.fit_all(rows)

    def fit_all(self, rows):
        X = np.concatenate([d[self.be][::STEP] for d in rows]); E = np.concatenate([(d[self.be] - d["Y"])[::STEP] for d in rows])
        subs = sorted({d["s"] for d in rows})
        const = np.mean([np.mean([np.mean(d[self.be] - d["Y"], 0) for d in rows if d["s"] == s], 0) for s in subs], 0)
        lin = [np.polyfit(X[:, j], E[:, j], 1) for j in range(ND)]
        mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; ridge = {}
        for lam in (1, 10, 100):
            R = lam * np.eye(Z.shape[1]) * len(X) / 1000; R[0, 0] = 0; ridge[lam] = np.linalg.solve(Z.T @ Z + R, Z.T @ E)
        return dict(const=const, lin=lin, mu=mu, sd=sd, ridge=ridge)

    @staticmethod
    def pred_m(F, m, X):
        if m == "none":
            return np.zeros_like(X)
        if m == "const":
            return np.broadcast_to(F["const"], X.shape)
        if m == "lin":
            return np.stack([np.polyval(F["lin"][j], X[:, j]) for j in range(ND)], 1)
        return np.c_[np.ones(len(X)), (X - F["mu"]) / F["sd"]] @ F["ridge"][int(m.split("_")[1])]

    def __call__(self, X):
        P = np.stack([self.pred_m(self.F, m, X) for m in METHODS]); return P[self.pick, :, np.arange(ND)].T


def rmse(Z, Y):
    return np.sqrt(np.mean((Z - Y) ** 2, 0))


def draws(own, rng):
    by = {a: sorted([d for d in own if d["a"] == a], key=lambda d: d["t"]) for a in ACTS}
    walk = [d for d in by["walking"] if re.match(r"walking\d+$", d["t"])]
    out = {}
    for k in (1, 2, 3):
        out[("all-walking", k)] = [list(c) for c in itertools.combinations(walk, k)]
    out[("mixed", 1)] = [[w] for w in walk]
    out[("mixed", 2)] = [[w, q] for w in walk for q in by["squat"]]
    out[("mixed", 3)] = [[w, q, r] for w in walk for q in by["squat"] for r in by["STS"]]
    combos = list(itertools.product(*[by[a] for a in ACTS])); idx = rng.choice(len(combos), min(50, len(combos)), replace=False)
    out[("same-activity", 4)] = [list(combos[i]) for i in idx]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); T = load(); subs = sorted({d["s"] for d in T}); print("trials", len(T), flush=True)
    rng = np.random.default_rng(20261018)
    # A models: per outer subject, activity, training backend
    A = {}
    for s in subs:
        for a in ACTS:
            tr = [d for d in T if d["s"] != s and d["a"] == a]
            for be in ("v0.3", "v0.1"):
                A[(s, a, be)] = Model(tr, be)
        print("A fitted", s, flush=True)
    pick = pd.DataFrame([dict(sub=s, act=a, be=be, coord=c, method=METHODS[A[(s, a, be)].pick[j]]) for (s, a, be) in A for j, c in enumerate(ROT)])
    pick.to_csv(OUT / "a_picks.csv", index=False)
    # settings: (name, test backend, A model backend, calibration backend)
    SET = [("v0.3", "v0.3", "v0.3", "v0.3"), ("v0.1 frozen-from-v0.3", "v0.1", "v0.3", "v0.3"), ("v0.1 retrained", "v0.1", "v0.1", "v0.1")]
    cache = {}
    def fh(s, d, ab, xb):
        key = (s, d["t"], ab, xb)
        if key not in cache:
            cache[key] = A[(s, d["a"], ab)](d[xb])
        return cache[key]
    acc = defaultdict(lambda: np.zeros(ND)); wt = defaultdict(float); mae = defaultdict(lambda: np.zeros(ND)); calsec = defaultdict(list)
    full = []
    for s in subs:
        own = [d for d in T if d["s"] == s]
        for name, tb, ab, cb in SET:                                           # A on the complete test set
            for d in own:
                f = A[(s, d["a"], ab)]
                for cond, Z in (("raw", d[tb]), ("A", d[tb] - f(d[tb]))):
                    full.append(dict(set=name, sub=s, t=d["t"], act=d["a"], cond=cond, **dict(zip(ROT, rmse(Z, d["Y"])))))
        for (scheme, k), Cs in draws(own, rng).items():
            for C in Cs:
                names = {d["t"] for d in C}; te = [d for d in own if d["t"] not in names]
                calsec[(scheme, k)].append(sum(d["dur"] for d in C))
                for name, tb, ab, cb in SET:
                    if scheme == "same-activity":
                        aB = {d["a"]: np.mean(d[cb] - d["Y"], 0) for d in C}
                        aAB = {d["a"]: np.mean(d[cb] - fh(s, d, ab, cb) - d["Y"], 0) for d in C}
                    else:
                        b = np.mean([np.mean(d[cb] - d["Y"], 0) for d in C], 0)
                        ab_ = np.mean([np.mean(d[cb] - fh(s, d, ab, cb) - d["Y"], 0) for d in C], 0)
                        aB = {x: b for x in ACTS}; aAB = {x: ab_ for x in ACTS}
                    for d in te:
                        f = fh(s, d, ab, tb); X = d[tb]
                        for cond, Z in (("raw", X), ("A", X - f), ("B", X - aB[d["a"]]), ("A+B", X - f - aAB[d["a"]])):
                            key = (name, scheme, k, cond, s, d["a"]); w = 1.0 / len(Cs)
                            acc[key] += w * rmse(Z, d["Y"]); mae[key] += w * np.mean(np.abs(Z - d["Y"]), 0); wt[key] += w
        print("draws done", s, flush=True)
    rows = [dict(set=k[0], scheme=k[1], k=k[2], cond=k[3], sub=k[4], act=k[5], w=wt[k], **{f"r_{c}": v for c, v in zip(ROT, acc[k] / wt[k])},
                 **{f"m_{c}": v for c, v in zip(ROT, mae[k] / wt[k])}) for k in acc]
    R = pd.DataFrame(rows); R.to_csv(OUT / "cx1_cells.csv", index=False); pd.DataFrame(full).to_csv(OUT / "cx1_fullA.csv", index=False)
    rc = [f"r_{c}" for c in ROT]; mc = [f"m_{c}" for c in ROT]; tc = [f"r_{ROT[j]}" for j in TRUNK]
    R["rmse"] = R[rc].mean(1); R["mae"] = R[mc].mean(1); R["trunk"] = R[tc].mean(1)
    def paper(g, col):   # trials pooled per activity (weights = expected number of test trials), then mean over activities
        return g.groupby("act").apply(lambda x: np.average(x[col], weights=x.w)).reindex(ACTS).mean()
    out = []
    for key, g in R.groupby(["set", "scheme", "k", "cond"]):
        subj = g.groupby("sub").apply(lambda x: x.groupby("act").rmse.mean().mean())
        out.append(dict(zip(["set", "scheme", "k", "cond"], key), paper_rmse=paper(g, "rmse"), paper_mae=paper(g, "mae"), paper_trunk=paper(g, "trunk"),
                        subj_rmse=subj.mean()))
    O = pd.DataFrame(out)
    print("\ncalibration seconds per subject (mean):", {f"{a} k={b}": round(float(np.mean(v)), 1) for (a, b), v in calsec.items()})
    for name in [x[0] for x in SET]:
        o = O[O.set == name].pivot_table(index=["scheme", "k"], columns="cond", values=["paper_rmse", "paper_mae", "paper_trunk"]).round(2)
        print(f"\n=== {name} (paper-style, matched test trials per draw)\n", o.to_string())
    F = pd.DataFrame(full); F["rmse"] = F[ROT].mean(1)
    print("\nA on complete test set (paper-style):\n", F.groupby(["set", "cond", "act"]).rmse.mean().unstack()[ACTS].assign(mean=lambda x: x.mean(1)).round(2).to_string())
    # paired statistics (subject level), v0.3 main + transfer
    print("\nPaired subject-level differences (positive = first better), bootstrap 95% CI:")
    for name in [x[0] for x in SET]:
        for (scheme, k), g in R[R.set == name].groupby(["scheme", "k"]):
            S = g.groupby(["cond", "sub", "act"]).rmse.mean().groupby(["cond", "sub"]).mean().unstack(0)
            for a_, b_ in (("raw", "A"), ("raw", "B"), ("A", "B"), ("B", "A+B"), ("A", "A+B")):
                d = (S[a_] - S[b_]).values[:, None]; lo, hi = boot(d)
                print(f"  {name:22s} {scheme:13s} k={k}  {a_:>3s} - {b_:<3s}: {d.mean():+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]  {int((d > 0).sum())}/10")
    print("\nPer-DOF A vs B (v0.3), subject-level RMSE diff A-B (negative = A better), max-T p:")
    for (scheme, k), g in R[R.set == "v0.3"].groupby(["scheme", "k"]):
        D = []
        for cond in ("A", "B"):
            D.append(g[g.cond == cond].groupby(["sub", "act"])[rc].mean().groupby("sub").mean().values)
        X = D[0] - D[1]; t0, p = maxT(X)
        print(f"  {scheme} k={k}: A better in {int((X.mean(0) < 0).sum())}/18 DOFs; sig (p<.05): " +
              ", ".join(f"{ROT[j]} {X.mean(0)[j]:+.2f}" for j in range(ND) if p[j] < 0.05))
    O.to_csv(OUT / "cx1_summary.csv", index=False)


if __name__ == "__main__":
    main()
