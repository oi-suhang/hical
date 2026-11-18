# Part of the HiCal code release. Research-stage name: cx13b_slope_general_20261020.py (see docs/MODULE_MAP.md).
"""Making HiCal-RS general (fix the SUMediPose-walk failure without hand-picking activities). K = 2 throughout.
Variants (all deployable; every choice made on training subjects only):
  rs        : cx13 per-activity slope, EB shrink Omega(Omega + W/n)^-1
  rs-clip   : + extrapolation guard: test-frame pose features clipped to the range seen in that activity's calibration trials
  rs-gate   : + data-driven gate: slope multiplied by c_a in {0, .25, .5, .75, 1}, chosen per activity by inner LOSO over training
              subjects (prior re-estimated without the inner subject; one trial calibrates, another same-activity trial tests)
  rs-gate-clip
  sh        : shared pose space across activities (PCA on all activities, centred per activity), one personal slope per subject
              shared by all activities, estimated from all calibration trials (so it also reaches activities without calibration)
  sh-gate   : shared + gate (single c chosen by inner LOSO)
Intercept: HiCal cs BLUP on slope-corrected calibration means (as cx13). Schemes/test sets identical to cx13."""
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
import hical.core.slopes as R13  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx13b"); BE = "v0.3"; K = 2; GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def pca_shared(rows, acts):
    """centre each activity at its own mean, then common PCA."""
    cen = {a: np.concatenate([d[BE][::5] for d in rows if d["a"] == a]).mean(0) for a in acts}
    X = np.concatenate([d[BE][::5] - cen[d["a"]] for d in rows]); s = X.std(0) + 1e-6
    _, _, Vt = np.linalg.svd(X / s, full_matrices=False); return cen, s, Vt


def zs(d, PS):
    cen, s, Vt = PS; return ((d[BE] - cen[d["a"]]) / s) @ Vt[:K].T


def clipz(z, ref):
    if ref is None:
        return z
    lo, hi = ref; return np.clip(z, lo, hi)


def gate(train, R, feat, acts_keys, shared, clip):
    """inner LOSO choice of c per key (activity, or 'all' if shared)."""
    subs = sorted({d["s"] for d in train}); sc = {k: np.zeros(len(GRID)) for k in acts_keys}; cnt = {k: 0 for k in acts_keys}
    for s2 in subs:
        bs = {}
        for d in train:
            if d["s"] != s2:
                key = "all" if shared else d["a"]
                bs.setdefault(key, {}).setdefault(d["s"], []).append(R13.slope(R[d["t"], d["s"]], feat(d)))
        pri = {k: R13.slope_prior(v, K) for k, v in bs.items()}
        own = [d for d in train if d["s"] == s2]
        for a in sorted({d["a"] for d in own}):
            tr = [d for d in own if d["a"] == a]
            if len(tr) < 2:
                continue
            key = "all" if shared else a
            for c1, c2 in itertools.permutations(tr, 2):
                z1, z2 = feat(c1), feat(c2); ref = (z1.min(0), z1.max(0)) if clip else None
                bp = R13.post_slope(*pri[key], [R13.slope(R[c1["t"], s2], z1)])
                r1, r2 = R[c1["t"], s2], R[c2["t"], s2]
                for i, c in enumerate(GRID):
                    b = c * bp; ic = (r1 - z1 @ b).mean(0); sc[key][i] += np.sqrt(((r2 - ic - clipz(z2, ref) @ b) ** 2).mean(0)).mean()
                cnt[key] += 1
    return {k: GRID[int(np.argmin(v))] if cnt[k] else 0.0 for k, v in sc.items()}


def run(name, T, acts):
    C8.setup(acts); ND = C1.ND; subs = sorted({d["s"] for d in T}); rows = []; gates = []; rng = np.random.default_rng(20261020)
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; tsubs = sorted({d["s"] for d in train})
        g = C5.fit_A(train); R = {}
        for s2 in tsubs:
            gi = C5.fit_A([d for d in train if d["s"] != s2])
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        P = {a: R13.pca([d for d in train if d["a"] == a]) for a in acts}; PS = pca_shared(train, acts)
        fa = lambda d: R13.feats(d[BE], P[d["a"]], K); fs = lambda d: zs(d, PS)
        bsa, bss = {}, {}
        for d in train:
            bsa.setdefault(d["a"], {}).setdefault(d["s"], []).append(R13.slope(R[d["t"], d["s"]], fa(d)))
            bss.setdefault(d["s"], []).append(R13.slope(R[d["t"], d["s"]], fs(d)))
        pa = {a: R13.slope_prior(v, K) for a, v in bsa.items()}; psh = R13.slope_prior(bss, K)
        ga = gate(train, R, fa, acts, False, False); gac = gate(train, R, fa, acts, False, True); gsh = gate(train, R, fs, ["all"], True, False)
        gates.append(dict(dataset=name, sub=s, **{f"gate_{a}": ga[a] for a in acts}, **{f"gateclip_{a}": gac[a] for a in acts}, gate_shared=gsh["all"]))
        VC = [C5.reml([(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs], "cs") for j in range(ND)]
        mu = np.stack([VC[j][2] for j in range(ND)], 1)
        Gx = {d["t"]: g[d["a"]](d[BE]) for d in own}; Rt = {d["t"]: d[BE] - Gx[d["t"]] - d["Y"] for d in own}
        Za = {d["t"]: fa(d) for d in own}; Zs = {d["t"]: fs(d) for d in own}
        by = {a: [d for d in own if d["a"] == a] for a in acts}
        sch = {"one-each": [list(c) for c in itertools.product(*[by[a] for a in acts if len(by[a]) >= 2])], "walk x1": [[w] for w in by["walk"]]}
        for sname, Cs in sch.items():
            if len(Cs) > 10:
                Cs = [Cs[i] for i in rng.choice(len(Cs), 10, replace=False)]
            for v in ["hical", "rs", "rs-clip", "rs-gate", "rs-gate-clip", "sh", "sh-gate"]:
                errs = {a: [] for a in acts}
                for C in Cs:
                    if v == "hical":
                        sl = lambda d: 0.0
                    elif v.startswith("rs"):
                        bet, ref = {}, {}
                        for a in acts:
                            cal = [d for d in C if d["a"] == a]
                            if cal:
                                c = (gac[a] if "clip" in v else ga[a]) if "gate" in v else 1.0
                                bet[a] = c * R13.post_slope(*pa[a], [R13.slope(Rt[d["t"]], Za[d["t"]]) for d in cal])
                                zz = np.concatenate([Za[d["t"]] for d in cal]); ref[a] = (zz.min(0), zz.max(0)) if "clip" in v else None
                        sl = lambda d, bet=bet, ref=ref: clipz(Za[d["t"]], ref[d["a"]]) @ bet[d["a"]] if d["a"] in bet else 0.0
                    else:
                        c = gsh["all"] if "gate" in v else 1.0
                        b = c * R13.post_slope(*psh, [R13.slope(Rt[d["t"]], Zs[d["t"]]) for d in C])
                        sl = lambda d, b=b: Zs[d["t"]] @ b
                    ci = np.array([C5.AI[d["a"]] for d in C], int)
                    rC = np.stack([np.mean(Rt[d["t"]] - sl(d), 0) - mu[C5.AI[d["a"]]] for d in C])
                    Bh = np.stack([C5.blup(VC[j][0], VC[j][1], ci, rC[:, j])[0] for j in range(ND)], 1)
                    for a in acts:
                        for d in [d for d in by[a] if all(d is not c for c in C)]:
                            errs[a].append(np.sqrt(((Rt[d["t"]] - mu[C5.AI[a]] - Bh[C5.AI[a]] - sl(d)) ** 2).mean(0)).mean())
                for a in acts:
                    if errs[a]:
                        rows.append(dict(dataset=name, sub=s, scheme=sname, variant=v, act=a, rmse=float(np.mean(errs[a]))))
        print(name, s, "done", ga, gsh, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(gates)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TO = C1.load(); To = [dict(d, a={"walking": "walk", "squat": "squat", "STS": "sts", "DJ": "dj"}[d["a"]]) for d in TO]
    (D1, G1), (D2, G2) = run("OpenCap", To, ["walk", "squat", "sts", "dj"]), run("SUMediPose", C5.load("2cam"), ["walk", "squat", "sqj"])
    D = pd.concat([D1, D2]); D.to_csv(OUT / "cx13b_cells.csv", index=False); G = pd.concat([G1, G2]); G.to_csv(OUT / "cx13b_gates.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nchosen gates (mean over folds):\n", G.groupby("dataset").mean(numeric_only=True).round(2).to_string())
    print("\n=== RMSE by activity\n", D.pivot_table(index=["dataset", "scheme", "act"], columns="variant", values="rmse").round(3).to_string())
    S = D.groupby(["dataset", "scheme", "variant", "sub"]).rmse.mean().unstack("variant")
    print("\n=== mean over activities within subject, then subjects\n", S.groupby(["dataset", "scheme"]).mean().round(3).to_string())
    print("\nPaired vs hical (positive = better):")
    for (ds, sc), g in S.groupby(["dataset", "scheme"]):
        for v in [c for c in g.columns if c != "hical"]:
            d = (g["hical"] - g[v]).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {ds:10s} {sc:9s} {v:13s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")


if __name__ == "__main__":
    main()
