# Part of the HiCal code release. Research-stage name: cx8_optimal_design_20261019.py (see docs/MODULE_MAP.md).
"""(strengthening 1): optimal calibration-protocol design for HiCal.
Criterion (A-optimal, chosen BEFORE seeing the test subject): sum over target activities and DOFs of the posterior variance
Var(b_a | C) implied by the training-fold Sigma_b (cs) and trial noise sigma^2 -- depends only on the activity composition of C.
Fair evaluation: per test subject one fixed held-out trial per activity (test set identical for every design); every feasible
design (activity multiset within the subject's calibration pool, k = 1..K) is realised with up to 10 concrete trial draws.
Reports: optimal design vs fixed heuristics vs mean of all designs (random) vs per-subject best (oracle); Spearman between
criterion and realised error; time-budget variant (cost = mean training duration of each activity).
Datasets: OpenCap (v0.3, 4 activities, 18 DOF) and SUMediPose (2cam IK, 3 activities, 18 DOF)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.offsets as C5  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx8"); BE = "v0.3"; RNG = np.random.default_rng(20261019)


def setup(acts):
    C5.ACTS = acts; C5.NA = len(acts); C5.AI = {a: i for i, a in enumerate(acts)}


def subject_designs(name, T, acts, heuristics, K, reps):
    setup(acts); ND = C1.ND; subs = sorted({d["s"] for d in T}); rows = []
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = sorted([d for d in T if d["s"] == s], key=lambda d: d["t"]); tsubs = sorted({d["s"] for d in train})
        g = C5.fit_A(train); R = {}
        for s2 in tsubs:
            gi = C5.fit_A([d for d in train if d["s"] != s2])
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        VC = [C5.reml([(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs], "cs") for j in range(ND)]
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
                  # realise with concrete trials
                  choices = list(itertools.product(*[list(itertools.combinations(pool[a], cnt[a])) for a in cnt])) if cnt else [()]
                  if len(choices) > 10:
                      choices = [choices[i] for i in RNG.choice(len(choices), 10, replace=False)]
                  errs, wid = [], []
                  for ch in choices:
                      C = [d for grp in ch for d in grp]
                      rC = np.stack([rC_all[d["t"]] for d in C]) if C else np.zeros((0, ND))
                      out = [C5.blup(VC[j][0], VC[j][1], ci, rC[:, j]) for j in range(ND)]
                      Bh = np.stack([o[0] for o in out], 1); PV = np.stack([o[1] for o in out], 1)
                      e = [C1.rmse(d[BE] - Gx[d["t"]] - mu[C5.AI[d["a"]]] - Bh[C5.AI[d["a"]]], d["Y"]).mean() for d in test.values()]
                      errs.append(np.mean(e)); wid.append(np.mean(np.sqrt(PV[[C5.AI[a] for a in test]])))
                  rows.append(dict(dataset=name, sub=s, rep=rep, k=k, design="+".join(comp) if comp else "none", cost_s=sum(cost[a] for a in comp),
                                   score=score, rmse=float(np.mean(errs)), mse=float(np.mean(np.square(errs))), post_sd=float(np.mean(wid))))
        print(name, s, "done", flush=True)
    return pd.DataFrame(rows)


def analyse(D, heuristics, budgets):
    D = D.groupby(["dataset", "sub", "k", "design"], as_index=False).agg(cost_s=("cost_s", "mean"), score=("score", "mean"), rmse=("rmse", "mean"), mse=("mse", "mean"), post_sd=("post_sd", "mean"))
    out = []
    for (ds, s), g in D.groupby(["dataset", "sub"]):
        for k, gk in g.groupby("k"):
            if k == 0:
                continue
            opt = gk.loc[gk.score.idxmin()]; best = gk.loc[gk.rmse.idxmin()]
            row = dict(dataset=ds, sub=s, budget=f"k={k}", opt_design=opt.design, opt_rmse=opt.rmse, random_rmse=gk.rmse.mean(), oracle_rmse=best.rmse,
                       oracle_design=best.design, rank_of_opt=int((gk.rmse < opt.rmse).sum()) + 1, n_designs=len(gk),
                       spearman=spearmanr(gk.score, gk.mse).correlation if len(gk) > 2 else np.nan)
            for hname, hd in heuristics.get(k, {}).items():
                h = gk[gk.design == hd]; row[f"heur_{hname}"] = h.rmse.iloc[0] if len(h) else np.nan
            out.append(row)
        for B in budgets[ds]:
            gb = g[(g.cost_s <= B) & (g.k > 0)]
            if not len(gb):
                continue
            opt = gb.loc[gb.score.idxmin()]
            out.append(dict(dataset=ds, sub=s, budget=f"<= {B:.0f}s", opt_design=opt.design, opt_rmse=opt.rmse, random_rmse=gb.rmse.mean(),
                            oracle_rmse=gb.rmse.min(), oracle_design=gb.loc[gb.rmse.idxmin()].design, rank_of_opt=int((gb.rmse < opt.rmse).sum()) + 1,
                            n_designs=len(gb), spearman=spearmanr(gb.score, gb.mse).correlation if len(gb) > 2 else np.nan))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TO = C1.load(); To = [dict(d, a={"walking": "walk", "squat": "squat", "STS": "sts", "DJ": "dj"}[d["a"]]) for d in TO]
    D1 = subject_designs("OpenCap", To, ["walk", "squat", "sts", "dj"], None, 4, reps=2)
    TS = C5.load("2cam"); D2 = subject_designs("SUMediPose", TS, ["walk", "squat", "sqj"], None, 3, reps=2)
    D = pd.concat([D1, D2]); D.to_csv(OUT / "cx8_designs.csv", index=False)
    heur = {1: {"walk": "walk"}, 2: {"walk+squat": "walk+squat", "walk x2": "walk+walk"},
            3: {"walk+squat+sts": "walk+squat+sts", "walk+squat+sqj": "walk+squat+sqj"}, 4: {"one each": "walk+squat+sts+dj"}}
    budgets = {"OpenCap": [3, 15, 30], "SUMediPose": [15, 30, 60]}
    A = analyse(D, heur, budgets); A.to_csv(OUT / "cx8_summary.csv", index=False)
    cols = ["opt_rmse", "random_rmse", "oracle_rmse"] + [c for c in A.columns if c.startswith("heur_")]
    print("\n=== mean over subjects (18-DOF RMSE on fixed held-out trials, HiCal)\n", A.groupby(["dataset", "budget"])[cols].mean().round(3).to_string())
    print("\nrank of optimal design / number of designs, and Spearman(criterion, realised RMSE):\n",
          A.groupby(["dataset", "budget"]).agg(rank=("rank_of_opt", "mean"), n=("n_designs", "mean"), spearman=("spearman", "mean")).round(2).to_string())
    print("\nchosen designs:\n", A.groupby(["dataset", "budget"]).opt_design.agg(lambda x: x.value_counts().to_dict()).to_string())
    print("\nPaired (subject) differences, positive = optimal better:")
    for (ds, b), g in A.groupby(["dataset", "budget"]):
        for ref in ["random_rmse"] + [c for c in g.columns if c.startswith("heur_") and g[c].notna().all()]:
            d = (g[ref] - g.opt_rmse).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {ds:10s} {b:8s} vs {ref:22s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")
        d = (g.opt_rmse - g.oracle_rmse).values; print(f"  {ds:10s} {b:8s} regret vs oracle design: {d.mean():.3f}")


if __name__ == "__main__":
    main()
