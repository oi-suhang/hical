# Part of the HiCal code release. Research-stage name: cx23_intervals_final_20261020.py (see docs/MODULE_MAP.md).
"""Per-frame prediction intervals around the final method (HiCal-final centre), both datasets.
V = Var(b_a | C) + lambda_j (sigma2_a + s2w_a): posterior offset variance (cs BLUP), trial and within-trial variance from the
training fold, lambda = subject-adaptive scale from the calibration trials' within-trial variance (cx9, n0 = 2).
Scale k_alpha and the baseline are calibrated by inner LOSO with the Final model refitted without the inner subject, using the
same calibration scheme. Baseline: scheme-wise split-conformal (|e| quantile pooled over inner subjects, equal weight per
subject x activity) around the same centre -- i.e. the strongest model-free competitor.
Report 90% (and 80/95%): subject-mean coverage, worst subject, SD across subjects, #subjects < 0.85, mean width, interval score."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.intervals_base as C3  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx23"); LEVELS = [0.8, 0.9, 0.95]; N0 = 2.0; SCH = ["none", "walk x1", "one-each"]


def s2w(M, tr, acts):
    out = np.zeros((len(acts), H.ND)); n = np.zeros(len(acts))
    for d in tr:
        r = M.R[d["t"], d["s"]]; k = acts.index(d["a"]); out[k] += ((r - r.mean(0)) ** 2).sum(0); n[k] += len(r) - 1
    return out / np.maximum(n, 1)[:, None]


def variances(M, C, tests, acts, S2):
    H.C8.setup(acts); AI = H.C5.AI; ci = np.array([AI[d["a"]] for d in C], int)
    PV = np.stack([H.C5.blup(M.VC[j][0], M.VC[j][1], ci, np.zeros(len(ci)))[1] if len(ci) else np.diag(M.VC[j][0]) for j in range(H.ND)], 1)
    if C:
        rat = np.stack([((r := d[H.BE] - M.g[d["a"]](d[H.BE]) - d["Y"]) - r.mean(0)).var(0) / S2[AI[d["a"]]] for d in C])
        lam = (N0 + rat.sum(0)) / (N0 + len(C))
    else:
        lam = np.ones(H.ND)
    sig2 = np.stack([M.VC[j][1] for j in range(H.ND)], 1)
    return [PV[AI[d["a"]]] + lam * (sig2[AI[d["a"]]] + S2[AI[d["a"]]]) for d in tests]


def one_draw(own, acts, sc, rng):
    by = {a: [d for d in own if d["a"] == a] for a in acts}
    if sc == "none":
        return []
    if sc == "walk x1":
        return [by["walk"][rng.integers(len(by["walk"]))]] if by["walk"] else []
    return [by[a][rng.integers(len(by[a]))] for a in acts if by[a]]


def run(name, T, acts):
    subs = sorted({d["s"] for d in T}); rows = []; rng = np.random.default_rng(20261023)
    for s in subs:
        tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; tsubs = sorted({d["s"] for d in tr})
        zs = defaultdict(list); es = defaultdict(list)
        for s2 in tsubs:
            rest = [d for d in tr if d["s"] != s2]; o2 = [d for d in tr if d["s"] == s2]; M2 = H.Final(rest, acts); S2b = s2w(M2, rest, acts)
            for sc in SCH:
                C = one_draw(o2, acts, sc, rng); tests = [d for d in o2 if all(d is not c for c in C)]
                if not tests:
                    continue
                P = M2.predict(C, tests)["hical-final"]; V = variances(M2, C, tests, acts, S2b)
                for d, x, v in zip(tests, P, V):
                    e = np.abs(x - d["Y"]); zs[sc].append((s2, d["a"], e / np.sqrt(v))); es[sc].append((s2, d["a"], e))
        k = {sc: {l: C3.wquant(zs[sc], l) for l in LEVELS} for sc in SCH}; q = {sc: {l: C3.wquant(es[sc], l) for l in LEVELS} for sc in SCH}
        M = H.Final(tr, acts); S2 = s2w(M, tr, acts)
        for sc, Cs in H.schemes(own, acts, rng).items():
            if sc not in SCH:
                continue
            acc = defaultdict(list)
            for C in Cs:
                tests = [d for d in own if all(d is not c for c in C)]; P = M.predict(C, tests)["hical-final"]; V = variances(M, C, tests, acts, S2)
                for d, x, v in zip(tests, P, V):
                    e = np.abs(x - d["Y"])
                    for l in LEVELS:
                        for m, h in (("hical-interval", k[sc][l] * np.sqrt(v)), ("conformal-by-scheme", np.full_like(v, q[sc][l]))):
                            h = np.broadcast_to(h, e.shape); a = 1 - l
                            acc[(m, l, d["a"])].append(((e <= h).mean(), 2 * h.mean(), (2 * h + (2 / a) * np.maximum(e - h, 0)).mean()))
            for (m, l, a), v in acc.items():
                v = np.array(v); rows.append(dict(dataset=name, sub=s, scheme=sc, method=m, level=l, act=a, cov=v[:, 0].mean(), wid=v[:, 1].mean(), score=v[:, 2].mean()))
        print(name, s, "done", {sc: round(k[sc][0.9], 2) for sc in SCH}, flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.concat([run("OpenCap", H.load_opencap(), H.OC_ACTS), run("SUMediPose", H.load_sumedi(), H.SU_ACTS)]); D.to_csv(OUT / "cx23_cells.csv", index=False)
    S = D.groupby(["dataset", "scheme", "method", "level", "sub"])[["cov", "wid", "score"]].mean()
    A = S.groupby(["dataset", "scheme", "method", "level"]).agg(cov=("cov", "mean"), worst=("cov", "min"), sd=("cov", "std"),
                                                                 below85=("cov", lambda x: int((x < 0.85).sum())), wid=("wid", "mean"), score=("score", "mean"))
    pd.set_option("display.width", 220); print("\n=== intervals\n", A.round(3).to_string())
    print("\nPaired 90%: hical-interval vs conformal-by-scheme: |cov-0.9| reduction and score difference (positive = hical better)")
    for (ds, sc), g in S.xs(0.9, level="level").groupby(["dataset", "scheme"]):
        h = g.xs("hical-interval", level="method"); c = g.xs("conformal-by-scheme", level="method")
        d1 = (np.abs(c["cov"] - 0.9) - np.abs(h["cov"] - 0.9)).values[:, None]; d2 = (c["score"] - h["score"]).values[:, None]
        l1, u1 = C1.boot(d1); l2, u2 = C1.boot(d2)
        print(f"  {ds:10s} {sc:9s}: |dev| {d1.mean():+.3f} [{l1[0]:+.3f},{u1[0]:+.3f}]  score {d2.mean():+.3f} [{l2[0]:+.3f},{u2[0]:+.3f}] {int((d2 > 0).sum())}/{len(d2)}")


if __name__ == "__main__":
    main()
