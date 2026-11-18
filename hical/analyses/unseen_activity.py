# Part of the HiCal code release. Research-stage name: cx24_unseen_final_20261020.py (see docs/MODULE_MAP.md).
"""Unseen-activity transfer (cx10) and the cross-session check, redone with the final method.
Target activity a* gets no calibration; calibration = one trial of: walk | nearest activity (highest training correlation of
subject offsets, from cross-fitted residual means) | all other activities | (reference) a* itself.
On OpenCap, target = walk with calibration from the other (session-0) activities is the earlier cross-session protocol.
Methods: Carstensen, HiCal, HiCal-final (population A for 'none')."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx24"); METHODS = ["raw", "carstensen", "A", "hical", "hical-final"]


def offset_corr(M, tr, acts):
    subs = sorted({d["s"] for d in tr}); B = np.full((len(subs), len(acts), H.ND), np.nan)
    for i, s in enumerate(subs):
        for k, a in enumerate(acts):
            v = [M.R[d["t"], s].mean(0) for d in tr if d["s"] == s and d["a"] == a]
            if v:
                B[i, k] = np.mean(v, 0)
    C = np.zeros((len(acts), len(acts)))
    for p, q in itertools.product(range(len(acts)), repeat=2):
        C[p, q] = np.nanmean([np.corrcoef(B[:, p, j], B[:, q, j])[0, 1] for j in range(H.ND)])
    return C


def run(name, T, acts):
    subs = sorted({d["s"] for d in T}); rows = []; rng = np.random.default_rng(20261024)
    for s in subs:
        tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; M = H.Final(tr, acts); Cm = offset_corr(M, tr, acts)
        by = {a: [d for d in own if d["a"] == a] for a in acts}
        for at in acts:
            if not by[at]:
                continue
            oth = [a for a in acts if a != at and by[a]]; ia = acts.index(at)
            near = max(oth, key=lambda a: Cm[ia, acts.index(a)])
            sch = {"none": [[]], "others": [list(c) for c in itertools.product(*[by[a] for a in oth])], "nearest": [[d] for d in by[near]]}
            if at != "walk":
                sch["walk"] = [[w] for w in by["walk"]]
            if len(by[at]) > 1:
                sch["same"] = [[d] for d in by[at]]
            for sc, Cs in sch.items():
                if len(Cs) > 10:
                    Cs = [Cs[i] for i in rng.choice(len(Cs), 10, replace=False)]
                acc = {m: [] for m in METHODS}
                for C in Cs:
                    tests = [d for d in by[at] if all(d is not c for c in C)]; P = M.predict(C, tests)
                    for m in METHODS:
                        acc[m].append(np.mean([H.rmse(x, d["Y"]) for x, d in zip(P[m], tests)]))
                for m, v in acc.items():
                    rows.append(dict(dataset=name, sub=s, target=at, scheme=sc, method=m, nearest=near, rmse=float(np.mean(v))))
        print(name, s, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.concat([run("OpenCap", H.load_opencap(), H.OC_ACTS), run("SUMediPose", H.load_sumedi(), H.SU_ACTS)]); D.to_csv(OUT / "cx24_cells.csv", index=False)
    pd.set_option("display.width", 220)
    print("nearest chosen:\n", D.groupby(["dataset", "target"]).nearest.agg(lambda x: x.value_counts().to_dict()).to_string())
    P = D.pivot_table(index=["dataset", "target", "scheme"], columns="method", values="rmse")[METHODS]
    print("\n=== by target activity (never calibrated except 'same')\n", P.round(3).to_string())
    nw = D[D.target != "walk"].groupby(["dataset", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    print("\n=== non-walk targets, subject means\n", nw.groupby(["dataset", "scheme"]).mean()[METHODS].round(3).to_string())
    print("\nPaired hical-final vs (positive = final better), non-walk targets:")
    for (ds, sc), g in nw.groupby(["dataset", "scheme"]):
        msg = []
        for c in ["carstensen", "hical", "A"]:
            d = (g[c] - g["hical-final"]).dropna().values[:, None]; lo, hi = C1.boot(d); msg.append(f"{c} {d.mean():+.3f} [{lo[0]:+.2f},{hi[0]:+.2f}] {int((d > 0).sum())}/{len(d)}")
        print(f"  {ds:10s} {sc:8s}: " + " | ".join(msg))
    w = D[(D.target == "walk")].groupby(["dataset", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    print("\n=== target = walk (OpenCap 'others' = cross-session protocol)\n", w.groupby(["dataset", "scheme"]).mean()[METHODS].round(3).to_string())
    for (ds, sc), g in w.groupby(["dataset", "scheme"]):
        d = (g["carstensen"] - g["hical-final"]).values[:, None]; lo, hi = C1.boot(d); d2 = (g["A"] - g["hical-final"]).values[:, None]; l2, h2 = C1.boot(d2)
        print(f"  {ds:10s} {sc:8s}: vs carstensen {d.mean():+.3f} [{lo[0]:+.2f},{hi[0]:+.2f}] | vs A {d2.mean():+.3f} [{l2[0]:+.2f},{h2[0]:+.2f}]")


if __name__ == "__main__":
    main()
