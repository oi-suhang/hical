# Part of the HiCal code release. Research-stage name: cx17_athlete_metrics_20261020.py (see docs/MODULE_MAP.md).
"""Athlete-relevant discrete metrics (what biomechanics readers use), final method vs comparators.
Per test trial: peak knee flexion, peak hip flexion, peak ankle dorsiflexion (L/R), knee ROM (L/R), knee peak asymmetry (R - L).
Agreement with mocap on subject x activity means (avoids pseudo-replication): MAE, Bland-Altman bias and 95% limits, ICC(A,1)
(two-way, absolute agreement, single measures). Schemes walk x1 and one-each (<= 10 draws, metrics averaged over draws)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx17"); METHODS = ["raw", "carstensen", "static-offset", "hical", "hical-final"]
J = {k: H.ROT.index(k) for k in ["knee_angle_r", "knee_angle_l", "hip_flexion_r", "hip_flexion_l", "ankle_angle_r", "ankle_angle_l"]}


def metrics(x):
    m = {}
    for side in "rl":
        k, h, a = x[:, J[f"knee_angle_{side}"]], x[:, J[f"hip_flexion_{side}"]], x[:, J[f"ankle_angle_{side}"]]
        m[f"peak_knee_{side}"] = k.max(); m[f"knee_rom_{side}"] = k.max() - k.min(); m[f"peak_hip_{side}"] = h.max(); m[f"peak_dorsi_{side}"] = a.max()
    m["knee_asym"] = m["peak_knee_r"] - m["peak_knee_l"]
    return m


def icc_a1(a, b):
    Y = np.c_[a, b]; n, k = Y.shape; gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def run(name, T, acts, ST):
    subs = sorted({d["s"] for d in T}); rows = []; rng = np.random.default_rng(20261020)
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; M = H.Final(train, acts)
        for sc, Cs in {k: v for k, v in H.schemes(own, acts, rng).items() if k in ("walk x1", "one-each")}.items():
            for C in Cs:
                tests = [d for d in own if all(d is not c for c in C)]; P = M.predict(C, tests, ST.get(s))
                for d_i, d in enumerate(tests):
                    rows.append(dict(dataset=name, sub=s, scheme=sc, act=d["a"], t=d["t"], method="mocap", **metrics(d["Y"])))
                    for m in METHODS:
                        if m in P:
                            rows.append(dict(dataset=name, sub=s, scheme=sc, act=d["a"], t=d["t"], method=m, **metrics(P[m][d_i])))
        print(name, s, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--report" in sys.argv:
        D = pd.read_csv(OUT / "cx17_cells.csv")
    else:
        D = pd.concat([run("OpenCap", H.load_opencap(), H.OC_ACTS, H.statics("OpenCap")), run("SUMediPose", H.load_sumedi(), H.SU_ACTS, H.statics("SUMediPose"))])
        D.to_csv(OUT / "cx17_cells.csv", index=False)
    mcols = [c for c in D.columns if c.startswith(("peak_", "knee_"))]
    G = D.groupby(["dataset", "scheme", "act", "sub", "method"])[mcols].mean()      # subject x activity means (over trials, draws)
    out = []
    for (ds, sc), g in G.groupby(["dataset", "scheme"]):
        ref = g.xs("mocap", level="method")
        for m in METHODS:
            if m not in g.index.get_level_values("method"):
                continue
            est = g.xs(m, level="method").reindex(ref.index)
            for c in mcols:
                a, b = est[c].values, ref[c].values; ok = np.isfinite(a) & np.isfinite(b); d = a[ok] - b[ok]
                out.append(dict(dataset=ds, scheme=sc, method=m, metric=c, mae=np.abs(d).mean(), bias=d.mean(), loa=1.96 * d.std(ddof=1), icc=icc_a1(a[ok], b[ok])))
    O = pd.DataFrame(out); O.to_csv(OUT / "cx17_agreement.csv", index=False); pd.set_option("display.width", 250)
    O["group"] = O.metric.str.replace("_r$|_l$", "", regex=True)
    S = O.groupby(["dataset", "scheme", "group", "method"])[["mae", "bias", "loa", "icc"]].mean()
    for v in ["mae", "loa", "icc"]:
        print(f"\n=== {v} (subject x activity means; L/R averaged)\n", S[v].unstack("method")[METHODS].round(2).to_string())


if __name__ == "__main__":
    main()
