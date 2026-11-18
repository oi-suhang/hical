# Part of the HiCal code release. Research-stage name: cx14_main_final_20261020.py (see docs/MODULE_MAP.md).
"""Main comparison with the final method (HiCal-RS + gate) on OpenCap and SUMediPose (walk from video-only 1-s restarted IK).
LOSO over subjects; calibration schemes none / walk x1 / walk+squat / one-each (<= 10 draws); test = the subject's remaining trials.
Methods: raw (OpenCap v0.3 / SUMediPose pipeline) | Carstensen | static-offset (mocap static, common practice) | A | A+unshrunk |
HiCal | HiCal-final | oracle per-trial alignment (Schreuder 2026 style, reference). Metric: per-trial 18-DOF RMSE, mean over trials
within activity, then over activities (per subject), then subjects; paired subject bootstrap."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx14b" if "--v2" in sys.argv else f"{_hp.OUT}/cx14")


def run(name, T, acts, ST):
    subs = sorted({d["s"] for d in T}); rows = []; rng = np.random.default_rng(20261020)
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]
        M = H.Final(train, acts, statics=ST, extra=True) if "--v2" in sys.argv else H.Final(train, acts)
        for sch, Cs in H.schemes(own, acts, rng).items():
            acc = {}
            for C in Cs:
                tests = [d for d in own if all(d is not c for c in C)]
                P = M.predict(C, tests, ST.get(s))
                for m, xs in P.items():
                    for d, x in zip(tests, xs):
                        acc.setdefault((m, d["a"]), []).append(H.rmse(x, d["Y"]))
            for (m, a), v in acc.items():
                rows.append(dict(dataset=name, sub=s, scheme=sch, method=m, act=a, rmse=float(np.mean(v))))
        print(name, s, "done", M.gate, flush=True)
    return pd.DataFrame(rows)


def report(D):
    pd.set_option("display.width", 250)
    S = D.groupby(["dataset", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    order = ["raw", "carstensen", "static-offset", "A", "A+unshrunk", "hical", "hical-final", "hical-final-un", "hical-final+static", "oracle-trial-align"]
    print("\n=== 18-DOF RMSE (deg): mean over activities within subject, then subjects\n",
          S.groupby(["dataset", "scheme"]).mean()[[c for c in order if c in S.columns]].round(3).to_string())
    print("\n=== by activity (one-each)\n", D[D.scheme == "one-each"].pivot_table(index=["dataset", "act"], columns="method", values="rmse")[[c for c in order if c in S.columns]].round(3).to_string())
    print("\nPaired: hical-final vs each comparator (positive = final better)")
    for (ds, sc), g in S.groupby(["dataset", "scheme"]):
        for c in [c for c in order if c in g.columns and c != "hical-final"]:
            d = (g[c] - g["hical-final"]).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {ds:10s} {sc:10s} vs {c:18s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")


def report_v2(D):
    report(D)
    S = D.groupby(["dataset", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    print("\nPaired improvements (positive = left better):")
    for (ds, sc), g in S.groupby(["dataset", "scheme"]):
        for a, b in [("hical-final-un", "hical-final"), ("hical-final+static", "hical-final"), ("hical-final+static", "static-offset"),
                     ("hical-final+static", "carstensen"), ("hical-final-un", "carstensen")]:
            if a in g.columns and b in g.columns and g[a].notna().all():
                d = (g[b] - g[a]).values[:, None]; lo, hi = C1.boot(d)
                print(f"  {ds:10s} {sc:10s} {a:18s} vs {b:14s}: {d.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]  {int((d > 0).sum())}/{len(d)}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--report" in sys.argv:
        report(pd.read_csv(OUT / "cx14_cells.csv")); return
    if "--v2" in sys.argv:
        report_v2(pd.concat([run("OpenCap", H.load_opencap(), H.OC_ACTS, H.statics("OpenCap")),
                             run("SUMediPose", H.load_sumedi(), H.SU_ACTS, H.statics("SUMediPose"))]).pipe(lambda D: (D.to_csv(OUT / "cx14_cells.csv", index=False), D)[1])); return
    D = pd.concat([run("OpenCap", H.load_opencap(), H.OC_ACTS, H.statics("OpenCap")),
                   run("SUMediPose", H.load_sumedi(), H.SU_ACTS, H.statics("SUMediPose"))])
    D.to_csv(OUT / "cx14_cells.csv", index=False); report(D)


if __name__ == "__main__":
    main()
