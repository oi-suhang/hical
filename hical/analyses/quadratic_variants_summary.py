# Part of the HiCal code release. Research-stage name: cx21q_analyze_20261022.py (see docs/MODULE_MAP.md).
"""Summarise CX21Q: RMSE by centre/stage/scheme (paired vs Q), and athlete metrics (one-each, stacked) per-trial MAE."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402

def b(d):
    d = np.asarray(d)[:, None]; lo, hi = C1.boot(d); return f"{d.mean():+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] {int((d > 0).sum())}/{len(d)}"

cfg = sys.argv[1]; D = pd.read_csv(f"{_hp.OUT}/final/{cfg}/quad_comparators.csv")
for (sc, st), g in D.groupby(["scheme", "stage"]):
    S = g.groupby(["sub", "act", "method"]).rmse.mean().groupby(["sub", "method"]).mean().unstack()
    print(f"\n== {cfg} {sc} {st}: " + ", ".join(f"{m} {S[m].mean():.3f}" for m in S.columns))
    for m in S.columns:
        if m != "Q":
            print(f"   Q better than {m:12s}: {b(S[m] - S['Q'])}")
M = pd.read_csv(f"{_hp.OUT}/final/{cfg}/quad_comparators_metrics.csv")
ref = M[M.method == "mocap"].groupby(["sub", "act", "t"]).first()
grp = {"peak_knee": ["peak_knee_r", "peak_knee_l"], "knee_rom": ["knee_rom_r", "knee_rom_l"], "peak_hip": ["peak_hip_r", "peak_hip_l"], "peak_dorsi": ["peak_dorsi_r", "peak_dorsi_l"], "knee_asym": ["knee_asym"]}
out = {}
for m, g in M[M.method != "mocap"].groupby("method"):
    g = g.set_index(["sub", "act", "t"])
    for k, cs in grp.items():
        e = (g[cs] - ref.reindex(g.index)[cs].values).abs().mean(1).groupby(level=["sub", "act", "t"]).mean()
        out[(m, k)] = e.groupby(level=["sub", "act"]).mean().groupby(level="sub").mean()
T = pd.DataFrame({k: v.mean() for k, v in out.items()}, index=[0]).T[0].unstack(); print(f"\n== {cfg} athlete metrics per-trial MAE (one-each, stacked)\n", T.round(3).to_string())
for k in grp:
    print(f"  {k}: Q-sym vs Q {b(out[('Q', k)] - out[('Q-sym', k)])}; Q-sym vs hical-final(=Final-L) {b(out[('hical-final', k)] - out[('Q-sym', k)])}; Q vs Final-L {b(out[('hical-final', k)] - out[('Q', k)])}; Q@wL vs Final-L {b(out[('hical-final', k)] - out[('Q@wL', k)])}")
