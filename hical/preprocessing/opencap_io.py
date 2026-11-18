# Part of the HiCal code release. Research-stage name: f1_analysis_20261016.py (see docs/MODULE_MAP.md).
"""OpenCap LabValidation input/output and statistics helpers (read_mot, dataset location, participant bootstrap, max-T test)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
SRC = Path(f"{_hp.OUT}/pose2sim/opencap_ik_bias_correction_20261010")
DATA = Path(f"{_hp.OPENCAP}")
OUT = Path(f"{_hp.OUT}/f1"); OUT.mkdir(parents=True, exist_ok=True)
FAM = {"walking": r"walking\d+$", "walkingTS": r"walkingTS", "squats": r"squats", "STS": r"STS", "DJ": r"DJ\d+$", "DJAsym": r"DJAsym"}
MID = ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "lumbar_extension", "lumbar_bending", "lumbar_rotation"]
SIDED = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle", "arm_flex", "arm_add", "arm_rot", "elbow_flex"]
CS = MID + [f"{c}_{s}" for c in SIDED for s in ("r", "l")]
CELLS = {"RL": "RL.mot", "RV": "REAL.mot", "PL": "PL.mot", "PV": "IDEAL.mot", "PVM": "PVM.mot"}
G0C = ["arm_rot", "subtalar_angle", "pelvis_tilt", "lumbar_extension", "elbow_flex", "arm_add", "knee_angle"]


def read_mot(p):
    L = open(p).read().splitlines(); h = next(i for i, l in enumerate(L) if l.strip().lower() == "endheader")
    cols = L[h + 1].split(); D = np.array([[float(v) for v in l.split()] for l in L[h + 2:] if l.strip()])
    return {c: D[:, i] for i, c in enumerate(cols)}


def err(est, ref):
    lo, hi = max(est["time"][0], ref["time"][0]), min(est["time"][-1], ref["time"][-1])
    m = (ref["time"] >= lo) & (ref["time"] <= hi)
    return {c: np.interp(ref["time"][m], est["time"], est[c]) - ref[c][m] for c in CS}


def base(c):
    return re.sub(r"_(r|l)$", "", c)


def collect():
    rows, g0 = [], []
    for sdir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        s = sdir.name
        for tdir in sorted(sdir.iterdir()):
            t = tdir.name; fam = next((f for f, rx in FAM.items() if re.match(rx, t)), None)
            if fam is None or not all((tdir / f).exists() for f in CELLS.values()):
                continue
            ref = read_mot(DATA / s / "OpenSimData" / "Mocap" / "IK" / f"{t}.mot")
            for cell, f in CELLS.items():
                e = err(read_mot(tdir / f), ref)
                for c in CS:
                    rows.append(dict(sub=s, trial=t, fam=fam, cell=cell, coord=c, bias=e[c].mean(), dyn=e[c].std()))
            rel = DATA / s / "OpenSimData" / "Video" / "HRNet" / "2-cameras" / "IK" / f"{t}.mot"
            if rel.exists():
                d = err(read_mot(tdir / "RL.mot"), read_mot(rel))
                for c in CS:
                    g0.append(dict(sub=s, trial=t, fam=fam, coord=c, rmse=float(np.sqrt(np.mean(d[c] ** 2)))))
    return pd.DataFrame(rows), pd.DataFrame(g0)


def to_subject(df, val):
    return df.groupby(["sub", "fam", "coord"])[val].mean().groupby(["sub", "coord"]).mean().unstack()


def maxT(X):
    n = X.shape[0]; t = lambda Y: Y.mean(0) / (Y.std(0, ddof=1) / np.sqrt(n))
    t0 = t(X); mx = np.array([np.abs(t(X * np.array(sg)[:, None])).max() for sg in itertools.product((1, -1), repeat=n)])
    return t0, np.array([(mx >= abs(v) - 1e-12).mean() for v in t0])


def boot(X, B=10000):
    rng = np.random.default_rng(0); idx = rng.integers(0, X.shape[0], (B, X.shape[0]))
    m = X[idx].mean(1); return np.percentile(m, 2.5, 0), np.percentile(m, 97.5, 0)


def main():
    R, G = collect(); R.to_csv(OUT / "f1_rows.csv", index=False); G.to_csv(OUT / "f1_g0.csv", index=False)
    print("trials:", R.groupby("sub").trial.nunique().to_dict())
    # G0
    g = to_subject(G, "rmse").T; g["b"] = g.index.map(base); gb = g.groupby("b").mean().median(1)
    ok14 = (gb <= 1).sum(); okc = all(gb[c] <= 1 for c in G0C)
    print("\nG0 RL vs released IK, subject-median RMSE (deg):\n", gb.round(2).sort_values().to_string())
    print(f"G0: {ok14}/16 <=1 deg; required coords all pass: {okc} -> {'PASS' if ok14 >= 14 and okc else 'FAIL'}")
    # fingerprints per trial
    P = R.pivot_table(index=["sub", "trial", "fam", "coord"], columns="cell", values=["bias", "dyn"])
    F = {}
    for v in ("bias", "dyn"):
        b = P[v]
        F[v] = pd.DataFrame({"S_obs": .5 * ((b.RL - b.PL) + (b.RV - b.PV)), "S_ver": .5 * ((b.RL - b.RV) + (b.PL - b.PV)),
                             "S_int": (b.RL - b.PL) - (b.RV - b.PV), "B_ideal": .5 * (b.PL + b.PV), "M_ik": b.PVM - b.PV,
                             "b_RL": b.RL, "b_RV": b.RV})
    b = F["bias"]; ident = b.B_ideal + b.S_obs + .5 * b.S_ver + .25 * b.S_int - b.b_RL
    print(f"\nidentity self-check max |resid| = {ident.abs().max():.2e}")
    res = []
    for v in ("bias", "dyn"):
        for k in ("S_obs", "S_ver", "B_ideal", "M_ik", "S_int", "b_RL", "b_RV"):
            S = to_subject(F[v][k].rename("x").reset_index(), "x")[CS]
            X = S.values; t0, p = maxT(X) if v == "bias" else (X.mean(0) * np.nan, X.mean(0) * np.nan); lo, hi = boot(X)
            for j, c in enumerate(CS):
                res.append(dict(target=v, term=k, coord=c, mean=X[:, j].mean(), lo=lo[j], hi=hi[j], t=t0[j], p_maxT=p[j]))
    T = pd.DataFrame(res); T.to_csv(OUT / "f1_terms.csv", index=False)
    W = T[T.target == "bias"].pivot(index="coord", columns="term", values="mean").loc[CS]
    Pm = T[T.target == "bias"].pivot(index="coord", columns="term", values="p_maxT").loc[CS]
    pd.set_option("display.width", 200)
    print("\nsubject-mean signed terms (deg), bias target:\n", W[["b_RL", "b_RV", "S_obs", "S_ver", "B_ideal", "S_int", "M_ik"]].round(2).to_string())
    print("\nmax-T p:\n", Pm[["S_obs", "S_ver", "B_ideal", "S_int", "M_ik"]].round(3).to_string())
    sig = lambda c, k: abs(W.loc[c, k]) >= 2 and Pm.loc[c, k] < 0.05
    side = lambda c: [c] if c in MID else [f"{c}_r", f"{c}_l"]
    print("\nG2 predictions (per side):")
    for c in ("arm_rot", "subtalar_angle"):
        print(f"  1 {c} version-sensitive:", {x: sig(x, "S_ver") for x in side(c)})
    print("  2 pelvis/lumbar split version-sensitive & opposite sign:", sig("pelvis_tilt", "S_ver") and sig("lumbar_extension", "S_ver")
          and np.sign(W.loc["pelvis_tilt", "S_ver"]) != np.sign(W.loc["lumbar_extension", "S_ver"]),
          f"(S_ver pelvis_tilt {W.loc['pelvis_tilt','S_ver']:.2f}, lumbar_ext {W.loc['lumbar_extension','S_ver']:.2f})")
    for c in ("elbow_flex", "arm_add"):
        print(f"  3 {c} mixed-residual dominated:", {x: sig(x, "B_ideal") and abs(W.loc[x, "B_ideal"]) > max(abs(W.loc[x, "S_ver"]), abs(W.loc[x, "S_obs"])) for x in side(c)})
    print("  4 knee control all |mean|<2:", {x: bool((W.loc[x, ["S_obs", "S_ver", "B_ideal", "S_int"]].abs() < 2).all()) for x in side("knee_angle")})
    print("\nsecondary M_ik >= 2 deg:", W.index[W.M_ik.abs() >= 2].tolist())
    D = T[T.target == "dyn"].pivot(index="coord", columns="term", values="mean").loc[CS]
    print("\ndynamic-RMSE contrasts (descriptive, deg):\n", D[["b_RL", "b_RV", "S_obs", "S_ver", "B_ideal", "S_int", "M_ik"]].round(2).to_string())


if __name__ == "__main__":
    main()
