# Part of the HiCal code release. Research-stage name: cx5_sumedi_20261019.py (see docs/MODULE_MAP.md).
"""Personal offsets (REML variance components, BLUP) and the SUMediPose trial loader, with the original SUMediPose analysis.
SUMediPose, 10 subjects, activities walk(A1, front-facing segments only) / squat(A3) / squat jump(A8), 2 reps each,
camera sets 2cam (C2+C3) and 3cam (C1+C2+C3). 18 OpenCap rotational DOFs; errors wrapped to +-180 deg.
E1 evaluation regimes: raw | Schreuder-style oracle per-trial mean alignment | oracle per-subject constant |
   deployable LOSO: Carstensen (pooled linear + shared intercept), A (nested per activity), A + unshrunk, A + HiCal (cs BLUP).
   Calibration budgets: none, walk x1, walk+squat, one trial per activity (tests on the remaining trial of each activity).
E1 intervals (90%): HiCal calibrated vs fixed global RMSE, HiCal centre.
E2: 2cam vs 3cam.  Frozen transfer: A trained on OpenCap (walking->A1, squats->A3, DJ->A8) applied to SUMediPose."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt
from scipy.stats import norm

sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
from hical.preprocessing.opencap_io import read_mot  # noqa: E402

ROT, ND = C1.ROT, C1.ND
IK = Path(f"{_hp.OUT}/" + ("sumedi_synth/ik" if __import__("os").environ.get("HICAL_SRC") == "synth" else "sumedi/ik")); OUT = Path(f"{_hp.OUT}/cx5")
SUBS = [1, 3, 6, 7, 11, 13, 17, 19, 24, 25]; ACTS = ["walk", "squat", "sqj"]; AI = {a: i for i, a in enumerate(ACTS)}; NA = 3
REPS = ("D1", "D2")
# env SUMEDI_SET=full: every subject with C2+C3 video (S5, S10, S22 have none for A1/A3/A8) and repetitions D1-D3;
# unset = the frozen 10-subject D1-D2 set of the paper.  Missing trials are skipped by the loaders.
FULL = __import__("os").environ.get("SUMEDI_SET") == "full"
if FULL:
    SUBS = [s for s in range(1, 29) if s not in (5, 10, 22)]; REPS = ("D1", "D2", "D3")
ACODE = {"A1": "walk", "A3": "squat", "A8": "sqj"}; BE = "v0.3"


@lru_cache(None)
def mocap_end(s, tr, step=60.0):
    """ end time (s) of the valid mocap reference: the first WCS frame where the median joint-centre step over the 12
    Plug-in-Gait joint centres exceeds `step` mm (a whole-body teleport = reconstruction/labelling fault; clean trials max 51 mm).
    Mocap-only rule, no video used.  Flags S15 A1D1/A8D3 and S28 A8D2/A8D3; none of the frozen 10-subject D1-D2 trials (inf)."""
    import json, zipfile
    s = int(str(s).lstrip("S")); d = json.loads(zipfile.ZipFile(f"{_hp.SUMEDI}/WCS/S{s}.zip").read(f"S{s}{tr}.json")); ids = d[0]["point_ids"]
    X = np.full((max(f["frame_num"] for f in d) + 1, len(ids), 3), np.nan)
    for f in d:
        X[f["frame_num"]] = [p if p is not None else [np.nan] * 3 for p in f["xyz"]]
    J = X[:, [ids.index(n) for n in ("LSJC", "RSJC", "LEJC", "REJC", "LWJC", "RWJC", "LHJC", "RHJC", "LKJC", "RKJC", "LAJC", "RAJC")]]
    with np.errstate(all="ignore"):
        big = np.where(np.nanmedian(np.linalg.norm(np.diff(J, axis=0), axis=2), 1) > step)[0]
    return (big[0] + 1) / 60.0 if len(big) else np.inf


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def front_mask(pr, min_len=60):
    m = np.abs(wrap(pr)) <= 45.0; out = np.zeros_like(m)
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            if j - i >= min_len:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def load(cs):
    T = []
    for s in SUBS:
        for a_ in ("A1", "A3", "A8"):
            for d_ in ("D1", "D2"):
                tr = a_ + d_; fm, fv = IK / f"S{s}/{tr}_mocap.mot", IK / f"S{s}/{tr}_video_{cs}.mot"
                if not (fm.exists() and fv.exists()):
                    continue
                m, v = read_mot(fm), read_mot(fv); t = m["time"]; lo, hi = max(t[0], v["time"][0]), min(t[-1], v["time"][-1])
                k = (t >= lo) & (t <= hi)
                Y = np.stack([m[c][k] for c in ROT], 1); X = np.stack([np.interp(t[k], v["time"], v[c]) for c in ROT], 1)
                X = Y + wrap(X - Y)                                  # unwrap video angles onto the mocap branch
                if a_ == "A1":
                    keep = front_mask(m["pelvis_rotation"][k])
                    if keep.sum() < 60:
                        continue
                    X, Y = X[keep], Y[keep]
                T.append(dict(s=f"S{s}", t=tr, a=ACODE[a_], Y=Y, **{BE: X}, dur=len(Y) / 60.0))
    return T


# ---------------- REML for NA activities ----------------
def unpack(th, kind):
    s2 = np.exp(2 * th[NA:2 * NA])
    if kind == "shared":
        S = np.exp(2 * th[0]) * np.ones((NA, NA))
    else:
        tau = np.exp(th[:NA]); rho = 0.0 if kind == "diag" else -1 / (NA - 1) + (NA / (NA - 1)) / (1 + np.exp(-th[2 * NA]))
        S = np.outer(tau, tau) * (rho + (1 - rho) * np.eye(NA))
    return S, s2


def reml(data, kind):
    allr = np.concatenate([r for _, r in data]); v0 = np.var(allr) + 1e-6
    def nll(th):
        S, s2 = unpack(th, kind); A = np.zeros((NA, NA)); b = np.zeros(NA); ld = 0.0; Vi = []
        for i, r in data:
            Z = np.eye(NA)[i]; V = Z @ S @ Z.T + np.diag(s2[i]); c, l = np.linalg.slogdet(V)
            if c <= 0:
                return 1e10
            Vinv = np.linalg.inv(V); Vi.append(Vinv); ld += l; A += Z.T @ Vinv @ Z; b += Z.T @ Vinv @ r
        sa, la = np.linalg.slogdet(A + 1e-9 * np.eye(NA)); mu = np.linalg.solve(A + 1e-9 * np.eye(NA), b)
        return 0.5 * (ld + la + sum((r - mu[i]) @ Vv @ (r - mu[i]) for (i, r), Vv in zip(data, Vi)))
    th0 = np.r_[np.full(NA, 0.5 * np.log(v0 / 2)), np.full(NA, 0.5 * np.log(v0 / 2))] if kind != "cs" else np.r_[np.full(NA, 0.5 * np.log(v0 / 2)), np.full(NA, 0.5 * np.log(v0 / 2)), 0.0]
    res = minimize(nll, th0, method="L-BFGS-B", options=dict(maxiter=300)); S, s2 = unpack(res.x, kind)
    A = sum(np.eye(NA)[i].T @ np.linalg.inv(np.eye(NA)[i] @ S @ np.eye(NA)[i].T + np.diag(s2[i])) @ np.eye(NA)[i] for i, _ in data)
    b = sum(np.eye(NA)[i].T @ np.linalg.inv(np.eye(NA)[i] @ S @ np.eye(NA)[i].T + np.diag(s2[i])) @ r for i, r in data)
    return S, s2, np.linalg.solve(A + 1e-9 * np.eye(NA), b)


def blup(S, s2, ci, rc):
    if not len(ci):
        return np.zeros(NA), np.diag(S).copy()
    Z = np.eye(NA)[ci]; A = Z @ S @ Z.T + np.diag(s2[ci]); M = S @ Z.T
    return M @ np.linalg.solve(A, rc), np.diag(S - M @ np.linalg.solve(A, M.T))


# ---------------- population terms ----------------
def fit_A(rows):
    return {a: C1.Model([d for d in rows if d["a"] == a], BE) for a in ACTS}


def fit_cars(rows):
    X = np.concatenate([d[BE][::5] for d in rows]); E = np.concatenate([(d[BE] - d["Y"])[::5] for d in rows])
    L = [np.polyfit(X[:, j], E[:, j], 1) for j in range(ND)]; f = lambda X: np.stack([np.polyval(L[j], X[:, j]) for j in range(ND)], 1)
    return {a: f for a in ACTS}


def schemes(own):
    by = {a: sorted([d for d in own if d["a"] == a], key=lambda d: d["t"]) for a in ACTS}
    out = {"none": [[]]}
    out["walk x1"] = [[w] for w in by["walk"]]
    out["walk+squat"] = [[w, q] for w in by["walk"] for q in by["squat"]]
    out["one per activity"] = [[w, q, j] for w in by["walk"] for q in by["squat"] for j in by["sqj"]]
    return out


def rmse(Z, Y):
    return np.sqrt(np.mean((Z - Y) ** 2, 0))


def run(cs, T, A_open):
    subs = sorted({d["s"] for d in T}); acc = defaultdict(lambda: np.zeros(ND)); mae = defaultdict(lambda: np.zeros(ND)); wt = defaultdict(float)
    icov = defaultdict(float); iwid = defaultdict(float); iw = defaultdict(float); info = []
    for s in subs:
        train = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; tsubs = sorted({d["s"] for d in train})
        bases = {}
        for bname, fit in (("CARS", fit_cars), ("A", fit_A)):
            g = fit(train); R = {}
            for s2 in tsubs:
                gi = fit([d for d in train if d["s"] != s2])
                for d in train:
                    if d["s"] == s2:
                        R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
            VC = {k: [reml([(np.array([AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs], k)
                      for j in range(ND)] for k in (("shared",) if bname == "CARS" else ("shared", "cs"))}
            mu = np.zeros((NA, ND)) if bname == "CARS" else np.stack([VC["cs"][j][2] for j in range(ND)], 1)
            s2w = np.zeros((NA, ND)); n = np.zeros(NA)
            for d in train:
                r = R[d["t"], d["s"]]; s2w[AI[d["a"]]] += ((r - r.mean(0)) ** 2).sum(0); n[AI[d["a"]]] += len(r) - 1
            s2w /= np.maximum(n, 1)[:, None]
            grms = np.sqrt(np.mean(np.concatenate([(R[d["t"], d["s"]] - mu[AI[d["a"]]]) ** 2 for d in train]), 0))
            bases[bname] = (g, VC, mu, s2w, grms); bases[bname + "_R"] = R
            if bname == "A":
                for j in range(ND):
                    S_, s2_, _ = VC["cs"][j]; info.append(dict(cs=cs, outer=s, coord=ROT[j], rho=S_[0, 1] / np.sqrt(S_[0, 0] * S_[1, 1] + 1e-12),
                                                              **{f"tau_{a}": np.sqrt(S_[i, i]) for i, a in enumerate(ACTS)}, **{f"sig_{a}": np.sqrt(s2_[i]) for i, a in enumerate(ACTS)}))
        # ---------- k90 calibration: training subjects' cross-fitted residuals, same calibration schemes ----------
        gA, VCA, muA, s2wA, grmsA = bases["A"]; RA = bases["A_R"]; kcal = {}
        for sch in ("none", "walk x1", "walk+squat", "one per activity"):
            vals, wts = [], []
            for s2 in tsubs:
                own2 = [d for d in train if d["s"] == s2]
                for C in schemes(own2)[sch]:
                    names = {c["t"] for c in C}; ci = np.array([AI[c["a"]] for c in C], int)
                    rC = np.stack([RA[c["t"], s2].mean(0) - muA[AI[c["a"]]] for c in C]) if len(C) else np.zeros((0, ND))
                    out = [blup(VCA["cs"][j][0], VCA["cs"][j][1], ci, rC[:, j]) for j in range(ND)]
                    Bh = np.stack([o[0] for o in out], 1); PV = np.stack([o[1] for o in out], 1)
                    for d in own2:
                        if d["t"] in names:
                            continue
                        a = AI[d["a"]]; e = RA[d["t"], s2] - muA[a] - Bh[a]
                        V = PV[a] + np.array([VCA["cs"][j][1][a] for j in range(ND)]) + s2wA[a]
                        z = (np.abs(e) / np.sqrt(V)).ravel(); vals.append(z); wts.append(np.full(len(z), 1.0 / len(z) / len(schemes(own2)[sch])))
            v = np.concatenate(vals); w = np.concatenate(wts); o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum(); kcal[sch] = float(v[o][np.searchsorted(cw, 0.9)])
        info.append(dict(cs=cs, outer=s, coord="__k90__", **{f"k_{k}": v for k, v in kcal.items()}))
        # ---------- outer evaluation ----------
        Gx = {b: {d["t"]: bases[b][0][d["a"]](d[BE]) for d in own} for b in ("CARS", "A")}
        Gopen = {d["t"]: A_open[d["a"]](d[BE]) for d in own} if A_open else None
        for sch, Cs in schemes(own).items():
            for C in Cs:
                names = {c["t"] for c in C}; te = [d for d in own if d["t"] not in names]; ci = np.array([AI[c["a"]] for c in C], int)
                w = 1.0 / len(Cs)
                pred = {}
                for b in ("CARS", "A"):
                    g, VC, mu, s2w, grms = bases[b]
                    rC = np.stack([np.mean(c[BE] - Gx[b][c["t"]] - c["Y"], 0) - mu[AI[c["a"]]] for c in C]) if len(C) else np.zeros((0, ND))
                    for kind in VC:
                        Bh = np.stack([blup(VC[kind][j][0], VC[kind][j][1], ci, rC[:, j])[0] for j in range(ND)], 1)
                        pred[(b, kind)] = (Bh, mu, g)
                    pred[(b, "unshrunk")] = (np.tile(rC.mean(0) if len(C) else np.zeros(ND), (NA, 1)), mu, g)
                    pred[(b, "none")] = (np.zeros((NA, ND)), mu, g)
                PV = np.stack([blup(bases["A"][1]["cs"][j][0], bases["A"][1]["cs"][j][1], ci, np.zeros(len(ci)))[1] for j in range(ND)], 1)
                for d in te:
                    a = AI[d["a"]]; X, Y = d[BE], d["Y"]
                    P = {"raw": X, "oracle per-trial (Schreuder)": X - np.mean(X - Y, 0),
                         "oracle per-subject": X - np.mean(np.concatenate([o[BE] - o["Y"] for o in own]), 0)}
                    for (b, kind), (Bh, mu, g) in pred.items():
                        P[f"{b} + {kind}"] = X - Gx[b][d["t"]] - mu[a] - Bh[a]
                    if Gopen is not None:
                        P["A frozen from OpenCap"] = X - Gopen[d["t"]]
                    for cond, Z in P.items():
                        kk = (cs, sch, cond, s, d["a"]); acc[kk] += w * rmse(Z, Y); mae[kk] += w * np.mean(np.abs(Z - Y), 0); wt[kk] += w
                    # intervals (HiCal centre): gaussian conditional and global
                    e = P["A + cs"] - Y; V = PV[a] + np.array([bases["A"][1]["cs"][j][1][a] for j in range(ND)]) + bases["A"][3][a]
                    for mth, h in (("HiCal gauss", norm.ppf(0.95) * np.sqrt(V)), ("HiCal calibrated", kcal[sch] * np.sqrt(V)), ("global RMSE", norm.ppf(0.95) * bases["A"][4])):
                        kk = (cs, sch, mth, s, d["a"]); icov[kk] += w * float((np.abs(e) <= h).mean()); iwid[kk] += w * float((2 * h).mean()); iw[kk] += w
        print(cs, s, "done", flush=True)
    A = pd.DataFrame([dict(cs=k[0], scheme=k[1], cond=k[2], sub=k[3], act=k[4], w=wt[k], rmse=float((acc[k] / wt[k]).mean()),
                           mae=float((mae[k] / wt[k]).mean()), **{c: v for c, v in zip(ROT, acc[k] / wt[k])}) for k in acc])
    I = pd.DataFrame([dict(cs=k[0], scheme=k[1], method=k[2], sub=k[3], act=k[4], w=iw[k], cov=icov[k] / iw[k], wid=iwid[k] / iw[k]) for k in iw])
    return A, I, pd.DataFrame(info)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # A trained on all OpenCap subjects (frozen transfer)
    TO = C1.load(); amap = {"walk": "walking", "squat": "squat", "sqj": "DJ"}
    A_open = {a: C1.Model([d for d in TO if d["a"] == oa], "v0.3") for a, oa in amap.items()}
    As, Is, Fs = [], [], []
    for cs in ("2cam", "3cam"):
        T = load(cs); print(cs, "trials", len(T), {a: sum(d["a"] == a for d in T) for a in ACTS}, "walk seconds kept", round(sum(d["dur"] for d in T if d["a"] == "walk"), 1), flush=True)
        A, I, F = run(cs, T, A_open); As.append(A); Is.append(I); Fs.append(F)
    A = pd.concat(As); I = pd.concat(Is); F = pd.concat(Fs)
    A.to_csv(OUT / "cx5_acc.csv", index=False); I.to_csv(OUT / "cx5_int.csv", index=False); F.to_csv(OUT / "cx5_info.csv", index=False)
    summarize(A, I, F)


def summarize(A, I, F):
    def paper(g, col):
        return np.mean([np.average(g[g.act == a][col], weights=g[g.act == a].w) for a in ACTS if (g.act == a).any()])
    P = A.groupby(["cs", "scheme", "cond"]).apply(lambda g: pd.Series({"rmse": paper(g, "rmse"), "mae": paper(g, "mae")}))
    order = ["raw", "CARS + none", "CARS + shared", "A + none", "A frozen from OpenCap", "A + unshrunk", "A + shared", "A + cs", "oracle per-subject", "oracle per-trial (Schreuder)"]
    for m in ("rmse", "mae"):
        print(f"\n=== {m.upper()} (activity-equal, 18 DOF)\n", P[m].unstack("cond")[[c for c in order if c in P[m].unstack('cond').columns]].round(2).to_string())
    S = A.groupby(["cs", "scheme", "cond", "sub", "act"]).rmse.mean().groupby(["cs", "scheme", "cond", "sub"]).mean()
    print("\nPaired subject-level differences (positive = second better), bootstrap 95% CI:")
    for (cs, sch), g in S.groupby(["cs", "scheme"]):
        for a_, b_ in (("raw", "A + cs"), ("CARS + shared", "A + cs"), ("A + unshrunk", "A + cs"), ("A + shared", "A + cs"), ("A + cs", "oracle per-trial (Schreuder)"), ("raw", "A frozen from OpenCap")):
            d = (g.xs(a_, level="cond") - g.xs(b_, level="cond")).values[:, None]; lo, hi = C1.boot(d)
            print(f"  {cs} {sch:16s} {a_:>28s} -> {b_:<28s}: {d.mean():+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]  {int((d > 0).sum())}/{len(d)}")
    g3 = S.xs("raw", level="cond").unstack("cs"); d = (g3["2cam"] - g3["3cam"]).groupby("sub").mean().values[:, None]; lo, hi = C1.boot(d)
    print(f"\nE2 raw 2cam - 3cam: {d.mean():+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]")
    print("\nPer-activity raw / A+cs / oracle per-trial RMSE:\n", A[A.cond.isin(["raw", "A + cs", "oracle per-trial (Schreuder)"]) & (A.scheme == "one per activity")]
          .groupby(["cs", "cond", "act"]).rmse.mean().unstack().round(2).to_string())
    Sm = A.groupby(["cs", "scheme", "cond", "sub", "act"]).rmse.mean().groupby(["cs", "scheme", "cond", "act"]).median().unstack("act")
    print("\nRobust: median over subjects of RMSE per activity (selected conditions):\n", Sm.loc[(slice(None), slice(None), ["raw", "CARS + shared", "A + unshrunk", "A + cs", "oracle per-trial (Schreuder)"]), :].round(2).to_string())
    Si = I.groupby(["cs", "scheme", "method", "sub", "act"])[["cov", "wid"]].mean().groupby(["cs", "scheme", "method", "sub"]).mean()
    print("\nIntervals 90% (subject mean coverage / worst / width):\n", Si.groupby(["cs", "scheme", "method"]).agg(cov=("cov", "mean"), worst=("cov", "min"), wid=("wid", "mean")).round(3).to_string())
    kk = F[F.coord == "__k90__"]
    if len(kk):
        print("\nk90 calibrated (median over folds):", kk.groupby("cs")[[c for c in kk.columns if c.startswith("k_")]].median().round(2).to_dict("index"), " gaussian 1.64")
    F = F[F.coord != "__k90__"]
    print("\nrho median by cs:", F.groupby("cs").rho.median().round(2).to_dict(), "tau/sig medians:\n", F.groupby("cs")[[c for c in F.columns if c.startswith(("tau_", "sig_"))]].median().round(2).to_string())


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summarize(pd.read_csv(OUT / "cx5_acc.csv"), pd.read_csv(OUT / "cx5_int.csv"), pd.read_csv(OUT / "cx5_info.csv"))
    else:
        main()
