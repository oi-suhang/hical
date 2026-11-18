# Part of the HiCal code release. Research-stage name: fig_final_20261020.py (see docs/MODULE_MAP.md).
"""All tables + figures from the unified final run (outputs/final/<config>/*.csv). Output: docs/paper_figs/final/ (png + tables.md)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402

# env PAPER_SU=full: SUMediPose from the 25-participant run (outputs/final_sumedi_full_20261104), everything else unchanged
SU25 = __import__("os").environ.get("PAPER_SU") == "full"
O = Path(f"{_hp.OUT}/final"); F = Path(f"{_hp.OUT}/paper/paper_figs/final" + ("_su25" if SU25 else "")); F.mkdir(parents=True, exist_ok=True)


def src(c):
    return Path(f"{_hp.OUT}/final_sumedi_full_20261104") / c if SU25 and c in ("sumedi", "sumedi_3cam") else O / c
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
COL = {"raw": "#9a9a9a", "carstensen": "#D85A30", "pooled-shared-ri": "#993C1D", "stratified-quantile": "#639922", "pooled-quantile": "#D85A30", "static-offset": "#BA7517", "A": "#888780", "hical": "#7F77DD", "hical-final": "#1D9E75", "hical-final-q": "#0F6E56", "final-L": "#85B7EB", "ridge-quad+stack": "#BA7517", "final": "#185FA5",
       "hical-interval": "#185FA5", "conformal-by-scheme": "#D85A30"}
NAME = {"raw": "Raw", "carstensen": "Pooled lin.+unshrunk offset", "pooled-shared-ri": "Pooled lin.+shared RI (Carstensen-type)", "slope-noshrink": "Slope, no shrink", "static-offset": "Static offset", "A": "Population", "A+unshrunk": "Unshrunk const.", "hical": "HiCal (offset)",
        "hical-diag": "Indep. shrink", "slope-nogate": "Slope, no gate", "hical-final": "HiCal-final", "final": "Final (+stacking)", "oracle-trial-align": "Constant-offset oracle", "gru-pop": "GRU population", "gru-ft": "GRU personal fine-tune", "final+nn": "Final + personal NN",
        "hical-final-q": "HiCal-final-Q", "final-L": "Final-L (no quadratic)", "final-L+nn": "Final-L + personal NN", "ens(final)": "0.5 Final + 0.5 GRU-ft",
        "ens(final+nn)": "0.5 (Final+NN) + 0.5 GRU-ft", "ens(final-L)": "0.5 Final-L + 0.5 GRU-ft", "ens(final-L+nn)": "0.5 (Final-L+NN) + 0.5 GRU-ft", "gru-pair": "Two GRU-ft (seed pair) average",
        "ridge-quad": "Plain personal quadratic ridge", "ridge-quad+stack": "Plain quad. ridge (+stacking)"}
CFGS = {"opencap": "OpenCap", "sumedi": "SUMediPose", "opencap_v01": "OpenCap v0.1", "sumedi_3cam": "SUMediPose 3-cam"}
SCH = ["none", "walk x1", "walk+squat", "one-each"]; md = []


def load(name):
    return pd.concat([pd.read_csv(src(c) / f"{name}.csv") for c in CFGS if (src(c) / f"{name}.csv").exists()])


def subj(D):
    return D.groupby(["config", "scheme", "method", "sub"]).rmse.mean().unstack("method")


def boot(d):
    d = np.asarray(d, float)[:, None]; lo, hi = C1.boot(d); return f"{d.mean():+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] {int((d > 0).sum())}/{len(d)}"


def table_main():
    S = subj(load("cells")); cols = ["raw", "carstensen", "pooled-shared-ri", "static-offset", "A", "hical", "hical-final", "hical-final-q", "final-L", "ridge-quad+stack", "final", "oracle-trial-align"]
    md.append("## Table 1. 18-DOF RMSE (deg), mean of subject means; paired gain of Final vs comparator [95% CI] n better\n")
    for cfg in CFGS:
        if cfg not in S.index.get_level_values(0):
            continue
        md.append(f"\n### {CFGS[cfg]}\n\n| scheme | " + " | ".join(NAME[c] for c in cols if c in S.columns) + " |\n|" + "---|" * (1 + sum(c in S.columns for c in cols)))
        for sc in SCH:
            g = S.loc[(cfg, sc)]
            md.append(f"| {sc} | " + " | ".join(f"{g[c].mean():.2f}" for c in cols if c in g.columns) + " |")
        md.append("\nPaired Final vs: ")
        for sc in SCH:
            g = S.loc[(cfg, sc)]
            md.append(f"- {sc}: " + "; ".join(f"{NAME[c]} {boot(g[c] - g['final'])}" for c in ["raw", "carstensen", "pooled-shared-ri", "static-offset", "hical", "hical-final", "hical-final-q", "final-L", "ridge-quad+stack", "oracle-trial-align"] if c in g.columns and g[c].notna().all()))


def fig_paired():
    S = subj(load("cells")); ms = ["raw", "carstensen", "hical", "hical-final", "final-L", "final"]; sch = ["walk x1", "walk+squat", "one-each"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), sharey="row")
    for r, cfg in enumerate(["opencap", "sumedi"]):
        for c, sc in enumerate(sch):
            a = ax[r, c]; g = S.loc[(cfg, sc)][ms]
            for _, row in g.iterrows():
                a.plot(range(len(ms)), row.values, color="#c8c8c8", lw=0.6, zorder=1)
            for i, m in enumerate(ms):
                a.scatter([i] * len(g), g[m], s=10, color=COL[m], zorder=2); a.hlines(g[m].mean(), i - 0.3, i + 0.3, color=COL[m], lw=2.2, zorder=3)
            a.set_xticks(range(len(ms))); a.set_xticklabels(["Raw", "Pooled\nlin.", "HiCal", "HiCal-\nfinal", "Final-L", "Final"], fontsize=7.5); a.set_title(f"{CFGS[cfg]} - calibration: {sc}", fontsize=8.5)
            if c == 0:
                a.set_ylabel("18-DOF RMSE (deg)")
    fig.suptitle("Per-subject errors, LOSO (grey lines join a subject; bars = mean)", fontsize=9); fig.tight_layout(); fig.savefig(F / "fig2_main_paired.png"); plt.close(fig)


def fig_ablation():
    S = subj(load("cells")); L = ["raw", "A", "A+unshrunk", "hical-diag", "hical", "slope-nogate", "hical-final", "hical-final-q", "final"]
    names = ["Raw", "+Population", "+Personal\noffset", "+Shrinkage", "+Cross-act.\ncorrelation", "+Pose\nslope", "+Data\ngate", "+Quadratic\n(ridge)", "+Scheme\nstacking"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); md.append("\n## Table 2. Ablation (mean deg; step gain paired)\n")
    for cfg_ in ["opencap", "sumedi"]:
        for sc_ in ["walk x1", "walk+squat", "one-each"]:
            g_ = S.loc[(cfg_, sc_)]
            md.append(f"- shrinkage of the personal slope alone ({CFGS[cfg_]} {sc_}; both without gate): no-shrink {g_['slope-noshrink'].mean():.3f} vs EB-shrunk {g_['slope-nogate'].mean():.3f}, "
                      f"gain {boot(g_['slope-noshrink'] - g_['slope-nogate'])}")
    for a, cfg in zip(ax, ["opencap", "sumedi"]):
        for sc, mk in [("walk x1", "o"), ("walk+squat", "s"), ("one-each", "^")]:
            g = S.loc[(cfg, sc)][L]; a.errorbar(range(len(L)), g.mean().values, yerr=(g.std() / np.sqrt(len(g))).values, marker=mk, ms=4, lw=1.2, capsize=2, label=f"calibration: {sc}")
            md.append(f"- {CFGS[cfg]} {sc}: " + " | ".join(f"{NAME[b]} {g[b].mean():.2f} ({boot(g[x] - g[b])})" for x, b in zip(L[:-1], L[1:])))
        a.set_xticks(range(len(L))); a.set_xticklabels(names, fontsize=6.5, rotation=35, ha="right"); a.set_title(CFGS[cfg]); a.set_ylabel("18-DOF RMSE (deg)")
    ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(F / "fig3_ablation.png"); plt.close(fig)


def fig_design():
    D = load("design"); budgets = {"opencap": [3, 6, 15, 30], "sumedi": [10, 30, 45]}
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2)); md.append("\n## Table 3. Calibration protocol under a time budget (fixed held-out trials)\n")
    for a, cfg in zip(ax, ["opencap", "sumedi"]):
        g = D[D.config == cfg]; rows = []
        for B in budgets[cfg]:
            r = []
            for s, gs in g.groupby("sub"):
                gb = gs[gs.cost <= B]
                if len(gb):
                    o = gb.loc[gb.score.idxmin()]; r.append((o.rmse_final, gb.rmse_final.mean(), gb.rmse_final.min(), o.design))
            r = pd.DataFrame(r, columns=["opt", "random", "best", "design"]); rows.append((B, r.opt.mean(), r.random.mean(), r.best.mean(), r.design.value_counts().index[0], boot(r.random - r.opt)))
        R = pd.DataFrame(rows, columns=["B", "opt", "random", "best", "design", "gain"])
        a.plot(R.B, R.opt, "-o", color=COL["final"], label="A-optimal protocol"); a.plot(R.B, R.random, "-s", color=COL["raw"], label="random protocol, same budget"); a.plot(R.B, R.best, ":", color="#555", label="post-hoc best")
        a.set_xlabel("calibration time budget (s)"); a.set_ylabel("RMSE (deg)"); a.set_title(CFGS[cfg])
        for _, x in R.iterrows():
            md.append(f"- {CFGS[cfg]} <= {x.B:.0f}s: optimal {x.opt:.2f} (typical design {x.design}) vs random {x.random:.2f}, best {x.best:.2f}; gain {x.gain}")
    ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(F / "fig4_protocol_budget.png"); plt.close(fig)


def fig_intervals():
    D = load("intervals"); D = D[D.config.isin(["opencap", "sumedi"])]
    S = D.groupby(["config", "scheme", "method", "level", "sub"])[["cov", "wid", "score"]].mean().reset_index(); md.append("\n## Table 4. 90% intervals around the final centre\n")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True); jit = np.random.default_rng(0)
    for a, cfg in zip(ax, ["opencap", "sumedi"]):
        for i, sc in enumerate(["none", "walk x1", "one-each"]):
            for dx, m in [(-0.15, "conformal-by-scheme"), (0.15, "hical-interval")]:
                v = S[(S.config == cfg) & (S.scheme == sc) & (S.method == m) & (S.level == 0.9)]
                a.scatter(i + dx + jit.uniform(-0.04, 0.04, len(v)), v["cov"], s=12, color=COL[m], label=(("split conformal by scheme" if m.startswith("conf") else "HiCal interval") if i == 0 else None))
                md.append(f"- {CFGS[cfg]} {sc} {m}: coverage {v['cov'].mean():.3f}, worst {v['cov'].min():.3f}, <0.85 {int((v['cov'] < 0.85).sum())}, width {v['wid'].mean():.1f}, score {v['score'].mean():.2f}")
            h = S[(S.config == cfg) & (S.scheme == sc) & (S.level == 0.9)].pivot(index="sub", columns="method", values="score")
            md.append(f"  - score gain HiCal vs conformal: {boot(h['conformal-by-scheme'] - h['hical-interval'])}")
        a.axhline(0.9, color="#555", lw=0.8, ls="--"); a.axhline(0.85, color="#bbb", lw=0.6, ls=":"); a.set_xticks(range(3)); a.set_xticklabels(["no calibration", "walk x1", "one per activity"]); a.set_title(f"{CFGS[cfg]}: per-subject coverage, 90%")
    ax[0].set_ylabel("coverage"); ax[1].legend(fontsize=7, frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(F / "fig5_interval_coverage.png"); plt.close(fig)


def fig_metrics():
    D = load("metrics"); D = D[D.scheme == "one-each"]; G = D.groupby(["config", "act", "sub", "method"])[["peak_hip_r", "peak_hip_l"]].mean()
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for a, m in zip(ax, ["raw", "carstensen", "final"]):
        ref = G.xs("mocap", level="method"); est = G.xs(m, level="method").reindex(ref.index)
        x = np.r_[ref.peak_hip_r, ref.peak_hip_l]; y = np.r_[est.peak_hip_r, est.peak_hip_l]; dd = y - x; ok = np.isfinite(dd); b, sd = dd[ok].mean(), dd[ok].std(ddof=1)
        a.scatter((x + y) / 2, dd, s=8, color=COL[m]); [a.axhline(v, color=COL[m], ls=ls, lw=lw) for v, ls, lw in [(b, "-", 1.2), (b + 1.96 * sd, "--", 0.8), (b - 1.96 * sd, "--", 0.8)]]
        a.set_title(f"{NAME[m]}\nbias {b:+.1f}, LoA +/-{1.96 * sd:.1f} deg", fontsize=8); a.set_xlabel("mean of methods (deg)")
    ax[0].set_ylabel("video - mocap, peak hip flexion (deg)"); fig.tight_layout(); fig.savefig(F / "fig6_bland_altman_peak_hip.png"); plt.close(fig)
    M = load("metrics"); mc = [c for c in M.columns if c.startswith(("peak_", "knee_"))]; G = M.groupby(["config", "scheme", "act", "sub", "method"])[mc].mean()
    md.append("\n## Table 5. Athlete metrics, MAE deg (subject x activity means; L/R averaged)\n")
    for (cfg, sc), g in G.groupby(["config", "scheme"]):
        if sc not in ("walk x1", "one-each"):
            continue
        ref = g.xs("mocap", level="method"); line = []
        for grp in ["peak_knee", "knee_rom", "peak_hip", "peak_dorsi", "knee_asym"]:
            cs = [c for c in mc if c.startswith(grp)]
            line.append(f"{grp}: " + ", ".join(f"{NAME[m]} {np.nanmean(np.abs(g.xs(m, level='method').reindex(ref.index)[cs].values - ref[cs].values)):.2f}" for m in ["raw", "carstensen", "hical-final", "final"]))
        md.append(f"- {CFGS[cfg]} {sc}: " + " | ".join(line))


def table_unseen():
    D = load("unseen")
    md.append("\n## Table 6. RMSE on one target activity by calibration condition (subject means; descriptive, development data). Conditions: none; "
              "walk only; others = all other activities calibrated, target NOT calibrated (OpenCap walk target: cross-session); same = one trial of the "
              "target activity itself. 'P branch' = pooled linear conversion + unshrunk personal offset (common stacking branch), NOT the faithful "
              "Carstensen BA/DA models (Table 9). Paired gains of Final [95% CI] n better vs the P branch and vs the plain personal quadratic "
              "ridge with its own stacking.\n")
    nw = D[D.target != "walk"].groupby(["config", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    for (cfg, sc), g in nw.groupby(["config", "scheme"]):
        md.append(f"- {CFGS[cfg]} non-walk targets, calib={sc}: " + ", ".join(f"{NAME[m]} {g[m].mean():.3f}" for m in ["raw", "carstensen", "A", "hical", "hical-final", "hical-final-q", "final-L", "ridge-quad+stack", "final"])
                  + f"; Final vs P branch {boot(g['carstensen'] - g['final'])}; Final vs plain quad. ridge (+stacking) {boot(g['ridge-quad+stack'] - g['final'])}")
    w = D[D.target == "walk"].groupby(["config", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    for (cfg, sc), g in w.groupby(["config", "scheme"]):
        md.append(f"- {CFGS[cfg]} target=walk, calib={sc}: Final {g['final'].mean():.3f}, P branch {g['carstensen'].mean():.3f}, plain quad. ridge (+stacking) {g['ridge-quad+stack'].mean():.3f}; "
                  f"Final vs P branch {boot(g['carstensen'] - g['final'])}; Final vs plain quad. ridge (+stacking) {boot(g['ridge-quad+stack'] - g['final'])}")
    al = D.groupby(["config", "scheme", "method", "sub"]).rmse.mean().unstack("method")
    for (cfg, sc), g in al.groupby(["config", "scheme"]):
        md.append(f"- {CFGS[cfg]} ALL targets pooled, calib={sc}: Final {g['final'].mean():.3f} vs plain quad. ridge (+stacking) {g['ridge-quad+stack'].mean():.3f} ({boot(g['ridge-quad+stack'] - g['final'])})")


# ---------------- revised after review: these definitions override the earlier ones ----------------


def fig_intervals():
    D = load("intervals"); D = D[D.config.isin(["opencap", "sumedi"])]; dofc = [c for c in D.columns if c.startswith("cov_")]
    S = D.groupby(["config", "scheme", "method", "level", "sub"])[["cov", "wid", "score"]].mean().reset_index()
    md.append("\n## Table 4. 90% cross-fitted empirical-quantile intervals around the Final centre (not a split-conformal guarantee)\n")
    md.append("Methods: HiCal-scaled (posterior-variance shape x empirical k); pooled quantile (one width for all activities/DOFs); stratified quantile (activity x DOF widths).\n")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True); jit = np.random.default_rng(0)
    MS = [("pooled-quantile", -0.22), ("stratified-quantile", 0.0), ("hical-interval", 0.22)]
    LBL = {"pooled-quantile": "pooled quantile", "stratified-quantile": "activity x DOF quantile", "hical-interval": "HiCal-scaled"}
    for a, cfg in zip(ax, ["opencap", "sumedi"]):
        for i, sc in enumerate(["none", "walk x1", "one-each"]):
            for m, dx in MS:
                v = S[(S.config == cfg) & (S.scheme == sc) & (S.method == m) & (S.level == 0.9)]
                a.scatter(i + dx + jit.uniform(-0.04, 0.04, len(v)), v["cov"], s=10, color=COL.get(m, "#185FA5"), label=(LBL[m] if i == 0 else None))
                cell = D[(D.config == cfg) & (D.scheme == sc) & (D.method == m) & (D.level == 0.9)]
                pad = cell.groupby(["sub", "act"])[dofc].mean().values.ravel()
                md.append(f"- {CFGS[cfg]} {sc} {m}: mean cov {v['cov'].mean():.3f}; worst subject {v['cov'].min():.3f}; "
                          f"person x activity x DOF cells: 5th pct {np.nanpercentile(pad, 5):.3f}, share < 0.80 {np.nanmean(pad < 0.80):.3f}; "
                          f"width {v['wid'].mean():.1f}; score {v['score'].mean():.2f}")
            h = S[(S.config == cfg) & (S.scheme == sc) & (S.level == 0.9)].pivot(index="sub", columns="method", values="score")
            md.append(f"  - interval score gain HiCal-scaled vs stratified quantile: {boot(h['stratified-quantile'] - h['hical-interval'])}; "
                      f"vs pooled quantile: {boot(h['pooled-quantile'] - h['hical-interval'])}")
        a.axhline(0.9, color="#555", lw=0.8, ls="--"); a.axhline(0.85, color="#bbb", lw=0.6, ls=":"); a.set_xticks(range(3))
        a.set_xticklabels(["no calibration", "walk x1", "one per activity"]); a.set_title(f"{CFGS[cfg]}: per-subject coverage (90%)")
    ax[0].set_ylabel("subject-mean coverage"); ax[1].legend(fontsize=7, frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(F / "fig5_interval_coverage.png"); plt.close(fig)


def _per_trial(M):
    mc = [c for c in M.columns if c.startswith(("peak_", "knee_"))]; key = ["config", "scheme", "draw", "sub", "act", "t"]
    ref = M[M.method == "mocap"].drop_duplicates(key).set_index(key)[mc]; out = {}
    for m, g in M[M.method != "mocap"].groupby("method"):
        gi = g.drop_duplicates(key).set_index(key)[mc]; out[m] = gi - ref.reindex(gi.index)
    return out, mc


def _icc_a1(x, y):
    Y = np.c_[x, y]; n = len(Y); gm = Y.mean(); msr = 2 * ((Y.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - gm) ** 2).sum()
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum() / (n - 1)
    return (msr - mse) / (msr + mse + 2 * (msc - mse) / n)


def fig_metrics():
    M = load("metrics"); dif, mc = _per_trial(M)
    md.append("\n## Table 5. Athlete metrics: PER-TRIAL absolute error (deg); |error| per trial and draw, averaged over draws, trials within subject x activity, "
              "activities within subject, then subjects (equal weight)\n")
    groups = ["peak_knee", "knee_rom", "peak_hip", "peak_dorsi", "knee_asym"]; methods = ["raw", "carstensen", "pooled-shared-ri", "hical-final", "final-L", "ridge-quad+stack", "final"]
    for cfg in ["opencap", "sumedi"]:
        for sc in ["walk x1", "one-each"]:
            line = []
            for grp in groups:
                cs = [c for c in mc if c.startswith(grp)]; vals = []
                for m in methods:
                    d = dif[m].xs((cfg, sc), level=("config", "scheme"))[cs].abs().mean(1)
                    v = d.groupby(["sub", "act", "t"]).mean().groupby(["sub", "act"]).mean().groupby("sub").mean().mean()
                    vals.append(f"{NAME[m]} {v:.2f}")
                line.append(f"{grp}: " + ", ".join(vals))
            md.append(f"- {CFGS[cfg]} {sc}: " + " | ".join(line))
    md.append("\nAgreement for ONE calibration (deployment target): repeated-measures Bland-Altman (Bland & Altman 2007; between+within-subject variance) "
              "and ICC(A,1), computed separately for each calibration draw (draw k = one calibration set per subject), summarised as mean [min, max] over draws; "
              "the draw-averaged prediction is reported separately and labelled. one-each, Final:\n")

    def _ba(dd):
        b = dd.d.mean(); gs = dd.groupby("sub").d; ni = gs.size(); N = len(dd); k = len(ni)
        msw = ((dd.d - gs.transform("mean")) ** 2).sum() / (N - k); msb = (ni * (gs.mean() - b) ** 2).sum() / (k - 1); n0 = (N ** 2 - (ni ** 2).sum()) / (N * (k - 1))
        sd = np.sqrt(max(msb - msw, 0) / n0 + msw)
        return b, 1.96 * sd, _icc_a1(dd.y.values, dd.y.values + dd.d.values), N, k

    def _pair(dsub, rsub):
        a_ = dsub.stack().rename("d").reset_index(); b_ = rsub.stack().rename("y").reset_index()
        return a_.merge(b_, on=list(a_.columns[:-1]))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for a, cfg in zip(ax, ["opencap", "sumedi"]):
        for grp in ["peak_hip", "peak_knee", "peak_dorsi"]:
            cs = [c for c in mc if c.startswith(grp)]
            dfin = dif["final"].xs((cfg, "one-each"), level=("config", "scheme"))[cs]
            ref = M[(M.config == cfg) & (M.scheme == "one-each") & (M.method == "mocap")].drop_duplicates(["draw", "sub", "act", "t"]).set_index(["draw", "sub", "act", "t"])[cs]
            per, pairs = [], {}
            for di in sorted(dfin.index.get_level_values("draw").unique()):
                dd = _pair(dfin.xs(di, level="draw"), ref.xs(di, level="draw"))
                if dd["sub"].nunique() >= 5:
                    per.append((di,) + _ba(dd)); pairs[di] = dd
            P = pd.DataFrame(per, columns=["draw", "bias", "loa", "icc", "n", "k"])
            dm = _pair(dfin.groupby(["sub", "act", "t"]).mean(), ref.groupby(["sub", "act", "t"]).mean()); bm, lm, im, Nm, km = _ba(dm)
            md.append(f"- {CFGS[cfg]} {grp}: one calibration -> bias {P.bias.mean():+.2f} [{P.bias.min():+.2f},{P.bias.max():+.2f}], LoA +/-{P.loa.mean():.2f} "
                      f"[{P.loa.min():.2f},{P.loa.max():.2f}], ICC {P.icc.mean():.3f} [{P.icc.min():.3f},{P.icc.max():.3f}] over {len(P)} draws "
                      f"({int(P.n.min())}-{int(P.n.max())} trial-sides, {int(P.k.min())}-{int(P.k.max())} subjects per draw); draw-averaged prediction (labelled): LoA +/-{lm:.2f}, ICC {im:.3f}")
            if grp == "peak_hip":
                d0 = int(P.draw.iloc[0]); dd0 = pairs[d0]; b0, l0 = P.bias.iloc[0], P.loa.iloc[0]
                a.scatter(dd0.y + dd0.d / 2, dd0.d, s=6, color=COL["final"])
                for v, ls in [(b0, "-"), (b0 + l0, "--"), (b0 - l0, "--")]:
                    a.axhline(v, color=COL["final"], ls=ls, lw=0.9)
                a.set_title(f"{CFGS[cfg]}, peak hip, one calibration (draw {d0}, Final)\nbias {b0:+.1f}, LoA +/-{l0:.1f} deg; LoA over draws {P.loa.min():.1f}-{P.loa.max():.1f}", fontsize=8)
                a.set_xlabel("mean of methods (deg)")
    ax[0].set_ylabel("Final - mocap (deg)"); fig.tight_layout(); fig.savefig(F / "fig6_bland_altman_peak_hip.png"); plt.close(fig)


def fig_design():
    D = load("design"); budgets = {"opencap": [3, 6, 15, 30], "sumedi": [10, 30, 45]}
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.3))
    md.append("\n## Table 3. Calibration protocol under a time budget (fixed held-out trials). Criterion = offset posterior variance (a proxy for the final method); "
              "time = recorded trial duration only\n")
    for a, cfg in zip(ax, ["opencap", "sumedi"]):
        g = D[D.config == cfg]; rows = []
        for B in budgets[cfg]:
            r = []
            for s, gs in g.groupby("sub"):
                gb = gs[gs.cost <= B]
                if len(gb):
                    o = gb.loc[gb.score.idxmin()]; same_k = gb[gb.k == o.k]
                    r.append((o.rmse_final, gb.rmse_final.mean(), same_k.rmse_final.mean(), gb.rmse_final.min(), o.design, o.cost))
            r = pd.DataFrame(r, columns=["opt", "random", "samek", "best", "design", "cost"])
            rows.append((B, r.opt.mean(), r.random.mean(), r.samek.mean(), r.best.mean(), r.design.value_counts().index[0], r.cost.mean(), boot(r.random - r.opt), boot(r.samek - r.opt)))
        R = pd.DataFrame(rows, columns=["B", "opt", "random", "samek", "best", "design", "cost", "gain", "gain_k"])
        a.plot(R.B, R.opt, "-o", color=COL["final"], label="criterion-selected protocol")
        a.plot(R.B, R.random, "-s", color=COL["raw"], label="random feasible protocol (<= budget)")
        a.plot(R.B, R.samek, "-^", color="#BA7517", label="random, same number of trials")
        a.plot(R.B, R.best, ":", color="#555", label="post-hoc best")
        a.set_xlabel("budget (s, recorded trial time)"); a.set_ylabel("RMSE (deg)"); a.set_title(CFGS[cfg])
        for _, x in R.iterrows():
            md.append(f"- {CFGS[cfg]} <= {x.B:.0f}s: selected {x.opt:.2f} ({x.design}, {x.cost:.1f}s) vs random feasible {x.random:.2f} [{x.gain}]; "
                      f"vs random with the same number of trials {x.samek:.2f} [{x.gain_k}]; post-hoc best {x.best:.2f}")
    ax[0].legend(fontsize=6.5, frameon=False); fig.tight_layout(); fig.savefig(F / "fig4_protocol_budget.png"); plt.close(fig)


def table_learned():
    rows = [pd.read_csv(src(c) / "learned_v3.csv") for c in ["opencap", "sumedi"] if (src(c) / "learned_v3.csv").exists()]
    if not rows:
        md.append("\n## Table 7. Learned comparators: pending\n"); return
    D = pd.concat(rows)
    md.append("\n## Table 7. Learned comparators (2-s windows, segment-aware, packed variable-length sequences (padding never read by the bi-GRU), 3 seeds; same draws and Final predictions as Table 1)\n")
    S = D.groupby(["config", "scheme", "method", "seed", "sub"]).rmse.mean()
    for (cfg, sc), g in S.groupby(["config", "scheme"]):
        ms = g.groupby(["method", "sub"]).mean().unstack("method"); ps = g.groupby(["method", "seed"]).mean().unstack("seed")
        md.append(f"- {CFGS[cfg]} {sc}: " + ", ".join(f"{NAME[m]} {ms[m].mean():.2f}" for m in ["raw", "gru-pop", "gru-ft", "gru-pair", "hical-final", "final-L", "final", "final+nn", "ens(final-L)", "ens(final)", "ens(final+nn)"] if m in ms)
                  + "; GRU-ft per seed " + ", ".join(f"{v:.2f}" for v in ps.loc["gru-ft"].values if np.isfinite(v)))
        for a_, b_ in [("final", "gru-ft"), ("final+nn", "gru-ft"), ("final", "gru-pop"), ("final+nn", "final"), ("ens(final)", "gru-ft"), ("ens(final)", "gru-pair"), ("ens(final+nn)", "gru-pair"), ("ens(final)", "ens(final-L)")]:
            md.append(f"  - {NAME[a_]} vs {NAME[b_]} (seed-mean, paired by subject): {boot(ms[b_] - ms[a_])}")


def table_quad():
    """Table 8: quadratic-module ablations and the bilateral (R/L sharing) supplement; centres stacked with the SAME frozen-Q weights."""
    rows = [pd.read_csv(src(c) / "quad_comparators_v4.csv") for c in ["opencap", "sumedi"] if (src(c) / "quad_comparators_v4.csv").exists()]
    if not rows:
        md.append("\n## Table 8. Quadratic module: pending\n"); return
    D = pd.concat(rows); D = D[D.stage == "stacked"]
    nm = {"hical-final": "Final-L (linear, own weights)", "Q": "Final (ridge quad.)", "Q@wL": "ridge quad. + linear weights", "Q-eb": "EB quad. + gate (v3)",
          "Q-eb-nogate": "EB quad., no gate", "Q-ols": "quad., no shrinkage", "Q-sym": "ridge quad. + R/L sharing", "Q-eb-sym": "EB quad. + R/L sharing",
          "ridge-quad": "plain personal quad. ridge"}
    md.append("\n## Table 8. Quadratic module (18-DOF RMSE deg; all centres stacked with the frozen-Q weights except Final-L / 'linear weights'; "
              "paired gain of Final [95% CI] n better). Fair-stacking comparison of the plain ridge is in Table 1 ('Plain quad. ridge (+stacking)').\n")
    for (cfg, sc), g in D.groupby(["config", "scheme"]):
        S = g.groupby(["sub", "act", "method"]).rmse.mean().groupby(["sub", "method"]).mean().unstack()
        md.append(f"- {CFGS[cfg]} {sc}: " + "; ".join(f"{nm.get(m, m)} {S[m].mean():.3f}" + ("" if m == "Q" else f" ({boot(S[m] - S['Q'])})") for m in nm if m in S.columns))
    md.append("\nKnee-asymmetry and other athlete metrics, per-trial MAE (one-each, stacked):")
    for c in ["opencap", "sumedi"]:
        f = src(c) / "quad_comparators_v4_metrics.csv"
        if not f.exists():
            continue
        M = pd.read_csv(f); ref = M[M.method == "mocap"].groupby(["sub", "act", "t"]).first()
        grp = {"peak_knee": ["peak_knee_r", "peak_knee_l"], "knee_rom": ["knee_rom_r", "knee_rom_l"], "peak_hip": ["peak_hip_r", "peak_hip_l"],
               "peak_dorsi": ["peak_dorsi_r", "peak_dorsi_l"], "knee_asym": ["knee_asym"]}
        for m in ["hical-final", "Q", "Q-eb", "Q-sym", "Q-eb-sym", "ridge-quad"]:
            g = M[M.method == m].set_index(["sub", "act", "t"]); vals = []
            for k, cs in grp.items():
                e = (g[cs] - ref.reindex(g.index)[cs].values).abs().mean(1).groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean().groupby(level=0).mean()
                vals.append(f"{k} {e.mean():.3f}")
            md.append(f"  - {CFGS[c]} {nm[m]}: " + ", ".join(vals))


def table_carst():
    """Table 9: faithful Carstensen (MethComp BA.est / DA.reg mapping, cx18c) vs Final; point predictions and their own 90% PIs."""
    md.append("\n## Table 9. Faithful Carstensen-type comparators (BA.est constant bias + item BLUP; DA.reg proportional bias + item BLUP), "
              "same draws; RMSE (deg) and paired gain of Final [95% CI] n better; 90% PIs (MethComp normal PI vs Final cross-fitted empirical)\n")
    for c in ["opencap", "sumedi"]:
        f = src(c) / "carstensen_faithful.csv"
        if not f.exists():
            continue
        D = pd.read_csv(f); I = pd.read_csv(src(c) / "carstensen_faithful_intervals.csv")
        for sc, g in D.groupby("scheme"):
            S = g.groupby(["sub", "act", "method"]).rmse.mean().groupby(["sub", "method"]).mean().unstack()
            it = I[I.scheme == sc].groupby(["method", "sub"])[["cov", "wid"]].mean().groupby("method").mean()
            md.append(f"- {CFGS[c]} {sc}: Final {S['final'].mean():.3f}; " + "; ".join(f"{m} {S[m].mean():.3f} ({boot(S[m] - S['final'])})" for m in ["carst-BA", "carst-DA"])
                      + " | PI cov/width: " + ", ".join(f"{m} {r['cov']:.3f}/{r['wid']:.1f}" for m, r in it.iterrows()))


if __name__ == "__main__":
    for f in (table_main, fig_paired, fig_ablation, fig_design, fig_intervals, fig_metrics, table_unseen, table_learned, table_quad, table_carst):
        try:
            f(); print(f.__name__, "ok", flush=True)
        except Exception as e:
            print(f.__name__, "FAILED", repr(e), flush=True)
    (F / "tables.md").write_text("\n".join(md), encoding="utf-8")
