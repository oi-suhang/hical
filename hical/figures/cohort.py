# Part of the HiCal code release. Research-stage name: cx32_fig_cohort_20261108.py (see docs/MODULE_MAP.md).
"""Cohort-level supplementary figures for the HiCal visual set.

fig_cohort_C: error over trial time. Every test trial is resampled to 101 points of trial time; at each point the
    instantaneous 18-DOF error is sqrt(mean_DOF (video - mocap)^2). Trials are averaged within participant first, then
    participants are averaged (line) with a 95 % t-interval across participants (band). One panel per dataset x activity.
fig_cohort_D: win/loss. One point per test trial x DOF: raw-pipeline RMSE (x) vs HiCal RMSE (y); below the diagonal =
    HiCal better. Counts and the asymmetry (mean gain when better vs mean loss when worse) are printed on the panel.
Inputs: outputs/exp_20261107/frames/{opencap,sumedi}/<participant>.npz (keys <trial>|ref|raw|final|act, calib).
Outputs: outputs/exp_20261107/visual/fig_cohort_C.{png,pdf}, fig_cohort_D.{png,pdf}, cohort_stats.json.
Run: python -m hical.figures.cohort
"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(f"{_hp.OUT}/exp_20261107"); OUT = ROOT / "visual"
COL = {"raw": "#D1661F", "final": "#1F6FB4"}; LAB = {"raw": "Raw pipeline", "final": "Ours"}   # manuscript label of the method
DS = {"opencap": ("OpenCap", [("dj", "Drop jump"), ("squat", "Squat"), ("sts", "Sit-to-stand"), ("walk", "Walking")]),
      "sumedi": ("SUMediPose", [("sqj", "Squat jump"), ("squat", "Squat"), ("walk", "Walking")])}
NT = 101
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(ds):
    """list of dicts: participant, trial, activity, per-DOF RMSE (raw, final), resampled instantaneous error curves."""
    rows = []
    for f in sorted((ROOT / "frames" / ds).glob("*.npz")):
        q = np.load(f, allow_pickle=True); cal = set(q["calib"]) if "calib" in q.files else set()
        for k in q.files:
            if not k.endswith("|act"):
                continue
            t = k.split("|")[0]
            if t in cal or f"{t}|final" not in q.files:
                continue
            A = {m: q[f"{t}|{m}"] for m in ("ref", "raw", "final")}; N = len(A["ref"]); xs = np.linspace(0, 1, N); xg = np.linspace(0, 1, NT)
            r = dict(sub=f.stem, trial=t, act=str(q[k]))
            for m in ("raw", "final"):
                e = A[m] - A["ref"]
                r[f"dof_{m}"] = np.sqrt((e ** 2).mean(0))
                r[f"curve_{m}"] = np.interp(xg, xs, np.sqrt((e ** 2).mean(1)))
            rows.append(r)
    return rows


def ci_curve(rows, act, m):
    subs = sorted({r["sub"] for r in rows if r["act"] == act})
    P = np.array([np.mean([r[f"curve_{m}"] for r in rows if r["act"] == act and r["sub"] == s], 0) for s in subs])
    mu = P.mean(0); h = stats.t.ppf(0.975, len(P) - 1) * P.std(0, ddof=1) / np.sqrt(len(P))
    return mu, mu - h, mu + h, P, len(subs)


def main():
    D = {ds: load(ds) for ds in DS}; S = {}
    # ---------------- C: error over trial time ----------------
    fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.9), sharex=True)
    for ri, (ds, (dn, acts)) in enumerate(DS.items()):
        for ci in range(4):
            ax = axs[ri, ci]
            if ci >= len(acts):
                ax.axis("off"); continue
            a, an = acts[ci]; x = np.linspace(0, 100, NT); cur = {}
            for m in ("raw", "final"):
                mu, lo, hi, P, ns = ci_curve(D[ds], a, m); cur[m] = P
                ax.fill_between(x, lo, hi, color=COL[m], alpha=0.18, lw=0)
                ax.plot(x, mu, color=COL[m], lw=1.5, ls=(0, (4, 2)) if m == "raw" else "-")
            dif = cur["raw"] - cur["final"]                     # participants x time
            dlo = dif.mean(0) - stats.t.ppf(0.975, len(dif) - 1) * dif.std(0, ddof=1) / np.sqrt(len(dif))
            ntr = sum(r["act"] == a for r in D[ds]); share = float(np.mean(dif.mean(0) > 0)); sig = float(np.mean(dlo > 0))
            S[f"C_{ds}_{a}"] = dict(participants=ns, trials=ntr, time_share_hical_lower=share, time_share_ci_excludes_0=sig,
                                    mean_raw=float(cur["raw"].mean()), mean_final=float(cur["final"].mean()))
            ax.set_title(an, fontsize=8, fontweight="bold"); ax.set_ylim(bottom=0); ax.margins(x=0)
            ax.text(0.97, 0.04, f"{ns} participants, {ntr} trials", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2, color="#555")
            ax.tick_params(length=2, labelsize=6.5)
            if ci == 0:
                ax.set_ylabel(f"{dn}\n18-DOF error (deg)", fontsize=7.2)
            if ri == 1 or (ri == 0 and ci >= len(DS["sumedi"][1])):
                ax.set_xlabel("Trial time (%)", fontsize=7); ax.tick_params(labelbottom=True)
    ymax = max(ax.get_ylim()[1] for ax in axs.ravel() if ax.has_data())
    for ax in axs.ravel():
        if ax.has_data():
            ax.set_ylim(0, ymax)
    hl = [Line2D([], [], color=COL["raw"], lw=1.5, ls=(0, (4, 2))), Line2D([], [], color=COL["final"], lw=1.5)]
    axs[1, 3].legend(hl, [LAB["raw"], LAB["final"]] , loc="center", frameon=False, fontsize=7.5,
                     title="Mean across participants\n(band: 95% CI)", title_fontsize=7)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    fig.savefig(OUT / "fig_cohort_C.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "fig_cohort_C.pdf", bbox_inches="tight")

    # ---------------- D: win / loss per trial x DOF ----------------
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.5))
    allv = np.concatenate([np.ravel([r[f"dof_{m}"] for r in D[ds]]) for ds in DS for m in ("raw", "final")])
    lo_, hi_ = allv.min() / 1.15, allv.max() * 1.15                 # log axes: every point shown, dense low range readable
    for ax, (ds, (dn, _)) in zip(axs, DS.items()):
        xr = np.ravel([r["dof_raw"] for r in D[ds]]); yf = np.ravel([r["dof_final"] for r in D[ds]]); g = xr - yf; b = g > 0
        ax.scatter(xr[b], yf[b], s=4, color=COL["final"], alpha=0.35, lw=0, rasterized=True)
        ax.scatter(xr[~b], yf[~b], s=4, color=COL["raw"], alpha=0.6, lw=0, rasterized=True)
        ax.plot([lo_, hi_], [lo_, hi_], color="#555", lw=0.7, ls=(0, (3, 2)))
        out = 0
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_); ax.set_aspect("equal")
        tk = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if lo_ <= t <= hi_]
        ax.set_xticks(tk); ax.set_yticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.set_yticklabels([f"{t:g}" for t in tk]); ax.minorticks_off()
        ax.set_xlabel("Raw pipeline RMSE (deg)", fontsize=7.2); ax.set_ylabel("HiCal RMSE (deg)", fontsize=7.2); ax.tick_params(length=2, labelsize=6.5)
        ntr = len(D[ds]); nsub = len({r["sub"] for r in D[ds]})
        ax.set_title(f"{dn}: {ntr} trials × 18 DOF ({nsub} participants)", fontsize=8, fontweight="bold")
        txt = (f"HiCal lower: {b.mean() * 100:.0f}% of points\n"
               f"mean gain where lower: {g[b].mean():.1f}°\n"
               f"mean loss where higher: {-g[~b].mean():.1f}°\n"
               f"higher by > 2°: {np.mean(g < -2) * 100:.1f}%")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="#333", linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#ccc", lw=0.5, alpha=0.9))
        ax.text(0.97, 0.04, "below diagonal:\nHiCal lower", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color="#555")
        T = np.array([r["dof_raw"].mean() - r["dof_final"].mean() for r in D[ds]])
        S[f"D_{ds}"] = dict(points=int(len(g)), share_lower=float(b.mean()), gain_where_lower=float(g[b].mean()), loss_where_higher=float(-g[~b].mean()),
                            share_higher_gt2=float(np.mean(g < -2)), share_lower_gt2=float(np.mean(g > 2)), points_clipped=out,
                            trials=ntr, trial_share_improved=float(np.mean(T > 0)), trial_worst=float(T.min()))
    hl = [Line2D([], [], marker="o", ls="", color=COL["final"], ms=3.5), Line2D([], [], marker="o", ls="", color=COL["raw"], ms=3.5)]
    fig.legend(hl, ["HiCal lower than raw pipeline", "HiCal higher than raw pipeline"], loc="upper center", ncol=2, frameon=False, fontsize=7.2,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2.0)
    fig.savefig(OUT / "fig_cohort_D.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "fig_cohort_D.pdf", bbox_inches="tight")
    (OUT / "cohort_stats.json").write_text(json.dumps(S, indent=1), encoding="utf-8"); print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
