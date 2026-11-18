# Part of the HiCal code release. Research-stage name: cx27_waveform_20261107.py (see docs/MODULE_MAP.md).
"""Waveform-level agreement over the gait cycle (D), OpenCap walking, raw pipeline vs HiCal.
Input: per-frame dumps of cx25 (draw 0 of one trial per activity; every walking trial that is not the calibration trial), frame
times = the loader's grid (hical.positions.opencap_positions.time_grid).  Gait cycle: from the first frame of the dataset's analysis window (it starts
in early right stance) to the next right heel strike on the force plate (vertical force > 20 N), time-normalised to 101 points.
Per DOF and cycle point:
  * repeated-measures limits of agreement of the error (video - mocap), Bland & Altman (2007): one-way random effects over
    participants (trials within participant), bias = mean of participant means, LoA = bias +- 1.96 sqrt(s_b^2 + s_w^2)
    -- the pointwise counterpart of the functional limits of agreement of Das et al. (2023);
  * where HiCal changes the absolute error: paired sign-flip permutation test on participant-mean |error| curves (raw - HiCal),
    family-wise error over the cycle controlled by the maximum |t| statistic (all 2^10 sign flips, alpha 0.05; Nichols & Holmes
    2002, the non-parametric form of statistical parametric mapping).
Output: outputs/exp_20261107/waveform/{curves.npz, summary.csv, summary.md, fig_waveform.png}.  Usage: python -m hical.analyses.waveform"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for p in [f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.positions.opencap_positions as F10  # noqa: E402
import hical.core.model as H  # noqa: E402

ROOT = Path(f"{_hp.OUT}/exp_20261107"); OUT = ROOT / "waveform"; NP = 101
DATA = Path(f"{_hp.OPENCAP}")
SHOW = ["pelvis_tilt", "hip_flexion_r", "hip_adduction_r", "knee_angle_r", "ankle_angle_r", "lumbar_extension"]


def forces(s, t):
    p = DATA / s / "ForceData" / f"{t}_forces.mot"; L = p.read_text().splitlines(); i = next(k for k, l in enumerate(L) if l.strip().lower() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1)


def cycle(s, t, n):
    f = forces(s, t); tt = f["time"].values; b = (f["R_ground_force_vy"].values > 20).astype(int)
    on = tt[1:][np.diff(b) == 1]; tg = F10.time_grid(s, t); assert len(tg) == n, (s, t, len(tg), n)
    hs = [x for x in on if x > tg[0] + 0.3]
    return (tg, hs[0]) if hs else (tg, None)


def norm(tg, hs, X):
    k = tg <= hs + 1e-9; u = (tg[k] - tg[0]) / (hs - tg[0])
    return np.stack([np.interp(np.linspace(0, 1, NP), u, X[k, j]) for j in range(X.shape[1])], 1)


def loa(E, sub):
    """E: (trials, NP, ND) errors; sub: participant label per trial -> bias, half-width (NP, ND)."""
    subs = sorted(set(sub)); g = [E[np.array(sub) == s] for s in subs]; m = np.stack([x.mean(0) for x in g]); n = np.array([len(x) for x in g])
    N, k = n.sum(), len(subs); msw = sum(((x - x.mean(0)) ** 2).sum(0) for x in g) / (N - k); grand = E.mean(0)
    msb = (n[:, None, None] * (m - grand) ** 2).sum(0) / (k - 1); n0 = (N - (n ** 2).sum() / N) / (k - 1)
    sb2 = np.maximum((msb - msw) / n0, 0); return m.mean(0), 1.96 * np.sqrt(sb2 + msw)


def maxt(D):
    """D: (participants, NP) paired differences -> t curve, FWE threshold (exact sign flips)."""
    k = len(D); tstat = lambda X: X.mean(0) / (X.std(0, ddof=1) / np.sqrt(k) + 1e-12); t0 = tstat(D)
    mx = [np.abs(tstat(D * np.array(sg)[:, None])).max() for sg in itertools.product([1, -1], repeat=k)]
    return t0, np.quantile(mx, 0.95)


def main():
    OUT.mkdir(parents=True, exist_ok=True); er, ef, sub, used = [], [], [], []
    for z in sorted((ROOT / "frames" / "opencap").glob("*.npz")):
        s = z.stem; d = np.load(z)
        for key in [k for k in d.files if k.endswith("|act") and str(d[k]) == "walk"]:
            t = key.split("|")[0]; Y = d[f"{t}|ref"]; tg, hs = cycle(s, t, len(Y))
            if hs is None or hs > tg[-1]:
                continue
            er.append(norm(tg, hs, d[f"{t}|raw"] - Y)); ef.append(norm(tg, hs, d[f"{t}|final"] - Y)); sub.append(s); used.append((s, t, round(hs - tg[0], 3)))
    er, ef = np.array(er), np.array(ef); subs = sorted(set(sub)); print("walking trials", len(er), "participants", len(subs))
    br, hr = loa(er, sub); bf, hf = loa(ef, sub)
    A = lambda E: np.stack([np.abs(E[np.array(sub) == s]).mean(0) for s in subs])      # participant-mean |error| curves
    Dabs = A(er) - A(ef); rows = []
    for j, c in enumerate(H.ROT):
        t0, thr = maxt(Dabs[:, :, j])
        rows.append(dict(dof=c, bias_raw=np.abs(br[:, j]).mean(), bias_hical=np.abs(bf[:, j]).mean(), loa_raw=hr[:, j].mean(), loa_hical=hf[:, j].mean(),
                         mae_raw=A(er)[:, :, j].mean(), mae_hical=A(ef)[:, :, j].mean(), pct_better=100 * (t0 > thr).mean(), pct_worse=100 * (t0 < -thr).mean(), t_thr=thr))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False)
    S2 = S.copy(); S2.loc[len(S2)] = dict(dof="mean (18 DOF)", **S.drop(columns="dof").mean().to_dict())
    (OUT / "summary.md").write_text(f"# Gait-cycle agreement, OpenCap walking ({len(er)} trials, {len(subs)} participants)\n\nbias/LoA: cycle mean of |bias| and of the LoA half-width (deg); mae: cycle mean of participant-mean |error|; pct_better/worse: % of the cycle where HiCal lowered/raised |error| (sign-flip max-t, FWE 0.05)\n\n" + S2.round(2).to_markdown(index=False) + "\n", encoding="utf-8")
    np.savez_compressed(OUT / "curves.npz", er=er, ef=ef, sub=np.array(sub), used=np.array(used, dtype=object), allow_pickle=True)
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), sharex=True); x = np.arange(NP)
    for a, c in zip(ax.flat, SHOW):
        j = H.ROT.index(c)
        for b, h, col, lab in ((br, hr, "#9a9a9a", "Raw"), (bf, hf, "#1f6fb4", "HiCal")):
            a.fill_between(x, b[:, j] - h[:, j], b[:, j] + h[:, j], color=col, alpha=0.22, lw=0); a.plot(x, b[:, j], color=col, lw=2, label=lab)
        a.axhline(0, color="k", lw=0.6); a.set_title(c.replace("_", " ")); a.set_xlim(0, 100)
    for a in ax[1]:
        a.set_xlabel("Gait cycle (%)")
    for a in ax[:, 0]:
        a.set_ylabel("Error (deg)")
    ax[0, 0].legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "fig_waveform.png", dpi=200)
    print(S2.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
