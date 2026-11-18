# Part of the HiCal code release. Research-stage name: cx22_seq2seq_20261106.py (see docs/MODULE_MAP.md).
"""Reproduction of BlazePose-Seq2Seq (Hulleck et al., IEEE TNSRE 32:1715-1724, 2024) as a published learned
correction of markerless joint angles, on the same held-out participants, calibration draws and test trials as Table 1.
As in the paper:
  * one model per joint angle (here per DOF, 18), input = the markerless angle sequence, output = the reference angle sequence;
  * Seq2Seq autoencoder: LSTM encoder layers -> RepeatVector (last encoder output repeated over the sequence) -> LSTM decoder
    layers -> TimeDistributed Dense(1) (their LSTM variant, BlazePose-LSTM);
  * loss MAE, Adam, batch 32, validation = last 10% of the training samples (Keras validation_split), EarlyStopping on the
    validation MAE with ModelCheckpoint (best weights), at most 1000 epochs;
  * population model, leave-one-subject-out; no data of the held-out participant are used.
Deviations (stated in the paper):
  * hyperparameters FIXED inside the paper's search space (Table I) instead of per-fold Bayesian optimisation (10 trials per
    fold): 2 encoder + 2 decoder layers, 128 units, tanh, learning rate 1e-3, early-stopping patience 20;
  * our trials are not segmented into gait cycles: angles are resampled to 30 Hz (the paper's video rate) and cut into 1-s
    windows of 30 samples (about one gait cycle, the paper's sequence unit; training stride 0.5 s); windows never cross a
    discontinuity; test trials are predicted with half-window stride, overlapping predictions averaged and interpolated back
    to the original frame rate; shorter segments are edge-padded.  (A first attempt with 2-s windows at the original rate,
    120-200 samples, did not learn the large-range angles: validation MAE ~30 deg for hip and knee flexion.)
  * input and output z-scored per DOF with training statistics.
Output: <FA.OUT>/<cfg>/seq2seq.csv (cells format, method 'seq2seq') and seq2seq_train.csv (epochs, validation MAE per fold
and DOF).  Usage: python -m hical.comparators.seq2seq <opencap|sumedi> [workers]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

ND = H.ND; LAYERS, UNITS, LR, BATCH, PATIENCE, MAXEP, WSEC, FS = 2, 128, 1e-3, 32, 20, 1000, 1.0, 30.0
_DATA = {}


def segments(d):
    seg = d.get("seg", np.zeros(len(d["Y"]), int))
    return [np.where(seg == g)[0] for g in np.unique(seg)]


def resample(a, fps):
    """(n, k) at fps -> (m, k) at FS Hz by linear interpolation (the paper's GoPro video rate, 30 fps)."""
    t = np.arange(len(a)) / fps; tt = np.arange(0, t[-1] + 1e-9, 1.0 / FS)
    return np.stack([np.interp(tt, t, a[:, k]) for k in range(a.shape[1])], 1)


def train_windows(trials, L, fps):
    X, Y = [], []
    for d in trials:
        for ii in segments(d):
            x, y = resample(d[H.BE][ii], fps), resample(d["Y"][ii], fps); ii = np.arange(len(x))
            if len(ii) < L:
                pad = L - len(ii); x = np.pad(x, ((0, pad), (0, 0)), mode="edge"); y = np.pad(y, ((0, pad), (0, 0)), mode="edge")
                X.append(x); Y.append(y); continue
            for s in range(0, len(ii) - L + 1, L // 2):
                X.append(x[s:s + L]); Y.append(y[s:s + L])
    return np.array(X, np.float32), np.array(Y, np.float32)


def _model(torch, nn):
    class S2S(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(1, UNITS, num_layers=LAYERS, batch_first=True)
            self.dec = nn.LSTM(UNITS, UNITS, num_layers=LAYERS, batch_first=True)
            self.out = nn.Linear(UNITS, 1)

        def forward(self, x):
            h, _ = self.enc(x); z = h[:, -1:, :].expand(-1, x.shape[1], -1)       # RepeatVector of the last encoder output
            o, _ = self.dec(z); return self.out(o)
    return S2S()


def fit_dof(Xw, Yw, seed, dev):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(Xw); nv = max(1, int(round(0.1 * n))); Xt, Yt, Xv, Yv = Xw[:n - nv], Yw[:n - nv], Xw[n - nv:], Yw[n - nv:]
    mx, sx, my, sy = Xt.mean(), Xt.std() + 1e-6, Yt.mean(), Yt.std() + 1e-6
    f = lambda a, m, s: torch.tensor((a - m) / s, dtype=torch.float32, device=dev)[..., None]
    xt, yt, xv, yv = f(Xt, mx, sx), f(Yt, my, sy), f(Xv, mx, sx), f(Yv, my, sy)
    net = _model(torch, nn).to(dev); opt = torch.optim.Adam(net.parameters(), lr=LR); best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(1, MAXEP + 1):
        net.train(); perm = torch.randperm(len(xt), device=dev)
        for b in range(0, len(xt), BATCH):
            i = perm[b:b + BATCH]; opt.zero_grad(); loss = (net(xt[i]) - yt[i]).abs().mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float((net(xv) - yv).abs().mean())
        if v < best - 1e-7:
            best, wait = v, 0; best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best_state); net.eval()
    return net, (mx, sx, my, sy), ep, best * sy


def predict_trial(net, norm, x, L, dev):
    import torch
    mx, sx, my, sy = norm; out = np.zeros(len(x)); cnt = np.zeros(len(x))
    starts = [0] if len(x) <= L else sorted(set(list(range(0, len(x) - L + 1, L // 2)) + [len(x) - L]))
    xx = np.pad(x, (0, max(0, L - len(x))), mode="edge")
    W = np.stack([xx[s:s + L] for s in starts]).astype(np.float32)
    with torch.no_grad():
        p = net(torch.tensor((W - mx) / sx, device=dev)[..., None]).cpu().numpy()[..., 0] * sy + my
    for s, q in zip(starts, p):
        e = min(len(x), s + L); out[s:e] += q[:e - s]; cnt[s:e] += 1
    return out / cnt


def _sub(job):
    import torch
    cfg, s = job; dev = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]; fps = 100.0 if cfg.startswith("opencap") else 60.0; L = int(round(WSEC * FS))
    tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; Xw, Yw = train_windows(tr, L, fps)
    pred = {id(d): np.zeros_like(d["Y"]) for d in own}; log = []; t0 = time.time()
    for j in range(ND):
        net, norm, ep, vmae = fit_dof(Xw[:, :, j], Yw[:, :, j], 1000 + j, dev)
        for d in own:
            for ii in segments(d):
                x30 = resample(d[H.BE][ii, j:j + 1], fps)[:, 0]; p30 = predict_trial(net, norm, x30, L, dev)
                pred[id(d)][ii, j] = np.interp(np.arange(len(ii)) / fps, np.arange(len(p30)) / FS, p30)
        log.append(dict(config=cfg, sub=s, dof=j, epochs=ep, val_mae=vmae, n_windows=len(Xw)))
    rows = []
    for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
        acc = defaultdict(list)
        for C in Cs:
            for d in [d for d in own if all(d is not c for c in C)]:
                acc[d["a"]].append(H.rmse(pred[id(d)], d["Y"]))
        rows += [dict(config=cfg, sub=s, scheme=sc, method="seq2seq", act=k, rmse=float(np.mean(v))) for k, v in acc.items()]
    print(cfg, s, "done", f"{time.time() - t0:.0f}s", "windows", len(Xw), "epochs", [r["epochs"] for r in log], flush=True)
    return rows, log


def run(cfg, nw):
    _, loader, _, _ = FA.CFG[cfg]; jobs = [(cfg, s) for s in sorted({d["s"] for d in loader()})]
    if len(sys.argv) > 3:                                   # optional: only the first k folds (timing)
        jobs = jobs[:int(sys.argv[3])]
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    suf = "" if len(sys.argv) <= 3 else "_test"
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(FA.OUT / cfg / f"seq2seq{suf}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(FA.OUT / cfg / f"seq2seq{suf}_train.csv", index=False)
    print("saved", FA.OUT / cfg / f"seq2seq{suf}.csv")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
