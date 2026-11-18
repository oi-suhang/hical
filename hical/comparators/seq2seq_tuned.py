# Part of the HiCal code release. Research-stage name: cx22b_seq2seq_tuned_20261107.py (see docs/MODULE_MAP.md).
"""BlazePose-Seq2Seq (Hulleck et al. 2024) WITH per-fold Bayesian hyperparameter search, as in the paper
(Keras Tuner BayesianOptimization, 10 trials per fold, search space of their Table I), to check that the fixed configuration of
cx22 did not handicap the comparator.  Everything else as cx22 (30 Hz, 1-s windows, per-DOF population models, LOSO, same tests).
Search (per held-out participant and DOF, on the training participants only):
  lr log-uniform 1e-4..1e-2; layers 1..10 (encoder = decoder depth); units 32..512; optimizer Adam / SGD / RMSprop;
  loss MSE / MAE / Huber; batch 32.  Activation: tanh only (the PyTorch cuDNN LSTM has no ReLU cell; stated deviation).
  Optimiser: Gaussian process (Matern 5/2) + upper confidence bound (beta 2.6, Keras Tuner's default), 3 random initial points,
  then 7 GP steps (10 trials).  Objective = best validation MAE (last 10% of the windows), trials capped at 30 epochs with
  patience 5; for speed the search uses at most 1500 training windows (random, seeded; validation = their last 10%).
  The best configuration is then refit on all training windows (max 1000 epochs, patience 20, best-validation weights).
Resumable: per-DOF results of a fold are cached (seq2seq_tuned_parts/<cfg>/<sub>_<dof>.npz); finished folds are not recomputed.
Output: <FA.OUT>/<cfg>/seq2seq_tuned.csv (method 'seq2seq-tuned') + seq2seq_tuned_train.csv (chosen configuration per fold, DOF).
Usage: python -m hical.comparators.seq2seq_tuned <opencap|sumedi> [workers] [n participants, seeded subset]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.seq2seq as S  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

NTRIAL, NINIT, TRIAL_EP, TRIAL_PAT, MAXWIN, BETA = 10, 3, 30, 5, 1500, 2.6
OPTS, LOSSES = ("adam", "sgd", "rmsprop"), ("mse", "mae", "huber")
_DATA = {}


def sample(rng):
    return dict(lr=float(10 ** rng.uniform(-4, -2)), layers=int(rng.integers(1, 11)), units=int(rng.integers(32, 513)),
                opt=OPTS[rng.integers(3)], loss=LOSSES[rng.integers(3)])


def enc(c):
    return np.r_[(np.log10(c["lr"]) + 4) / 2, (c["layers"] - 1) / 9, (c["units"] - 32) / 480,
                 [c["opt"] == o for o in OPTS], [c["loss"] == l for l in LOSSES]].astype(float)


def model(torch, nn, layers, units):
    class S2S(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(1, units, num_layers=layers, batch_first=True); self.dec = nn.LSTM(units, units, num_layers=layers, batch_first=True)
            self.out = nn.Linear(units, 1)

        def forward(self, x):
            h, _ = self.enc(x); o, _ = self.dec(h[:, -1:, :].expand(-1, x.shape[1], -1)); return self.out(o)
    return S2S()


def train(Xw, Yw, c, seed, dev, maxep, pat):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(Xw); nv = max(1, int(round(0.1 * n))); Xt, Yt, Xv, Yv = Xw[:n - nv], Yw[:n - nv], Xw[n - nv:], Yw[n - nv:]
    mx, sx, my, sy = Xt.mean(), Xt.std() + 1e-6, Yt.mean(), Yt.std() + 1e-6
    f = lambda a, m, s: torch.tensor((a - m) / s, dtype=torch.float32, device=dev)[..., None]
    xt, yt, xv, yv = f(Xt, mx, sx), f(Yt, my, sy), f(Xv, mx, sx), f(Yv, my, sy)
    net = model(torch, nn, c["layers"], c["units"]).to(dev)
    opt = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop}[c["opt"]](net.parameters(), lr=c["lr"])
    lossf = {"mse": nn.MSELoss(), "mae": nn.L1Loss(), "huber": nn.HuberLoss()}[c["loss"]]
    best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(1, maxep + 1):
        net.train(); perm = torch.randperm(len(xt), device=dev)
        for b in range(0, len(xt), S.BATCH):
            i = perm[b:b + S.BATCH]; opt.zero_grad(); loss = lossf(net(xt[i]), yt[i]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float((net(xv) - yv).abs().mean())
        if np.isfinite(v) and v < best - 1e-7:
            best, wait = v, 0; best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= pat or not np.isfinite(v):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval(); return net, (mx, sx, my, sy), ep, best * sy


def search(Xw, Yw, seed, dev):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    rng = np.random.default_rng(seed)
    if len(Xw) > MAXWIN:
        idx = np.sort(rng.choice(len(Xw), MAXWIN, replace=False)); Xs, Ys = Xw[idx], Yw[idx]
    else:
        Xs, Ys = Xw, Yw
    tried, scores = [], []
    for k in range(NTRIAL):
        if k < NINIT:
            c = sample(rng)
        else:
            gp = GaussianProcessRegressor(ConstantKernel() * Matern(nu=2.5) + WhiteKernel(1e-3), normalize_y=True, random_state=seed + k)
            gp.fit(np.stack([enc(t) for t in tried]), np.array(scores)); cand = [sample(rng) for _ in range(2000)]
            mu, sd = gp.predict(np.stack([enc(t) for t in cand]), return_std=True); c = cand[int(np.argmin(mu - BETA * sd))]
        _, _, _, v = train(Xs, Ys, c, seed + k, dev, TRIAL_EP, TRIAL_PAT); tried.append(c); scores.append(v if np.isfinite(v) else 1e6)
    return tried[int(np.argmin(scores))], float(np.min(scores))


def _sub(job):
    import torch
    cfg, s = job; dev = "cuda" if torch.cuda.is_available() else "cpu"; part = FA.OUT / cfg / "seq2seq_tuned_parts"; part.mkdir(parents=True, exist_ok=True)
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]; fps = 100.0 if cfg.startswith("opencap") else 60.0; L = int(round(S.WSEC * S.FS))
    tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; Xw, Yw = S.train_windows(tr, L, fps)
    pred = {id(d): np.zeros_like(d["Y"]) for d in own}; log = []; t0 = time.time()
    for j in range(H.ND):
        f = part / f"{s}_{j}.npz"
        if not f.exists():
            seed = zlib.crc32(f"{cfg}|{s}|{j}".encode()) % 100000
            c, vbest = search(Xw[:, :, j], Yw[:, :, j], seed, dev); net, norm, ep, vmae = train(Xw[:, :, j], Yw[:, :, j], c, seed, dev, S.MAXEP, S.PATIENCE)
            P = {}
            for d in own:
                for g, ii in enumerate(S.segments(d)):
                    x30 = S.resample(d[H.BE][ii, j:j + 1], fps)[:, 0]; p30 = S.predict_trial(net, norm, x30, L, dev)
                    P[f"{d['t']}|{g}"] = np.interp(np.arange(len(ii)) / fps, np.arange(len(p30)) / S.FS, p30)
            tmp = part / f"{s}_{j}.tmp.npz"; np.savez(tmp, info=np.array([str(dict(c, epochs=ep, val_mae=vmae, search_val=vbest))]), **P); os.replace(tmp, f)
            del net; torch.cuda.empty_cache()
        z = np.load(f, allow_pickle=True)
        for d in own:
            for g, ii in enumerate(S.segments(d)):
                pred[id(d)][ii, j] = z[f"{d['t']}|{g}"]
        log.append(dict(config=cfg, sub=s, dof=j, **eval(str(z["info"][0]))))
    rows = []
    for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
        acc = defaultdict(list)
        for C in Cs:
            for d in [d for d in own if all(d is not c for c in C)]:
                acc[d["a"]].append(H.rmse(pred[id(d)], d["Y"]))
        rows += [dict(config=cfg, sub=s, scheme=sc, method="seq2seq-tuned", act=k, rmse=float(np.mean(v))) for k, v in acc.items()]
    print(time.strftime("%H:%M:%S"), cfg, s, "done", f"{time.time() - t0:.0f}s", flush=True)
    return rows, log


def run(cfg, nw):
    _, loader, _, _ = FA.CFG[cfg]; subs = sorted({d["s"] for d in loader()})
    if len(sys.argv) > 3:                                   # cost: a seeded random subset of participants (SUMediPose: 6 of 25)
        subs = sorted(np.random.default_rng(zlib.crc32(f"seq2seq-tuned|{cfg}".encode())).choice(subs, int(sys.argv[3]), replace=False))
    jobs = [(cfg, s) for s in subs]
    print(time.strftime("%H:%M:%S"), "seq2seq-tuned", cfg, "folds", len(jobs), flush=True); res = []
    with ProcessPoolExecutor(nw) as ex:
        for f in as_completed([ex.submit(_sub, j) for j in jobs]):
            res.append(f.result())
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(FA.OUT / cfg / "seq2seq_tuned.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(FA.OUT / cfg / "seq2seq_tuned_train.csv", index=False)
    print(time.strftime("%H:%M:%S"), "seq2seq-tuned", cfg, "COMPLETE", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
