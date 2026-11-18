# Part of the HiCal code release. Research-stage name: cx16e_learned_fixed_20261020.py (see docs/MODULE_MAP.md).
"""Learned comparators re-implemented after review (2nd revision: packed sequences, padding never read by the bi-GRU) (fixes cx16/cx16b/cx16d data windows):
  * windows defined in SECONDS (2 s; OpenCap trials on the 100 Hz reference grid -> 200 frames, SUMediPose 60 Hz -> 120 frames),
    stride 1 s; windows never cross a discontinuity (SUMediPose walk front-facing segments, d['seg']); segments shorter than a
    window are kept whole with zero padding + a validity mask (loss is masked); no global truncation to the shortest window;
  * inference runs on each contiguous segment separately;
  * torch seed set BEFORE network construction; 3 seeds, reported per seed and as mean;
  * draws and Final predictions come from the order-independent Fold of hical.core.evaluation (identical to the main tables).
Methods: gru-pop, gru-ft (personal fine-tune), final, final+nn (zero-mean personal residual net on calibrated activities).
Usage: python -m hical.comparators.gru <opencap|sumedi>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/final"); DEV = "cuda" if torch.cuda.is_available() else "cpu"; ND = H.ND; WSEC = 2.0; SEEDS = [0, 1, 2]


class Net(nn.Module):
    def __init__(self, na):
        super().__init__(); self.gru = nn.GRU(ND + na, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1); self.out = nn.Linear(128, ND)

    def forward(self, x, lengths=None):
        """lengths: true sequence lengths -> packed sequence, so zero padding never enters either GRU direction."""
        if lengths is None:
            return self.out(self.gru(x)[0])
        pk = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        y, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=x.shape[1])
        return self.out(y)


def segs(d):
    sg = d.get("seg", np.zeros(len(d["Y"]), int)); return [np.where(sg == k)[0] for k in np.unique(sg)]


def windows(trials, targets, acts, mx, sx, se):
    xs, es, ms = [], [], []
    for d, e in zip(trials, targets):
        fps = d.get("fps", 100.0); W = int(round(WSEC * fps)); st = W // 2
        oh = np.zeros((len(e), len(acts))); oh[:, acts.index(d["a"])] = 1; x = np.c_[(d[H.BE] - mx) / sx, oh]; ee = e / se
        for idx in segs(d):
            n = len(idx); starts = list(range(0, n - W + 1, st)) if n >= W else [0]
            for i in starts:
                j = idx[i:i + W]; xs.append(x[j]); es.append(ee[j]); ms.append(np.ones(len(j)))
    L = max(len(a) for a in xs)
    pad = lambda A, w: np.stack([np.r_[a, np.zeros((L - len(a),) + a.shape[1:])] if len(a) < L else a for a in A])
    return (torch.tensor(pad(xs, 0), dtype=torch.float32), torch.tensor(pad(es, 0), dtype=torch.float32), torch.tensor(pad(ms, 0), dtype=torch.float32))


def train(net, X, E, Mk, epochs, lr, seed):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]; x, e, m = X[b].to(DEV), E[b].to(DEV), Mk[b].to(DEV)
            loss = (((net(x, m.sum(1).long()) - e) ** 2).mean(-1) * m).sum() / m.sum(); opt.zero_grad(); loss.backward(); opt.step()
    return net


def infer(net, d, acts, mx, sx, se):
    net.eval(); oh = np.zeros((len(d["Y"]), len(acts))); oh[:, acts.index(d["a"])] = 1; x = np.c_[(d[H.BE] - mx) / sx, oh]; out = np.zeros((len(x), ND))
    with torch.no_grad():
        for idx in segs(d):
            out[idx] = net(torch.tensor(x[idx][None], dtype=torch.float32).to(DEV))[0].cpu().numpy() * se
    return out


def make(seed, na):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); return Net(na).to(DEV)


def zm(e):
    return e - e.mean(0)


def run(cfg):
    name, loader, acts, _ = FA.CFG[cfg]; T = loader(); rows = []; wins = []
    for s in sorted({d["s"] for d in T}):
        F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}"); tr = F.tr
        X = np.concatenate([d[H.BE] for d in tr]); mx, sx = X.mean(0), X.std(0) + 1e-6; sr = np.concatenate([d[H.BE] - d["Y"] for d in tr]).std(0) + 1e-6
        tz = []
        for d in tr:                                                  # zero-mean within each contiguous segment
            r = F.M.R[d["t"], d["s"]].copy()
            for idx in segs(d):
                r[idx] -= r[idx].mean(0)
            tz.append(r)
        sz = np.concatenate(tz).std(0) + 1e-6
        Xg, Eg, Mg = windows(tr, [d[H.BE] - d["Y"] for d in tr], acts, mx, sx, sr); Xz, Ez, Mz = windows(tr, tz, acts, mx, sx, sz)
        wins.append(dict(config=cfg, sub=s, n_windows=len(Xg), window_frames=Xg.shape[1], frac_valid=float(Mg.mean())))
        nets = {}
        for sd in SEEDS:
            gp = train(make(sd, len(acts)), Xg, Eg, Mg, 40, 2e-3, sd); zp = train(make(100 + sd, len(acts)), Xz, Ez, Mz, 40, 2e-3, 100 + sd)
            nets[sd] = ({k: v.clone() for k, v in gp.state_dict().items()}, {k: v.clone() for k, v in zp.state_dict().items()})
        for sc in ["walk x1", "one-each"]:
            acc = defaultdict(list)
            for C in S[sc]:
                tests = [d for d in F.own if all(d is not c for c in C)]; P, _, _, _ = F.predict(C, tests); Pc, _, _, _ = F.predict(C, C)
                base = {"final": P["final"], "hical-final": P["hical-final"], "raw": P["raw"]}
                for m, xs in base.items():
                    for d, x in zip(tests, xs):
                        acc[(m, -1, d["a"])].append(H.rmse(x, d["Y"]))
                cal = {d["a"] for d in C}
                Xc, Ec, Mc = windows(C, [d[H.BE] - d["Y"] for d in C], acts, mx, sx, sr)
                cz = []
                for x, d in zip(Pc["final"], C):
                    r = x - d["Y"]
                    for idx in segs(d):
                        r[idx] -= r[idx].mean(0)
                    cz.append(r)
                Xcz, Ecz, Mcz = windows(C, cz, acts, mx, sx, sz)
                for sd, (gs, zs) in nets.items():
                    g = make(sd, len(acts)); g.load_state_dict(gs)
                    pop = [d[H.BE] - infer(g, d, acts, mx, sx, sr) for d in tests]
                    ft = train(g, Xc, Ec, Mc, 30, 3e-4, 200 + sd); ftp = [d[H.BE] - infer(ft, d, acts, mx, sx, sr) for d in tests]
                    z = make(100 + sd, len(acts)); z.load_state_dict(zs); zf = train(z, Xcz, Ecz, Mcz, 30, 3e-4, 300 + sd)
                    hyb = []
                    for x, d in zip(P["final"], tests):
                        corr = np.zeros_like(x)
                        if d["a"] in cal:
                            o = infer(zf, d, acts, mx, sx, sz)
                            for idx in segs(d):
                                corr[idx] = o[idx] - o[idx].mean(0)
                        hyb.append(x - corr)
                    for m, xs in (("gru-pop", pop), ("gru-ft", ftp), ("final+nn", hyb)):
                        for d, x in zip(tests, xs):
                            acc[(m, sd, d["a"])].append(H.rmse(x, d["Y"]))
            for (m, sd, a), v in acc.items():
                rows.append(dict(config=cfg, sub=s, scheme=sc, method=m, seed=sd, act=a, rmse=float(np.mean(v))))
        print(cfg, s, "done", wins[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / cfg / "learned_fixed.csv", index=False)  # (v2: packed); pd.DataFrame(wins).to_csv(OUT / cfg / "learned_windows.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
