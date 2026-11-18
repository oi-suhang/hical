# Part of the HiCal code release. Research-stage name: cx16g_ensemble_weights_20261021.py (see docs/MODULE_MAP.md).
"""Does the extra personal residual net matter in the ensemble, and what are the optimal mixing weights?
Same Fold / draws / packed bi-GRU recipe as cx16e/f; schemes walk x1 and one-each; 3 outer seeds.
Outer-evaluated predictors (per draw, per seed):
  final, final+nn, gru-ft                         (as before)
  ens-simple   = 0.5 final + 0.5 gru-ft            (reviewer's key control)
  ens-nn       = 0.5 final+nn + 0.5 gru-ft          (cx16f ensemble)
  gru-pair     = 0.5 gru-ft(seed i) + 0.5 gru-ft(seed j), all 3 pairs (same number of networks as ens-nn; generic-ensemble control)
  nn-pair      = 0.5 final+nn(i) + 0.5 final+nn(j), all 3 pairs
  w-act-{simple,nn} / w-dof-{simple,nn} : learned weight w on the HiCal side (w*HiCal-branch + (1-w)*gru-ft), per activity or per
                 activity x DOF, chosen by INNER LOSO over the training subjects: for each inner subject a population GRU and a zero-mean
                 residual net are re-trained WITHOUT that subject (seed 7, 30 epochs), fine-tuned on that subject's calibration draw, and
                 combined with the inner Final model (F.M2) -> weight grid 0, 0.1, ..., 1 minimising inner MSE. No test data used.
Saved: per-trial x DOF MSE / bias^2 / variance (consistent decomposition), learned weights, and per (sub, act, DOF, w) test MSE sums for
a DESCRIPTIVE oracle weight analysis (not deployable).  Usage: python -m hical.comparators.gru_ensemble <opencap|sumedi>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.gru as E  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/final"); WG = np.round(np.arange(0, 1.01, 0.1), 2); SCH = ["walk x1", "one-each"]


def zm_seg(r, d):
    r = r.copy()
    for idx in E.segs(d):
        r[idx] -= r[idx].mean(0)
    return r


def nets_for(rows, acts, seed, epochs):
    X = np.concatenate([d[H.BE] for d in rows]); mx, sx = X.mean(0), X.std(0) + 1e-6
    sr = np.concatenate([d[H.BE] - d["Y"] for d in rows]).std(0) + 1e-6
    return mx, sx, sr


def personal_preds(F_model, Rmap, rows, C, tests, final_tests, final_cal, acts, seed, epochs, gstate=None, zstate=None, norms=None):
    """returns gru-ft and final+nn predictions for tests (one seed)."""
    mx, sx, sr, sz = norms
    g = E.make(seed, len(acts)); g.load_state_dict(gstate); Xc, Ec, Mc = E.windows(C, [d[H.BE] - d["Y"] for d in C], acts, mx, sx, sr)
    g = E.train(g, Xc, Ec, Mc, 30, 3e-4, 200 + seed)
    z = E.make(100 + seed, len(acts)); z.load_state_dict(zstate)
    Xz, Ez, Mz = E.windows(C, [zm_seg(x - d["Y"], d) for x, d in zip(final_cal, C)], acts, mx, sx, sz); z = E.train(z, Xz, Ez, Mz, 30, 3e-4, 300 + seed)
    cal = {d["a"] for d in C}
    gft = [d[H.BE] - E.infer(g, d, acts, mx, sx, sr) for d in tests]
    hnn = [x - (zm_seg(E.infer(z, d, acts, mx, sx, sz), d) if d["a"] in cal else 0) for x, d in zip(final_tests, tests)]
    return gft, hnn


def pop_nets(rows, Rmap, acts, seed, epochs):
    mx, sx, sr = nets_for(rows, acts, seed, epochs)
    tz = [zm_seg(Rmap[d["t"], d["s"]], d) for d in rows]; sz = np.concatenate(tz).std(0) + 1e-6
    Xg, Eg, Mg = E.windows(rows, [d[H.BE] - d["Y"] for d in rows], acts, mx, sx, sr); Xz, Ez, Mz = E.windows(rows, tz, acts, mx, sx, sz)
    g = E.train(E.make(seed, len(acts)), Xg, Eg, Mg, epochs, 2e-3, seed); z = E.train(E.make(100 + seed, len(acts)), Xz, Ez, Mz, epochs, 2e-3, 100 + seed)
    return {k: v.clone() for k, v in g.state_dict().items()}, {k: v.clone() for k, v in z.state_dict().items()}, (mx, sx, sr, sz)


def mse_dof(x, y):
    return ((x - y) ** 2).mean(0)


def run(cfg):
    name, loader, acts, _ = FA.CFG[cfg]; T = loader(); ev, dec, wts, orc = [], [], [], []
    for s in sorted({d["s"] for d in T}):
        F = FA.Fold(T, s, acts, {}, cfg); S = FA.main_schemes(F.own, acts, seed=f"{cfg}|{s}"); tr = F.tr
        # ---------- inner LOSO for weights (nets re-trained without the inner subject) ----------
        sse = {(sc, pair): defaultdict(lambda: np.zeros((len(WG), H.ND))) for sc in SCH for pair in ("simple", "nn")}
        for s2, M2 in F.M2.items():
            rest = [d for d in tr if d["s"] != s2]; own2 = [d for d in tr if d["s"] == s2]
            gst, zst, norms = pop_nets(rest, M2.R, acts, 7, 30)
            for sc in SCH:
                comp = ("walk",) if sc == "walk x1" else tuple(a for a in acts if any(d["a"] == a for d in own2))
                C2 = FA.pick(own2, comp, np.random.default_rng(zlib.crc32(f"{cfg}|{s}|wt|{sc}|{s2}".encode())))
                if not C2:
                    continue
                tests2 = [d for d in own2 if all(d is not c for c in C2)]
                if not tests2:
                    continue
                w_st = F.inner(tuple(d["a"] for d in C2))[0]
                P2 = M2.predict(C2, tests2); P2c = M2.predict(C2, C2)                  # inner centre = the same Q branch as the outer Final
                fin = [w_st[d["a"]] * h + (1 - w_st[d["a"]]) * c for d, h, c in zip(tests2, F.Q2[s2].predict(C2, tests2), P2["carstensen"])]
                finc = [w_st[d["a"]] * h + (1 - w_st[d["a"]]) * c for d, h, c in zip(C2, F.Q2[s2].predict(C2, C2), P2c["carstensen"])]
                gft, hnn = personal_preds(M2, M2.R, rest, C2, tests2, fin, finc, acts, 7, 30, gst, zst, norms)
                for d, f_, h_, g_ in zip(tests2, fin, hnn, gft):
                    for pair, hb in (("simple", f_), ("nn", h_)):
                        sse[(sc, pair)][d["a"]] += np.stack([mse_dof(w * hb + (1 - w) * g_, d["Y"]) for w in WG])
        W = {}
        for (sc, pair), dct in sse.items():
            for a in acts:
                if a in dct and dct[a].any():
                    W[(sc, pair, "act", a)] = np.full(H.ND, WG[int(np.argmin(dct[a].mean(1)))])
                    W[(sc, pair, "dof", a)] = WG[np.argmin(dct[a], 0)]
                else:
                    W[(sc, pair, "act", a)] = W[(sc, pair, "dof", a)] = np.full(H.ND, 0.5)
        for (sc, pair, lv, a), w in W.items():
            wts.append(dict(config=cfg, sub=s, scheme=sc, pair=pair, level=lv, act=a, **{f"w_{c}": x for c, x in zip(H.ROT, w)}))
        # ---------- outer evaluation, 3 seeds ----------
        pops = {sd: pop_nets(tr, F.M.R, acts, sd, 40) for sd in E.SEEDS}
        for sc in SCH:
            for di, C in enumerate(S[sc]):
                tests = [d for d in F.own if all(d is not c for c in C)]; P, _, _, _ = F.predict(C, tests); Pc, _, _, _ = F.predict(C, C)
                preds = {}
                for sd, (gst, zst, norms) in pops.items():
                    preds[("gru-ft", sd)], preds[("final+nn", sd)] = personal_preds(F.M, F.M.R, tr, C, tests, P["final"], Pc["final"], acts, sd, 40, gst, zst, norms)
                for i, d in enumerate(tests):
                    out = {("final", -1): P["final"][i]}
                    for sd in E.SEEDS:
                        g_, h_ = preds[("gru-ft", sd)][i], preds[("final+nn", sd)][i]; f_ = P["final"][i]
                        out[("gru-ft", sd)] = g_; out[("final+nn", sd)] = h_
                        out[("ens-simple", sd)] = 0.5 * f_ + 0.5 * g_; out[("ens-nn", sd)] = 0.5 * h_ + 0.5 * g_
                        for lv in ("act", "dof"):
                            out[(f"w-{lv}-simple", sd)] = W[(sc, "simple", lv, d["a"])] * f_ + (1 - W[(sc, "simple", lv, d["a"])]) * g_
                            out[(f"w-{lv}-nn", sd)] = W[(sc, "nn", lv, d["a"])] * h_ + (1 - W[(sc, "nn", lv, d["a"])]) * g_
                        for w in WG:
                            orc.append(dict(config=cfg, sub=s, scheme=sc, draw=di, seed=sd, act=d["a"], t=d["t"], w=w,
                                            **{f"simple_{c}": v for c, v in zip(H.ROT, mse_dof(w * f_ + (1 - w) * g_, d["Y"]))},
                                            **{f"nn_{c}": v for c, v in zip(H.ROT, mse_dof(w * h_ + (1 - w) * g_, d["Y"]))}))
                    for k, (i1, i2) in enumerate(itertools.combinations(E.SEEDS, 2)):
                        out[("gru-pair", k)] = 0.5 * (preds[("gru-ft", i1)][i] + preds[("gru-ft", i2)][i])
                        out[("nn-pair", k)] = 0.5 * (preds[("final+nn", i1)][i] + preds[("final+nn", i2)][i])
                    for (m, sd), x in out.items():
                        e = x - d["Y"]; mu = e.mean(0)
                        ev.append(dict(config=cfg, sub=s, scheme=sc, draw=di, method=m, seed=sd, act=d["a"], t=d["t"], rmse=H.rmse(x, d["Y"])))
                        dec.append(dict(config=cfg, sub=s, scheme=sc, draw=di, method=m, seed=sd, act=d["a"], t=d["t"],
                                        **{f"mse_{c}": v for c, v in zip(H.ROT, (e ** 2).mean(0))}, **{f"b2_{c}": v for c, v in zip(H.ROT, mu ** 2)},
                                        **{f"var_{c}": v for c, v in zip(H.ROT, e.var(0))}))
        print(cfg, s, "done", flush=True)
    od = OUT / cfg
    pd.DataFrame(ev).to_csv(od / "ens_eval.csv", index=False); pd.DataFrame(dec).to_csv(od / "ens_decomp.csv.gz", index=False)
    pd.DataFrame(wts).to_csv(od / "ens_weights.csv", index=False); pd.DataFrame(orc).to_csv(od / "ens_oracle_mse.csv.gz", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
