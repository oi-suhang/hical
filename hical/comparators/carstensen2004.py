# Part of the HiCal code release. Research-stage name: cx18d_carstensen2004_20261106.py (see docs/MODULE_MAP.md).
"""Carstensen (2004, Biostatistics 5:399-413) linear conversion between methods, fitted by the original
alternating-regression algorithm (MethComp::AltReg, ported in hical.comparators.altreg and checked against R), as a published comparator.
Mapping to the method-comparison design, per DOF and per held-out participant (fitted on the other participants only):
  method 0 = video pipeline, method 1 = mocap;
  item = a block of K = 5 consecutive frames of one training trial (blocks never cross a discontinuity, e.g. the SUMediPose
         front-facing walking segments; every STRIDE-th block is used);
  replicate = frame position within the block, linked across methods (both systems record the same instant), so the model's
         item x replicate effect a_ir absorbs the change of the true angle within the block;
  model y_mir = alpha_m + beta_m (mu_i + a_ir + c_mi) + e_mir (linked = TRUE, MxI = TRUE).
  Start: mu_i = item means over methods and replicates (Carstensen 2004, Sec. 3.1 step 1; MethComp's method-specific start
  stops at the identity conversion on these data); convergence criterion and its default eps = 0.001 as in MethComp
  (env ALTREG_EPS for the sensitivity check).
Prediction as in Carstensen (2004, eq. 4.1): E(mocap | video) = alpha_10 + beta_10 * video  (population conversion; the
paper's predictor uses no data of the new item, so no calibration trials are used).  Scored on the SAME calibration draws and
test trials as the main tables (hical.core.evaluation.main_schemes, seed '<cfg>|<sub>').
Output: <FA.OUT>/<cfg>/carst2004<suffix>.csv (suffix _eps<eps> when ALTREG_EPS is set) (cells format, method 'carst-2004') and carst2004_params.csv (alpha, beta, sd.pred per
fold and DOF).  Usage: python -m hical.comparators.carstensen2004 <opencap|sumedi> [workers]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.altreg as AR  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

K, STRIDE, MAXIT = 5, 2, 1000; EPS = float(os.environ.get("ALTREG_EPS", "0.001")); ND = H.ND; _DATA = {}


def blocks(trials):
    """(Ni, 2, K, ND) array of K-frame blocks: [:, 0] video, [:, 1] mocap."""
    out = []
    for d in trials:
        seg = d.get("seg", np.zeros(len(d["Y"]), int)); X, Y = d[H.BE], d["Y"]
        for g in np.unique(seg):
            ii = np.where(seg == g)[0]
            nb = len(ii) // K
            for b in range(0, nb, STRIDE):
                jj = ii[b * K:(b + 1) * K]
                out.append(np.stack([X[jj], Y[jj]]))
    return np.array(out)


def _sub(job):
    cfg, s = job
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]
    tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]
    B = blocks(tr); par = []
    for j in range(ND):
        r = AR.altreg_bal(B[:, :, :, j], linked=True, MxI=True, maxiter=MAXIT, eps=EPS, init="paper")
        cv = r["Conv"][(1, 0)]; par.append((cv["alpha"], cv["beta"], cv["sd_pred"], r["iterations"], r["crit"]))
    a = np.array([p[0] for p in par]); b = np.array([p[1] for p in par])
    rows = []
    for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
        acc = defaultdict(list)
        for C in Cs:
            for d in [d for d in own if all(d is not c for c in C)]:
                acc[d["a"]].append(H.rmse(a + b * d[H.BE], d["Y"]))
        rows += [dict(config=cfg, sub=s, scheme=sc, method="carst-2004", act=k, rmse=float(np.mean(v))) for k, v in acc.items()]
    prm = [dict(config=cfg, sub=s, dof=j, alpha=p[0], beta=p[1], sd_pred=p[2], iterations=p[3], crit=p[4], n_items=len(B)) for j, p in enumerate(par)]
    print(cfg, s, "done", len(B), "items; beta range", round(float(b.min()), 3), round(float(b.max()), 3), flush=True)
    return rows, prm


def run(cfg, nw):
    _, loader, _, _ = FA.CFG[cfg]; subs = sorted({d["s"] for d in loader()}); jobs = [(cfg, s) for s in subs]
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    suf = "" if "ALTREG_EPS" not in os.environ else f"_eps{os.environ['ALTREG_EPS']}"
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(FA.OUT / cfg / f"carst2004{suf}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(FA.OUT / cfg / f"carst2004{suf}_params.csv", index=False)
    print("saved", FA.OUT / cfg / f"carst2004{suf}.csv")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
