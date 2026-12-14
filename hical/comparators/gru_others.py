# Part of the HiCal code release. Research-stage name: review_gru_others_20261209.py (see docs/MODULE_MAP.md).
"""Added in December 2026: personally fine-tuned GRU for the 'all other activities' scheme of
Supplementary Table S3, which was not computed before ("--" cells).  The target activity is never calibrated; the calibration set is
one trial of every other activity.  Draws are identical to hical.core.evaluation (unseen block, seed '<cfg>|<sub>|unseen|<target>|others',
at most 10 draws).  The GRU, its population training and its personal fine-tuning are those of hical.comparators.gru_finetuned
(packed bi-GRU 2x64 per direction, 2-s windows, seeds 0-2, 40 population epochs lr 2e-3, 30 fine-tune epochs lr 3e-4, all weights).
No Fold is built: our method's values for this scheme are already in unseen.csv.
Env: SUMEDI_SET=full for the 25-participant SUMediPose run, FA_WORKERS (participants in parallel; <=2 on the 4 GB GPU).
Output: <FA.OUT>/<cfg>/learned_others.csv  (config, sub, target, scheme='others', method gru-pop|gru-ft, seed, rmse)
Usage: python -m hical.comparators.gru_others <opencap|sumedi> [sub ...]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.comparators.gru as E  # noqa: E402
import hical.comparators.gru_ensemble as G  # noqa: E402
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

_DATA = {}


def _sub(job):
    cfg, s = job; t0 = time.time()
    if cfg not in _DATA:
        _, loader, acts, _ = FA.CFG[cfg]; _DATA[cfg] = (loader(), acts)
    T, acts = _DATA[cfg]
    tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]; by = {a: [d for d in own if d["a"] == a] for a in acts}
    pops = {}
    for sd in E.SEEDS:
        mx, sx, sr = G.nets_for(tr, acts, sd, 40)
        Xg, Eg, Mg = E.windows(tr, [d[H.BE] - d["Y"] for d in tr], acts, mx, sx, sr)
        g = E.train(E.make(sd, len(acts)), Xg, Eg, Mg, 40, 2e-3, sd)
        pops[sd] = ({k: v.clone() for k, v in g.state_dict().items()}, (mx, sx, sr))
    rows = []
    for at in acts:
        if not by[at]:
            continue
        oth = [a for a in acts if a != at and by[a]]
        if not oth:  # e.g. SUMediPose S2 has only squat-jump video: no other activity to calibrate on
            continue
        Cs = [list(c) for c in itertools.product(*[by[a] for a in oth])]
        r2 = np.random.default_rng(zlib.crc32(f"{cfg}|{s}|unseen|{at}|others".encode()))
        Cs = [Cs[i] for i in r2.choice(len(Cs), min(10, len(Cs)), replace=False)]
        for sd, (gst, (mx, sx, sr)) in pops.items():
            g = E.make(sd, len(acts)); g.load_state_dict(gst)
            pop = np.mean([H.rmse(d[H.BE] - E.infer(g, d, acts, mx, sx, sr), d["Y"]) for d in by[at]])
            rows.append(dict(config=cfg, sub=s, target=at, scheme="others", method="gru-pop", seed=sd, rmse=float(pop)))
            ft = []
            for C in Cs:
                tests = [d for d in by[at] if all(d is not c for c in C)]
                f = E.make(sd, len(acts)); f.load_state_dict(gst)
                Xc, Ec, Mc = E.windows(C, [d[H.BE] - d["Y"] for d in C], acts, mx, sx, sr)
                f = E.train(f, Xc, Ec, Mc, 30, 3e-4, 200 + sd)
                ft.append(np.mean([H.rmse(d[H.BE] - E.infer(f, d, acts, mx, sx, sr), d["Y"]) for d in tests]))
            rows.append(dict(config=cfg, sub=s, target=at, scheme="others", method="gru-ft", seed=sd, rmse=float(np.mean(ft)), n_draws=len(Cs)))
    pd.DataFrame(rows).to_csv(_part(cfg, s), index=False)  # per-participant save, so a crash loses nothing
    print(cfg, s, "done", round((time.time() - t0) / 60, 1), "min", flush=True)
    return rows


def _part(cfg, s):
    d = FA.OUT / cfg / "learned_others_parts"; d.mkdir(parents=True, exist_ok=True); return d / f"{s}.csv"


def run(cfg, subs=None):
    from concurrent.futures import ProcessPoolExecutor
    _, loader, _, _ = FA.CFG[cfg]; subs = subs or sorted({d["s"] for d in loader()}); jobs = [(cfg, s) for s in subs if not _part(cfg, s).exists()]
    nw = int(os.environ.get("FA_WORKERS", "1"))
    if nw > 1:
        with ProcessPoolExecutor(nw) as ex:
            res = list(ex.map(_sub, jobs))
    else:
        res = [_sub(j) for j in jobs]
    out = FA.OUT / cfg / ("learned_others.csv" if len(subs) > 1 else f"learned_others_{subs[0]}.csv")
    parts = [pd.read_csv(_part(cfg, s)) for s in subs if _part(cfg, s).exists() and _part(cfg, s).stat().st_size > 2]
    pd.concat(parts, ignore_index=True).to_csv(out, index=False); print("saved", out, len(parts), "participants", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or None)
