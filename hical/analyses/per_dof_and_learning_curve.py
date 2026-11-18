# Part of the HiCal code release. Research-stage name: cx25_perdof_lc_20261107.py (see docs/MODULE_MAP.md).
"""Per-DOF errors (A), per-frame dumps for the waveform analysis (D), HiCal timing (F) and the training-size
learning curve (G), all with the frozen v4 method (hical.core.evaluation.Fold) and the same calibration draws as the main tables.

mode "perdof" (A, D, F): per held-out participant, schemes one-each and walk+squat (same 10 draws as cells.csv):
    per-DOF RMSE of raw and HiCal ('final') per test trial, averaged over draws per activity  -> perdof/<cfg>/<sub>.csv
    per-frame raw / HiCal / reference of every test trial for draw 0 of one-each               -> frames/<cfg>/<sub>.npz
    wall time of building the fold (all population fits incl. inner refits) and of correcting one calibration draw -> in csv
mode "lc" (G): SUMediPose only; for n in {5, 10, 15, 20} training participants drawn at random (seeded by participant and n)
    from the 24 others, refit everything on that subset and score raw / HiCal for the two schemes  -> lc/<cfg>/<n>_<sub>.csv
Every job writes its own file and is skipped when the file exists, so an interrupted run resumes where it stopped.
Usage: python -m hical.analyses.per_dof_and_learning_curve <perdof|lc> <opencap|sumedi> [workers]   (SUMEDI_SET=full for the 25-participant set)"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402

ROOT = Path(f"{_hp.OUT}/exp_20261107"); SCHEMES = ("one-each", "walk+squat"); SIZES = (5, 10, 15, 20)
_DATA = {}


def data(cfg):
    if cfg not in _DATA:
        name, loader, acts, _ = FA.CFG[cfg]
        _DATA[cfg] = (loader(), acts, H.statics("OpenCap" if name.startswith("OpenCap") else "SUMediPose"))
    return _DATA[cfg]


def score(F, cfg, s, tag, dump=None):
    rows = []; t_pred = []
    for sc, Cs in FA.main_schemes(F.own, F.acts, seed=f"{cfg}|{s}").items():
        if sc not in SCHEMES:
            continue
        acc = defaultdict(list)
        for di, C in enumerate(Cs):
            tests = [d for d in F.own if all(d is not c for c in C)]; t0 = time.time(); P, _, _, _ = F.predict(C, tests); t_pred.append(time.time() - t0)
            for m, xs in (("raw", P["raw"]), ("final", P["final"])):
                for d, x in zip(tests, xs):
                    acc[(m, d["a"])].append(np.sqrt(((x - d["Y"]) ** 2).mean(0)))
            if dump is not None and sc == "one-each" and di == 0:
                for d, xr, xf in zip(tests, P["raw"], P["final"]):
                    dump[f"{d['t']}|raw"] = xr; dump[f"{d['t']}|final"] = xf; dump[f"{d['t']}|ref"] = d["Y"]; dump[f"{d['t']}|act"] = np.array(d["a"])
                dump["calib"] = np.array([d["t"] for d in C])
        for (m, a), v in acc.items():
            rows.append(dict(config=cfg, sub=s, tag=tag, scheme=sc, method=m, act=a, **dict(zip(H.ROT, np.mean(v, 0)))))
    return rows, float(np.median(t_pred))


def job_perdof(job):
    cfg, s = job; out = ROOT / "perdof" / cfg / f"{s}.csv"
    if out.exists():
        return str(out)
    T, acts, st = data(cfg); t0 = time.time(); F = FA.Fold(T, s, acts, st, cfg); t_fit = time.time() - t0; dump = {}
    rows, t_pred = score(F, cfg, s, "all", dump)
    for r in rows:
        r.update(t_fit_s=t_fit, t_correct_s=t_pred, n_train=len(F.tsubs))
    (ROOT / "frames" / cfg).mkdir(parents=True, exist_ok=True); np.savez_compressed(ROOT / "frames" / cfg / f"{s}.npz", **dump)
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(out)
    print(time.strftime("%H:%M:%S"), "perdof", cfg, s, f"fit {t_fit:.0f}s correct {t_pred:.2f}s", flush=True); return str(out)


def job_lc(job):
    cfg, n, s = job; out = ROOT / "lc" / cfg / f"{n}_{s}.csv"
    if out.exists():
        return str(out)
    T, acts, st = data(cfg); others = sorted({d["s"] for d in T if d["s"] != s})
    keep = set(np.random.default_rng(zlib.crc32(f"lc|{cfg}|{s}|{n}".encode())).choice(others, n, replace=False)) | {s}
    t0 = time.time(); F = FA.Fold([d for d in T if d["s"] in keep], s, acts, st, cfg); t_fit = time.time() - t0
    rows, t_pred = score(F, cfg, s, f"n{n}")
    for r in rows:
        r.update(t_fit_s=t_fit, t_correct_s=t_pred, n_train=n, train=";".join(sorted(keep - {s})))
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(out)
    print(time.strftime("%H:%M:%S"), "lc", cfg, n, s, f"fit {t_fit:.0f}s", flush=True); return str(out)


def main(mode, cfg, nw):
    T, _, _ = data(cfg); subs = sorted({d["s"] for d in T}); (ROOT / ("perdof" if mode == "perdof" else "lc") / cfg).mkdir(parents=True, exist_ok=True)
    if mode == "perdof":
        fn, jobs = job_perdof, [(cfg, s) for s in subs if not (ROOT / "perdof" / cfg / f"{s}.csv").exists()]
    else:
        fn, jobs = job_lc, [(cfg, n, s) for n in sorted(SIZES, reverse=True) for s in subs if not (ROOT / "lc" / cfg / f"{n}_{s}.csv").exists()]
    print(time.strftime("%H:%M:%S"), mode, cfg, "jobs left", len(jobs), flush=True)
    if nw > 1 and jobs:
        with ProcessPoolExecutor(nw) as ex:
            for f in as_completed([ex.submit(fn, j) for j in jobs]):
                f.result()
    else:
        for j in jobs:
            fn(j)
    print(time.strftime("%H:%M:%S"), mode, cfg, "COMPLETE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
