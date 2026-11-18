# Part of the HiCal code release. Research-stage name: check_donahue_style_20261106.py (see docs/MODULE_MAP.md).
"""Donahue et al. 2026 bias correction applied as published to our data, next to the variants in Table 1.
Donahue (arXiv 2601.22412, Sec. II-E3): per joint angle, bias = mean(marker-based - prediction) per trial, averaged per participant,
subtracted from the predictions; the bias comes from the SAME trials that are then evaluated.
  raw            : uncorrected
  donahue-asis   : x - per-participant mean of trial-mean errors over ALL of the participant's trials (evaluated trials included)
  oracle-trial   : x - the trial's own mean error (Table 1 constant-offset bound)
All trials scored, paper-style aggregation (trial -> activity -> participant -> mean). Table 1's 'personal bias correction' row
estimates the same constant from separate calibration trials instead (hical.comparators.constant_offsets).
Usage: python -m hical.comparators.donahue_check"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys

import numpy as np

os.environ["SUMEDI_SET"] = "full"; sys.path.insert(0, f"{_hp.REPO}")
import hical.core.model as H  # noqa: E402


def agg(rows):
    by = {}
    for s, a, v in rows:
        by.setdefault(s, {}).setdefault(a, []).append(v)
    return np.mean([np.mean([np.mean(v) for v in d.values()]) for d in by.values()])


for name, T in [("OpenCap", H.load_opencap()), ("SUMediPose", H.load_sumedi())]:
    R = {"raw": [], "donahue-asis": [], "oracle-trial": []}
    for s in sorted({d["s"] for d in T}):
        own = [d for d in T if d["s"] == s]
        bias = np.mean([(d[H.BE] - d["Y"]).mean(0) for d in own], 0)
        for d in own:
            R["raw"].append((s, d["a"], H.rmse(d[H.BE], d["Y"])))
            R["donahue-asis"].append((s, d["a"], H.rmse(d[H.BE] - bias, d["Y"])))
            R["oracle-trial"].append((s, d["a"], H.rmse(d[H.BE] - (d[H.BE] - d["Y"]).mean(0), d["Y"])))
    print(name, {k: round(float(agg(v)), 2) for k, v in R.items()}, "participants", len({d['s'] for d in T}), flush=True)
