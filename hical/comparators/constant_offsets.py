# Part of the HiCal code release. Research-stage name: const_baseline_20261027.py (see docs/MODULE_MAP.md).
"""Pure per-participant constant-subtraction baselines (Donahue et al. 2026 style), no population term, on the SAME calibration
draws and test trials as the final run (hical.core.evaluation.main_schemes, seed '<cfg>|<sub>'):
  const-person : x - mean over calibration trials of the trial-mean error (one constant per DOF, shared by all activities)
  const-act    : as const-person, but a calibrated activity uses the mean of its own calibration trials (uncalibrated -> const-person)
No calibration -> raw. Output: outputs/final/<cfg>/const_baseline.csv (cells format: config, sub, scheme, method, act, rmse).
Usage: python -m hical.comparators.constant_offsets <opencap|sumedi>"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.evaluation as FA  # noqa: E402
import hical.core.model as H  # noqa: E402


def run(cfg):
    _, loader, acts, _ = FA.CFG[cfg]; T = loader(); cells = []
    for s in sorted({d["s"] for d in T}):
        own = [d for d in T if d["s"] == s]
        for sc, Cs in FA.main_schemes(own, acts, seed=f"{cfg}|{s}").items():
            acc = defaultdict(list)
            for C in Cs:
                tests = [d for d in own if all(d is not c for c in C)]
                em = {id(c): (c[H.BE] - c["Y"]).mean(0) for c in C}
                cp = np.mean(list(em.values()), 0) if C else np.zeros(H.ND)
                ca = {a: np.mean([em[id(c)] for c in C if c["a"] == a], 0) for a in {c["a"] for c in C}}
                for d in tests:
                    acc[("raw", d["a"])].append(H.rmse(d[H.BE], d["Y"]))
                    acc[("const-person", d["a"])].append(H.rmse(d[H.BE] - cp, d["Y"]))
                    acc[("const-act", d["a"])].append(H.rmse(d[H.BE] - ca.get(d["a"], cp), d["Y"]))
            for (m, a), v in acc.items():
                cells.append(dict(config=cfg, sub=s, scheme=sc, method=m, act=a, rmse=float(np.mean(v))))
    out = FA.OUT / cfg / "const_baseline.csv"; pd.DataFrame(cells).to_csv(out, index=False); print("saved", out)


if __name__ == "__main__":
    run(sys.argv[1])
