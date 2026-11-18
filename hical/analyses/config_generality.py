# Part of the HiCal code release. Research-stage name: cx18_config_generality_20261020.py (see docs/MODULE_MAP.md).
"""Configuration generality of the final method (also a second check of the post-hoc data gate):
OpenCap with the v0.1 marker enhancer (instead of v0.3), SUMediPose with 3 cameras (C1+C2+C3; walk from video-only 1-s restarts).
Same LOSO / schemes / comparators as cx14."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, f"{_hp.REPO}")
import hical.analyses.comparison_hical_rs as C14  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx18")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.concat([C14.run("OpenCap-v0.1", H.load_opencap(be="v0.1"), H.OC_ACTS, {}),
                   C14.run("SUMediPose-3cam", H.load_sumedi(cs="3cam"), H.SU_ACTS, {})])
    D.to_csv(OUT / "cx18_cells.csv", index=False); C14.report(D)
