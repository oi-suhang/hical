# Part of the HiCal code release. Research-stage name: results_positions_20261104.py (see docs/MODULE_MAP.md).
"""Position-level result tables for the content inventory (docs/results_20261104/): HiCal inside IK on the person's
mocap-scaled body model, both datasets, from the existing eval.csv files (no recomputation).
  P1 stepwise variants: angle RMSE (18 DOF) and joint-centre error (hip, knee, ankle, toe body origins, mm), mean +- SD over
     participants, participants better than raw, and the paired step difference (previous - this) with participant bootstrap 95% CI
  P2 per joint centre (left/right averaged)      P3 per activity      P4 coordinate-task weight W
Aggregation as everywhere: participant x activity mean -> participant mean -> mean / SD over participants.
Sources: outputs/hical.positions.opencap_positions (OpenCap, 10), hical.positions.sumedipose_positions (SUMediPose, 10), sumedi_ms_full_20261104 (SUMediPose, 25).
Output docs/results_20261104/positions.md.  Usage: python -m hical.analyses.positions_table"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
from hical.preprocessing.opencap_io import boot  # noqa: E402  (seeded participant bootstrap, as tables.md)

O = Path(f"{_hp.OUT}"); DOC = Path(f"{_hp.OUT}/paper/results_20261104"); DOC.mkdir(parents=True, exist_ok=True)
SETS = [("OpenCap (n = 10)", O / "full10_20261102/eval.csv"), ("SUMediPose (n = 10)", O / "sumedi_ms_20261103/eval.csv"),
        ("SUMediPose (n = 25)", O / "sumedi_ms_full_20261104/eval.csv")]
STEPS = [("raw", "video pipeline as is (video-scaled model)"), ("MS-raw", "+ person's mocap-scaled model"),
         ("MS-pers", "+ person marker calibration"), ("MS-pers+HC W0.03", "+ HiCal coordinate tasks in IK (W 0.03)")]
EXTRA = [("MS-raw+HC W0.03", "model + HiCal, no marker calibration"), ("HiCal angles", "HiCal on angles only (no IK, no positions)")]
JOINTS = {"hip": "femur", "knee": "tibia", "ankle": "talus", "toe": "toes"}


def per_sub(d, col):
    return d.groupby(["variant", "s", "act"])[col].mean().groupby(["variant", "s"]).mean().unstack(0)


def fmt(m, sd):
    return f"{m:.2f} ± {sd:.2f}" if np.isfinite(m) else "–"


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return "–"
    lo, hi = boot(x[:, None]); return f"{x.mean():+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]"


def main():
    L = ["# Position-level results: HiCal inside IK on the person's body model", "",
         "All variants use the participant's mocap-scaled body model except `raw` (geometry held fixed so gains are attributable). "
         "Calibration = one trial per activity, LOSO. Angle = RMSE over 18 DOF (°); joint = mean distance of hip, knee, ankle and toe "
         "body origins to the mocap model's (mm). Mean ± SD over participants; step difference = previous step − this step "
         "(positive = better), participant bootstrap 95% CI.", ""]
    for name, f in SETS:
        if not f.exists():
            L += [f"## {name}", "", "_not available yet_", ""]; continue
        d = pd.read_csv(f); A, J = per_sub(d, "angle_rmse"), per_sub(d, "joint_mm"); n = len(A)
        L += [f"## {name}", "", "### P1 Stepwise", "",
              "| step | description | angle (°) | joint (mm) | better than raw: angle / joint | step Δ angle (°) | step Δ joint (mm) |", "|---|---|---|---|---|---|---|"]
        prev = None
        for v, desc in STEPS + EXTRA:
            if v not in A:
                continue
            a, j = A[v], J[v] if v in J and J[v].notna().any() else pd.Series(np.nan, index=A.index)
            nb = f"{int((a < A['raw']).sum())} / {int((j < J['raw']).sum()) if j.notna().any() else '–'}" if v != "raw" else "–"
            ref = prev if (v, desc) in STEPS else None
            da = ci(A[ref] - a) if ref else ""; dj = ci(J[ref] - j) if ref and j.notna().any() else ""
            L.append(f"| {v} | {desc} | {fmt(a.mean(), a.std())} | {fmt(j.mean(), j.std())} | {nb} | {da} | {dj} |")
            if (v, desc) in STEPS:
                prev = v
        L += ["", "### P2 Joint centres (mm, left/right averaged)", "", "| step | " + " | ".join(JOINTS) + " |", "|---|" + "---|" * len(JOINTS)]
        for v, _ in STEPS:
            cells = []
            for jn, b in JOINTS.items():
                d[jn] = d[[f"{b}_r_mm", f"{b}_l_mm"]].mean(1); x = per_sub(d, jn)[v]; cells.append(f"{x.mean():.1f}")
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        acts = list(dict.fromkeys(d.act))
        L += ["", "### P3 Per activity (angle ° / joint mm)", "", "| step | " + " | ".join(acts) + " |", "|---|" + "---|" * len(acts)]
        for v in ("raw", "MS-pers+HC W0.03"):
            g = d[d.variant == v].groupby(["act", "s"])[["angle_rmse", "joint_mm"]].mean().groupby("act").mean()
            L.append(f"| {v} | " + " | ".join(f"{g.loc[a, 'angle_rmse']:.2f} / {g.loc[a, 'joint_mm']:.1f}" for a in acts) + " |")
        ws = [v for v in A if v.startswith("MS-pers+HC W")]
        L += ["", "### P4 Coordinate-task weight W (MS-pers + HiCal)", "", "| W | angle (°) | joint (mm) |", "|---|---|---|"]
        for v in sorted(ws, key=lambda v: float(v.split("W")[1])):
            L.append(f"| {v.split('W')[1]} | {A[v].mean():.2f} | {J[v].mean():.1f} |")
        L.append("")
    (DOC / "positions.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
