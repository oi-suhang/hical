"""Run every step of the paper in order: one command instead of the individual module calls.

  1 OpenCap: video keypoints -> marker enhancer -> inverse kinematics
  2 SUMediPose: download, 2-D detection (GPU), triangulation, then hical.pipelines.sumedipose_full (IK, positions, evaluation)
  3 main evaluation and comparators (OpenCap; SUMediPose with SUMEDI_SET=full)
  4 offset components, GRU for uncalibrated targets, attribution tables and the numbers quoted in the text
  5 second pipeline configurations, segment positions, per-DOF errors, timing, learning curve, tuned Seq2Seq, reference ranges
  6 figures of the manuscript (<OUT>/paper/manuscript_figures)
Each module is started as `python -m <module>` with the interpreter PY_MAIN; the run stops at the first failing module.
Output of every module is appended to <OUT>/reproduce.log.
Usage: python -m hical.pipelines.reproduce [first step] [last step] [--dry-run]
       e.g. `... reproduce 3` runs steps 3-6, `... reproduce 4 4` only step 4, `--dry-run` only lists the commands."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import subprocess
import sys
import time
from pathlib import Path

FULL = {"SUMEDI_SET": "full"}
OUT = Path(_hp.OUT)
DET = OUT / "sumedi" / "detect_full_20261104.log"     # hical.pipelines.sumedipose_full waits for "ALL DONE" in this log
# step -> [(module and arguments, extra environment, file that receives stdout or None)]
STEPS = {
    1: [("hical.preprocessing.opencap_video_ik", {}, None), ("hical.preprocessing.opencap_v03_ik", {}, None),
        ("hical.preprocessing.opencap_v01_ik", {}, None), ("hical.preprocessing.opencap_scaled_models_run", {}, None),
        ("hical.preprocessing.opencap_v01_released_ik", {}, None)],
    2: [("hical.preprocessing.sumedipose_download", {}, None), ("hical.preprocessing.sumedipose_detect", {}, DET),
        ("hical.preprocessing.sumedipose_triangulate", {}, None), ("hical.pipelines.sumedipose_full", {}, None)],
    3: [("hical.core.evaluation opencap", {}, None), ("hical.comparators.carstensen_methcomp opencap", {}, None),
        ("hical.comparators.constant_offsets opencap", {}, None), ("hical.comparators.carstensen2004_personal opencap", {}, None),
        ("hical.comparators.carstensen2004_personal sumedi", FULL, None), ("hical.comparators.seq2seq opencap", {}, None),
        ("hical.comparators.seq2seq sumedi", FULL, None), ("hical.comparators.gru_comparators opencap", {}, None),
        ("hical.comparators.gru_finetuned sumedi", FULL, None), ("hical.analyses.by_target", {}, None),
        ("hical.figures.result_tables", {"PAPER_SU": "full"}, None)],
    4: [("hical.analyses.offset_components opencap", {}, None), ("hical.analyses.offset_components sumedi", FULL, None),
        ("hical.comparators.gru_others opencap", {}, None), ("hical.comparators.gru_others sumedi", FULL, None),
        ("hical.analyses.attribution_tables", {}, None), ("hical.analyses.attribution_summary", {}, None)],
    5: [("hical.core.evaluation opencap_v01", {}, None), ("hical.pipelines.sumedipose_3cam", {}, None),
        ("hical.positions.opencap_positions all", {}, None), ("hical.analyses.positions_table", {}, None),
        ("hical.pipelines.extra_experiments cpu", {}, None), ("hical.pipelines.extra_experiments gpu", {}, None),
        ("hical.analyses.supplementary_summary", {}, None), ("hical.analyses.reference_ranges", {}, None)],
    6: [("hical.figures.make_paper", {}, None)],
}


def main(argv):
    dry = "--dry-run" in argv; nums = [int(a) for a in argv if a.isdigit()]
    first = nums[0] if nums else 1; last = nums[1] if len(nums) > 1 else max(STEPS)
    OUT.mkdir(parents=True, exist_ok=True); log = OUT / "reproduce.log"
    for step in [s for s in sorted(STEPS) if first <= s <= last]:
        for cmd, env, stdout in STEPS[step]:
            pre = " ".join(f"{k}={v}" for k, v in env.items())
            line = f"[step {step}] {pre + ' ' if pre else ''}python -m {cmd}" + (f" > {stdout}" if stdout else "")
            print(line, flush=True)
            if dry:
                continue
            t0 = time.time()
            with open(log, "a", encoding="utf-8") as lf:
                lf.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n"); lf.flush()
                if stdout:
                    Path(stdout).parent.mkdir(parents=True, exist_ok=True)
                with (open(stdout, "w", encoding="utf-8") if stdout else lf) as so:
                    r = subprocess.run([_hp.PY_MAIN, "-m", *cmd.split()], cwd=_hp.REPO, stdout=so, stderr=lf,
                                       env=dict(os.environ, PYTHONIOENCODING="utf-8", **env))
            print(f"    exit {r.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
            if r.returncode:
                sys.exit(f"stopped: `{cmd}` failed (see {log}); continue later with: python -m hical.pipelines.reproduce {step}")
    print("done" if not dry else "dry run: nothing was executed")


if __name__ == "__main__":
    main(sys.argv[1:])
