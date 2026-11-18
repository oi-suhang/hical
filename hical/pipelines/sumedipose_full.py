# Part of the HiCal code release. Research-stage name: run_sumedi_full_20261104.py (see docs/MODULE_MAP.md).
"""Overnight driver: SUMediPose full set (all subjects with C2+C3 video, A1/A3/A8, D1-D3), no SynthPose.
Waits for the 2-D detection (hical.preprocessing.sumedipose_detect, log outputs/sumedi/detect_full_20261104.log) to finish, then runs with
env SUMEDI_SET=full, each step logged to outputs/sumedi_full_20261104_driver.log:
  1 triangulation of the new trials with the existing camera poses        hical.preprocessing.sumedipose_triangulate_full
  2 mocap markers + IK, v0.3 enhancer, video scaling + IK                    hical.preprocessing.sumedipose_ik
  3 walk: 1-s restart IK windows (hical.preprocessing.sumedipose_walk_ik.job, W = 1)
  4 fixed-geometry pipeline on the mocap-scaled (aligned) body model: HiCal LOSO, marker calibration, IK variants, evaluation
                                                                              hical.positions.sumedipose_positions all
  5 arm best variant on the same aligned model: arm markers in the calibration + gross-error gate (hical.positions.arms all),
    arm IK weight x5 (hical.positions.arm_ik.ik_job / eval_job with VARS = [A+G w5])
  6 frozen HiCal v4 on the full set (hical.core.evaluation sumedi -> outputs/final_sumedi_full_20261104/sumedi)
  7-10 paper comparators on the same draws: Carstensen faithful (cx18c), constant baselines, tables by target (GRU comparators skipped);
  11-13 stage gains, population-term selection, quadratic-term variants (supplementary items)
Steps that are already done are skipped by the scripts themselves (existing outputs are kept).  Usage: python -m hical.pipelines.sumedipose_full [first step, default 1]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import subprocess
import sys
import time
from pathlib import Path

PY = f"{_hp.PY_MAIN}"; ROOT = Path(f"{_hp.REPO}"); O = Path(_hp.OUT)
LOG = O / "sumedi_full_20261104_driver.log"; DET = O / "sumedi/detect_full_20261104.log"
ENV = dict(os.environ, SUMEDI_SET="full", PYTHONIOENCODING="utf-8")
S4 = f"""
import sys; sys.path.insert(0, '{_hp.REPO}')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hical.preprocessing.sumedipose_walk_ik as S
jobs = [(s, tr, 1.0) for s in S.C5.SUBS for tr in ('A1D1', 'A1D2') if Path(f'{{S.IK}}/S{{s}}/{{tr}}_video_2cam.trc').exists()]
if __name__ == '__main__':
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(S.job, jobs):
            print('done', *r, flush=True)
"""
ARM = f"""
import os, sys; sys.path.insert(0, '{_hp.REPO}')
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import hical.positions.arms as AG, hical.positions.arm_ik as AI
AI.VARS = ['A+G w5']
if __name__ == '__main__':
    AG.main('all')
    jobs = [('SUMediPose', s, tr) for s in AG.D('SUMediPose')['subs'] for tr in AG.meta('SUMediPose', s)['tests']]
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(AI.ik_job, [j + ('A+G w5',) for j in jobs]))
    with ProcessPoolExecutor(6) as ex:
        df = pd.DataFrame(list(ex.map(AI.eval_job, [j + (v,) for j in jobs for v in ['floor', 'A+G', 'A+G w5']])))
    df.to_csv(AG.OUT / 'ik_eval.csv', index=False)
    cols = ['shoulder_mm', 'elbow_mm', 'wrist_mm', 'arm_joint_mm', 'leg_joint_mm', 'angle_rmse', 'arm_dir_deg']
    g = df.groupby(['variant', 's', 'act'])[cols].mean().groupby(['variant', 's']).mean().groupby('variant').mean()
    print(g.round(2).to_string()); g.round(2).to_csv(AG.OUT / 'ik_summary.csv')
"""


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


FROM = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def run(name, args, cwd):
    if int(name.split()[0]) < FROM:
        return
    log(f"START {name}"); t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        r = subprocess.run(args, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    log(f"END {name} exit {r.returncode} after {(time.time() - t0) / 60:.1f} min")
    if r.returncode != 0:
        log("STOPPED: fix the failing step and rerun this driver (finished outputs are reused)"); sys.exit(r.returncode)


if __name__ == "__main__":
    log(f"driver started from step {FROM}, waiting for the 2-D detection")
    while "ALL DONE" not in DET.read_text(encoding="utf-8", errors="ignore"):
        time.sleep(60)
    run("1 triangulation", [PY, "-m", "hical.preprocessing.sumedipose_triangulate_full"], ROOT)
    run("2 mocap + enhancer + IK", [PY, "-m", "hical.preprocessing.sumedipose_ik"], ROOT)
    run("3 walk restarts", [PY, "-c", S4], ROOT)
    run("4 fixed-geometry pipeline", [PY, "-m", "hical.positions.sumedipose_positions", "all"], ROOT)
    run("5 arm best variant", [PY, "-c", ARM], ROOT)
    run("6 frozen HiCal v4", [PY, "-m", "hical.core.evaluation", "sumedi"], ROOT)
    run("7 Carstensen faithful", [PY, "-m", "hical.comparators.carstensen_methcomp", "sumedi"], ROOT)
    run("8 constant baselines", [PY, "-m", "hical.comparators.constant_offsets", "sumedi"], ROOT)
    # step 9 (learned GRU comparators, hical.comparators.gru_comparators) skipped on the full set: too slow
    run("10 tables by target", [PY, "-m", "hical.analyses.by_target"], ROOT)
    run("11 stage gains", [PY, "-m", "hical.analyses.stage_gains", "sumedi"], ROOT)
    run("12 population-term selection", [PY, "-m", "hical.analyses.population_selection", "sumedi"], ROOT)
    run("13 quadratic-term variants", [PY, "-m", "hical.analyses.quadratic_variants", "sumedi"], ROOT)
    log("ALL STEPS DONE")
