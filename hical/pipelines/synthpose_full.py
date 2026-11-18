# Part of the HiCal code release. Research-stage name: run_synth_full_20261105.py (see docs/MODULE_MAP.md).
"""Driver for SynthPose end-to-end on all 25 SUMediPose participants (env SUMEDI_SET=full + HICAL_SRC=synth):
1 image list (pytorch env), 2 SynthPose-huge detection (synthpose_mmpose env; existing per-trial npz of the earlier run are kept),
3 triangulate + markers + video scale/IK, 4 walk 1-s restarts, 5 fixed-geometry pipeline (outputs/sumedi_ms_synth_full_20261105).
Log outputs/hical.positions.synthpose/driver_full.log.  Usage: python -m hical.pipelines.synthpose_full [first step]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import subprocess
import sys
import time
from pathlib import Path

PY = f"{_hp.PY_MAIN}"; PYS = f"{_hp.PY_SYNTHPOSE}"
ROOT = Path(f"{_hp.REPO}"); LOG = Path(f"{_hp.OUT}/synth_e2e_20261104/driver_full.log")
ENV = dict(os.environ, SUMEDI_SET="full", HICAL_SRC="synth", PYTHONIOENCODING="utf-8"); FROM = int(sys.argv[1]) if len(sys.argv) > 1 else 1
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


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def run(n, name, args):
    if n < FROM:
        return
    log(f"START {n} {name}"); t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        r = subprocess.run(args, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    log(f"END {n} {name} exit {r.returncode} after {(time.time() - t0) / 60:.1f} min")
    if r.returncode != 0:
        log("STOPPED"); sys.exit(r.returncode)


if __name__ == "__main__":
    log(f"driver started from step {FROM}")
    run(1, "image list", [PY, "-m", "hical.positions.synthpose", "frames"])
    run(2, "SynthPose detection", [PYS, "-m", "hical.positions.synthpose", "synth"])
    run(3, "write markers + video scale/IK", [PY, "-m", "hical.positions.synthpose", "write"])
    run(4, "walk restarts", [PY, "-c", S4])
    run(5, "fixed-geometry pipeline", [PY, "-m", "hical.positions.sumedipose_positions", "all"])
    log("ALL STEPS DONE")
