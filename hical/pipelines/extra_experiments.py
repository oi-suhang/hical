# Part of the HiCal code release. Research-stage name: exp_runner_20261107.py (see docs/MODULE_MAP.md).
"""Detached, resumable queue runner for the additional experiments.
python -m hical.pipelines.extra_experiments <queue>   queues: cpu (A per-DOF -> G learning curve), id (B inverse dynamics), gpu (E tuned Seq2Seq), vis (cx31 video overlay)
Every step is idempotent (its script skips finished participants / DOFs / ID results); a step counts as done when it exits with
code 0, which writes outputs/exp_20261107/done/<step>.ok.  Failed steps are retried (up to 20 times, 60 s apart).  A lock file
(outputs/exp_20261107/lock_<queue>.pid) prevents two runners of the same queue; a stale lock (dead PID) is taken over.
Log: outputs/exp_20261107/<queue>.log (runner) and logs/<step>.log (each step, appended)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

PY = f"{_hp.PY_MAIN}"; CX = Path(f"{_hp.REPO}"); ROOT = Path(f"{_hp.OUT}/exp_20261107")
FULL = {"SUMEDI_SET": "full"}
QUEUES = {
    "cpu": [("A_perdof_opencap", ["-m", "hical.analyses.per_dof_and_learning_curve", "perdof", "opencap", "5"], {}),
            ("A_perdof_sumedi", ["-m", "hical.analyses.per_dof_and_learning_curve", "perdof", "sumedi", "5"], FULL),
            ("G_lc_sumedi", ["-m", "hical.analyses.per_dof_and_learning_curve", "lc", "sumedi", "5"], FULL)],
    "id": [("B_inverse_dynamics", ["-m", "hical.analyses.inverse_dynamics", "3"], {})],
    "vis": [("V1_keypoints", ["-m", "hical.figures.video_overlay", "kp"], {}), ("V2_fk", ["-m", "hical.figures.video_overlay", "fk"], {}),
            ("V3_register", ["-m", "hical.figures.video_overlay", "reg"], {}), ("V4_render", ["-m", "hical.figures.video_overlay", "render"], {})],
    "gpu": [("E_seq2seq_tuned_opencap", ["-m", "hical.comparators.seq2seq_tuned", "opencap", "3"], {}),
            ("E_seq2seq_tuned_sumedi6", ["-m", "hical.comparators.seq2seq_tuned", "sumedi", "2", "6"], FULL)],
}


def log(q, msg):
    with open(ROOT / f"{q}.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")


def lock(q):
    p = ROOT / f"lock_{q}.pid"
    if p.exists():
        try:
            pid = int(p.read_text().strip())
            if psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower() and pid != os.getpid():
                return False
        except Exception:
            pass
    p.write_text(str(os.getpid())); return True


def main(q):
    for d in (ROOT, ROOT / "done", ROOT / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    if not lock(q):
        print("queue", q, "already running"); return
    log(q, f"runner start pid {os.getpid()}")
    for name, args, env in QUEUES[q]:
        ok = ROOT / "done" / f"{name}.ok"
        for attempt in range(1, 21):
            if ok.exists():
                break
            log(q, f"{name}: attempt {attempt}"); e = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", **env)
            with open(ROOT / "logs" / f"{name}.log", "a", encoding="utf-8") as f:
                f.write(f"\n===== {time.strftime('%m-%d %H:%M:%S')} attempt {attempt}\n"); f.flush()
                rc = subprocess.call([PY, "-W", "ignore", *args], cwd=str(CX), env=e, stdout=f, stderr=subprocess.STDOUT)
            if rc == 0:
                ok.write_text(time.strftime("%m-%d %H:%M:%S")); log(q, f"{name}: done")
            else:
                log(q, f"{name}: exit {rc}, retry in 60 s"); time.sleep(60)
        if not ok.exists():
            log(q, f"{name}: FAILED after 20 attempts"); break
    else:
        log(q, f"QUEUE {q} ALL DONE")
    (ROOT / f"lock_{q}.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1])
