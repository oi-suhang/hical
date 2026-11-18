# Part of the HiCal code release. Research-stage name: run_sumedi_3cam_20261105.py (see docs/MODULE_MAP.md).
"""Unattended driver: download the SUMediPose front camera C1 and run the 3-camera (C1+C2+C3) configuration on all 25
participants, ending with the tables that feed main-text "second configuration" and Supplementary Table S3.
  1 download C1 (hical.preprocessing.sumedipose_download_c1, curl, resumable); repeated until --verify reports nothing missing
  2 wait until the GRU run (outputs/gru_full_sumedi25.log: 'GRU FULL EXIT') and the SynthPose run (driver_full.log: 'ALL STEPS DONE'
    or 'STOPPED') have finished, so the GPU and CPU are free
  3 RTMPose keypoints for the new zips (hical.preprocessing.sumedipose_detect; existing npz kept)
  4 3-camera triangulation (hical.preprocessing.sumedipose_triangulate_full 3cam; existing files kept)
  5 enhancer + video scaling + IK, both camera sets (hical.preprocessing.sumedipose_ik, SUMEDI_SET=full; existing files kept)
  6 walking 1-s restarts for the 3-camera set (hical.preprocessing.sumedipose_walk_ik_3cam, SUMEDI_SET=full)
  7 frozen HiCal v4 on the 3-camera set (hical.core.evaluation sumedi_3cam, SUMEDI_SET=full)
  8 tables (hical.figures.result_tables, PAPER_SU=full -> docs/paper_figs/final_su25/tables.md) and a short comparison
    docs/results_20261104/three_camera.md (2 vs 3 cameras, same 25 participants)
Log: outputs/sumedi_3cam_driver.log.  Usage: python -m hical.pipelines.sumedipose_3cam [first step]   """
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PY = f"{_hp.PY_MAIN}"; ROOT = Path(f"{_hp.REPO}"); O = Path(_hp.OUT)
LOG = O / "sumedi_3cam_driver.log"; FROM = int(sys.argv[1]) if len(sys.argv) > 1 else 1
ENV = {k: v for k, v in os.environ.items() if k not in ("HICAL_SRC", "PAPER_SU", "LEARN_SCHEMES")}
ENV.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
NSTEP = 9


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    sys.stdout.buffer.write(("\n" + line + "\n").encode("utf-8")); sys.stdout.flush()


def call(args, cwd, extra=None):
    """Run a child process; its output (download speed/progress, experiment progress) goes live to this console and to the log."""
    env = dict(ENV, **(extra or {}))
    p = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with open(LOG, "ab") as f:
        while True:
            b = p.stdout.read1(4096)
            if not b:
                break
            sys.stdout.buffer.write(b); sys.stdout.flush(); f.write(b); f.flush()
    return p.wait()


def single_instance():
    """Refuse to start while another copy of this driver is running (two downloaders would write the same .part files)."""
    import msvcrt
    global _LOCK
    _LOCK = open(O / "sumedi_3cam_driver.lock", "w")
    try:
        msvcrt.locking(_LOCK.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("Another run_sumedi_3cam_20261105.py is already running; stop it first (Ctrl+C in its window).", flush=True); sys.exit(1)


def step(n, name, args, cwd, extra=None):
    if n < FROM:
        return
    log(f"START {n} {name}   [step {n}/{NSTEP}]"); t0 = time.time(); rc = call(args, cwd, extra)
    log(f"END {n} {name} exit {rc} after {(time.time() - t0) / 60:.1f} min")
    if rc != 0:
        log("STOPPED"); sys.exit(rc)


def download():
    if FROM > 1:
        return
    dl = [PY, "-m", "hical.preprocessing.sumedipose_download_c1"]
    for attempt in range(1, 13):
        log(f"START 1 download C1, attempt {attempt}   [step 1/{NSTEP}]"); t0 = time.time(); call(dl, ROOT)
        r = subprocess.run(dl + ["--verify"], cwd=ROOT, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        m = re.search(r"to download: (\d+) files", r.stdout); left = int(m.group(1)) if m else -1
        log(f"END 1 download attempt {attempt} after {(time.time() - t0) / 60:.1f} min; files still missing: {left}")
        if left == 0:
            return
        time.sleep(600)
    log("STOPPED: C1 download incomplete after 12 attempts"); sys.exit(1)


def wait_for_other_runs():
    if FROM > 2:
        return
    gru, syn = O / "gru_full_sumedi25.log", O / "synth_e2e_20261104" / "driver_full.log"
    log(f"START 2 wait for the GRU and SynthPose runs   [step 2/{NSTEP}]")
    while True:
        gt = gru.read_text(encoding="utf-8", errors="ignore") if gru.exists() else "GRU FULL EXIT"
        st = syn.read_text(encoding="utf-8", errors="ignore") if syn.exists() else "ALL STEPS DONE"
        g = "GRU FULL EXIT" in gt; s = re.search(r"ALL STEPS DONE|STOPPED", st) is not None
        if g and s:
            break
        gdone = sum(1 for ln in gt.splitlines() if " done" in ln and "Warn" not in ln)
        sstep = ([ln for ln in st.splitlines() if ln.startswith(("START", "END")) or " START " in ln or " END " in ln] or ["?"])[-1].strip()
        print(f"{time.strftime('%H:%M:%S')} waiting   GRU: {'finished' if g else f'running, {gdone} participant-jobs done'}   "
              f"SynthPose: {'finished' if s else 'running, ' + sstep[:70]}   (next check in 5 min)", flush=True)
        time.sleep(300)
    log("END 2 other runs finished")


SUMMARY = rf'''
import sys, pandas as pd
sys.path.insert(0, "{_hp.REPO}"); import hical.core.population as C1
R = "{_hp.OUT}/final_sumedi_full_20261104"
M = [("raw", "Raw"), ("carstensen", "P branch"), ("ridge-quad+stack", "No hierarchy"), ("final-L", "HiCal, no quadratic"), ("final", "HiCal"), ("oracle-trial-align", "Oracle")]
L = ["# SUMediPose, 2 vs 3 cameras, all participants (frozen HiCal v4)", "", "RMSE over 18 DOF (deg), mean over participants; HiCal - raw with participant bootstrap 95% CI.", ""]
for cfg in ("sumedi", "sumedi_3cam"):
    c = pd.read_csv(f"{{R}}/{{cfg}}/cells.csv"); S = c.groupby(["scheme", "method", "sub"]).rmse.mean().unstack("method")
    L += [f"## {{cfg}}", "", "| scheme | n | " + " | ".join(n for _, n in M) + " | HiCal - raw |", "|---|---|" + "---|" * (len(M) + 1)]
    for sc in ("none", "walk x1", "walk+squat", "one-each"):
        g = S.loc[sc]; d = (g["final"] - g["raw"]).dropna().values[:, None]; lo, hi = C1.boot(d)
        L.append(f"| {{sc}} | {{len(g)}} | " + " | ".join(f"{{g[m].mean():.2f}}" for m, _ in M) + f" | {{d.mean():+.2f}} [{{lo[0]:+.2f}}, {{hi[0]:+.2f}}] {{int((d < 0).sum())}}/{{len(d)}} |")
    L.append("")
open("{_hp.OUT}/paper/results_20261104/three_camera.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
'''

if __name__ == "__main__":
    single_instance()
    log(f"driver started from step {FROM}; progress is shown here and in {LOG}")
    download()
    wait_for_other_runs()
    step(3, "RTMPose keypoints for new zips", [PY, "-m", "hical.preprocessing.sumedipose_detect"], ROOT)
    step(4, "3-camera triangulation", [PY, "-m", "hical.preprocessing.sumedipose_triangulate_full", "3cam"], ROOT)
    step(5, "enhancer + video scale/IK (both camera sets)", [PY, "-m", "hical.preprocessing.sumedipose_ik"], ROOT, {"SUMEDI_SET": "full"})
    step(6, "walk 1-s restarts, 3 cameras", [PY, "-m", "hical.preprocessing.sumedipose_walk_ik_3cam"], ROOT, {"SUMEDI_SET": "full"})
    step(7, "frozen HiCal v4, 3 cameras", [PY, "-m", "hical.core.evaluation", "sumedi_3cam"], ROOT, {"SUMEDI_SET": "full", "FA_WORKERS": "6"})
    step(8, "tables", [PY, "-m", "hical.figures.result_tables"], ROOT, {"PAPER_SU": "full"})
    step(9, "2 vs 3 camera summary", [PY, "-c", SUMMARY], ROOT)
    log("ALL STEPS DONE")
