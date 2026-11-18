# Part of the HiCal code release. Research-stage name: cx26_inverse_dynamics_20261107.py (see docs/MODULE_MAP.md).
"""Joint moments from inverse dynamics with the measured ground reaction forces (OpenCap LabValidation, B).
For every held-out test trial of the 10-participant fixed-geometry run (outputs/hical.positions.opencap_positions; calibration = one trial per
activity, the same test trials as its eval.csv), OpenSim inverse dynamics is run with the dataset's own external-load definition
(force plates, ForceData/<trial>_forces.mot) and its own analysis window (Mocap/ID/<trial>_setup_id.xml time range, cut to the frames
where every kinematic source exists) on:
  mocap         mocap IK on the mocap-scaled model (reference; at 30 Hz it reproduces the dataset's Mocap/ID results, checked)
  raw           video IK of the pipeline on its own video-scaled model
  MS-raw        video IK on the mocap-scaled geometry (no calibration)
  MS-pers       + personal marker calibration
  MS-pers+HC    + HiCal angles as coordinate tasks (W = 0.03), i.e. the full position pipeline of the paper
  MS-raw+HC     HiCal coordinate tasks without marker calibration
The coordinates of every source are low-pass filtered at the same cut-off inside the ID tool (12 Hz main; 30 Hz = the dataset's
mocap setting, sensitivity), so differences between sources come from the kinematics only.
Each ID result is cached as a .sto (skipped when present -> resumable); the evaluation is recomputed from the cache:
RMSE of the 10 lower-limb moments (hip flexion / adduction / rotation, knee, ankle, both sides) and lumbar extension, in % body
weight x height (sessionMetadata mass and height), per trial, against the mocap moments of the same cut-off.
Output: outputs/exp_20261107/id/<s>/<trial>__<variant>__<fc>.sto, id_eval.csv, id_summary.md
Usage: python -m hical.analyses.inverse_dynamics [workers]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

for p in [f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
from hical.preprocessing.opencap_ideal_keypoints import osim  # noqa: E402

DATA = Path(f"{_hp.OPENCAP}"); F10 = Path(f"{_hp.OUT}/full10_20261102")
V = Path(f"{_hp.OUT}/v03off"); OUT = Path(f"{_hp.OUT}/exp_20261107/id")
VARS = ["mocap", "raw", "MS-raw", "MS-pers", "MS-pers+HC W0.03", "MS-raw+HC W0.03"]; FCS = [12, 30]
MOM = ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r",
       "hip_flexion_l", "hip_adduction_l", "hip_rotation_l", "knee_angle_l", "ankle_angle_l", "lumbar_extension"]


def read_sto(path):
    lines = Path(path).read_text().splitlines(); i = next(k for k, l in enumerate(lines) if l.strip().lower() == "endheader")
    cols = lines[i + 1].split("\t"); arr = np.array([[float(x) for x in l.split("\t")[:len(cols)]] for l in lines[i + 2:] if l.strip()])
    return {c.strip(): arr[:, k] for k, c in enumerate(cols)}


def sources(s, t, var):
    if var == "mocap":
        return DATA / s / "OpenSimData/Mocap/IK" / f"{t}.mot", next((DATA / s / "OpenSimData/Mocap/Model").glob("*_scaled.osim"))
    if var == "raw":
        return V / s / t / "V03OFF.mot", V / s / "model_v03.osim"
    base = "MS-raw" if var.startswith("MS-raw") else "MS-pers"
    return F10 / "ik" / s / f"{t}__{var.replace(' ', '_')}.mot", F10 / "models" / s / base / "model.osim"


def window(s, t):
    x = (DATA / s / "OpenSimData/Mocap/ID" / f"{t}_setup_id.xml").read_text(); lo, hi = map(float, re.search(r"<time_range>\s*([\d.]+)\s+([\d.]+)", x).groups())
    for var in VARS:
        m = read_sto(sources(s, t, var)[0])["time"]; lo, hi = max(lo, m[0]), min(hi, m[-1])
    return lo, hi


def loads_xml(s, t):
    dst = OUT / s / f"{t}_externalLoads.xml"
    if not dst.exists():
        x = (DATA / s / "OpenSimData/Mocap/ID" / f"{t}_setup_externalLoads.xml").read_text()
        x = re.sub(r"<datafile>.*?</datafile>", f"<datafile>{(DATA / s / 'ForceData' / f'{t}_forces.mot').as_posix()}</datafile>", x)
        dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(x)
    return dst


def id_job(job):
    s, t, var, fc = job; out = OUT / s / f"{t}__{var.replace(' ', '_')}__{fc}.sto"
    if out.exists():
        return job
    mot, model = sources(s, t, var); lo, hi = window(s, t); el = loads_xml(s, t)
    m = osim.Model(str(model)); tool = osim.InverseDynamicsTool(); tool.setModel(m)
    tool.setCoordinatesFileName(str(mot)); tool.setLowpassCutoffFrequency(float(fc)); tool.setExternalLoadsFileName(str(el))
    ex = osim.ArrayStr(); ex.append("Muscles"); tool.setExcludedForces(ex); tool.setStartTime(lo); tool.setEndTime(hi)
    tmp = out.with_name(out.stem + "_tmp.sto"); tool.setResultsDir(str(out.parent)); tool.setOutputGenForceFileName(tmp.name); tool.run()
    tmp.replace(out); return job


def meta(s):
    txt = (DATA / s / "sessionMetadata.yaml").read_text()
    return float(re.search(r"mass_kg:\s*([\d.]+)", txt).group(1)), float(re.search(r"height_m:\s*([\d.]+)", txt).group(1))


def act(t):
    return "walk" if t.startswith("walking") else "squat" if t.startswith("squat") else "sts" if t.startswith("STS") else "dj"


def evaluate():
    rows = []
    for s in sorted(json_s()):
        mass, ht = meta(s); bwh = mass * 9.81 * ht / 100.0
        for t in json.load(open(F10 / "hical" / f"{s}.json"))["tests"]:
            for fc in FCS:
                ref = read_sto(OUT / s / f"{t}__mocap__{fc}.sto")
                for var in VARS[1:]:
                    p = OUT / s / f"{t}__{var.replace(' ', '_')}__{fc}.sto"
                    if not p.exists():
                        continue
                    v = read_sto(p); n = min(len(v["time"]), len(ref["time"]))
                    e = {c: float(np.sqrt(np.mean((v[f"{c}_moment"][:n] - ref[f"{c}_moment"][:n]) ** 2)) / bwh) for c in MOM}
                    rows.append(dict(sub=s, trial=t, act=act(t), variant=var, fc=fc, **e, lower_limb=float(np.mean([e[c] for c in MOM[:10]]))))
    df = pd.DataFrame(rows); df.to_csv(OUT.parent / "id_eval.csv", index=False); return df


def json_s():
    return [p.stem for p in (F10 / "hical").glob("subject*.json")]


def check_reference():
    """mocap ID at 30 Hz on the full dataset window vs the dataset's own Mocap/ID result (same model, loads and cut-off)."""
    out = []
    for s in sorted(json_s()):
        for t in json.load(open(F10 / "hical" / f"{s}.json"))["tests"][:2]:
            mine = read_sto(OUT / s / f"{t}__mocap__30.sto"); theirs = read_sto(DATA / s / "OpenSimData/Mocap/ID" / f"{t}.sto")
            tt = mine["time"]; k = (tt >= theirs["time"][0]) & (tt <= theirs["time"][-1])
            d = [np.abs(mine[f"{c}_moment"][k] - np.interp(tt[k], theirs["time"], theirs[f"{c}_moment"])).max() for c in MOM]
            out.append(dict(sub=s, trial=t, max_abs_diff_Nm=float(np.max(d))))
    return pd.DataFrame(out)


def main(nw):
    subs = sorted(json_s()); jobs = [(s, t, v, fc) for s in subs for t in json.load(open(F10 / "hical" / f"{s}.json"))["tests"] for v in VARS for fc in FCS]
    left = [j for j in jobs if not (OUT / j[0] / f"{j[1]}__{j[2].replace(' ', '_')}__{j[3]}.sto").exists()]
    print(time.strftime("%H:%M:%S"), "ID jobs", len(jobs), "left", len(left), flush=True); done = 0
    with ProcessPoolExecutor(nw) as ex:
        for f in as_completed([ex.submit(id_job, j) for j in left]):
            f.result(); done += 1
            if done % 50 == 0:
                print(time.strftime("%H:%M:%S"), "ID", done, "/", len(left), flush=True)
    chk = check_reference(); print("reference check (max |mine - dataset| Nm):", chk.max_abs_diff_Nm.describe().round(3).to_dict(), flush=True)
    df = evaluate(); g = df.groupby(["fc", "variant", "sub"]).lower_limb.mean().groupby(["fc", "variant"]).agg(["mean", "std"])
    print(g.round(3), flush=True)
    (OUT.parent / "id_summary.md").write_text("# Joint-moment RMSE (% BW x height), participant mean\n\n" + g.round(3).to_markdown() + "\n\nreference check:\n\n" + chk.to_markdown() + "\n", encoding="utf-8")
    print(time.strftime("%H:%M:%S"), "ID COMPLETE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
