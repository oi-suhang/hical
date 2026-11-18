# Part of the HiCal code release. Research-stage name: arm_ik_20261103.py (see docs/MODULE_MAP.md).
"""Arm point distances: can the IK follow the corrected arm markers?
hical.positions.arm_stages showed that the corrected arm markers (A+G) are 22-35 mm from the mocap markers, but after the IK the model's arm
markers are 10-16 mm further away again.  Here, both datasets, LOSO test trials, all with HiCal coordinate tasks W 0.03 on the 18 DOFs:
  floor       : the MOCAP model after the mocap IK vs the measured mocap markers (how close an OpenSim arm can get at all)
  A+G         : current best (arm markers in the calibration + gross-error gate, linear interpolation over flagged runs)
  A+G w5      : arm marker IK weights x5 (shoulder / elbow / wrist markers 5 -> 25)
  A+G w5 -lum : as w5 and no HiCal coordinate task on the 3 lumbar DOFs (the trunk, i.e. the arm root, may follow the shoulder markers)
  A+G w20     : arm marker IK weights x20
  (tried on subject3 DJ4 and dropped: flagged runs left missing instead of interpolated -> wrist 48 -> 72 mm)
Metrics: arm marker point distances (shoulder / elbow / wrist, model vs measured), arm and leg joint centres vs the mocap model, 18-DOF and
arm-direction errors.  Output: outputs/arm_20261103/ik_eval.csv, ik_summary.md.  Usage: python -m hical.positions.arm_ik [e|f|all]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
os.environ["HICAL_M_ARM"] = "1"; os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.arms as AG  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.positions.opencap_positions as FT  # noqa: E402
import hical.positions.sumedipose_positions as SM  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

VARS = ["A+G w5", "A+G w20", "A+G w5 -lum"]     # NaN gap variants dropped: on subject3 DJ4 the held arm was worse (wrist 48 -> 72 mm)
LUMBAR = ["lumbar_extension", "lumbar_bending", "lumbar_rotation"]
ARM_TASK = [f"{v}_{x}_study" for v in ("r", "L") for x in ("shoulder", "lelbow", "melbow", "lwrist", "mwrist")]
PTS = {"shoulder": (["{v}_shoulder_study"], ["{c}_Shoulder"]), "elbow": (["{v}_lelbow_study", "{v}_melbow_study"], ["{c}_elbow_lat", "{c}_elbow_med"]),
       "wrist": (["{v}_lwrist_study", "{v}_mwrist_study"], ["{c}_wrist_radius", "{c}_wrist_ulna"])}


def nan_trc(ds, s, tr):
    p = AG.OUT / ds / "gateAnan" / s / f"{tr}.trc"
    if not p.exists():
        AG.MAXGAP = 0.0                                     # every flagged run left missing
        AG.gate(AG.OUT / ds / "markers" / s / f"{tr}.trc", p, AG.raw_src(ds, s, tr)[2])
    return p


def src(ds, s, tr, var):
    model = AG.D(ds)["base"] / "models" / s / "MS-persA/model.osim"
    if var in ("A+G", "floor"):
        return AG.variant_src(ds, s, tr, "A+G")
    return (nan_trc(ds, s, tr) if var.startswith("A+Gnan") else AG.OUT / ds / "gateA" / s / f"{tr}.trc"), model


def mot_of(ds, s, tr, var):
    return AG.mot_path(ds, s, tr, "A+G") if var == "A+G" else AG.OUT / ds / "ik" / s / f"{tr}__{var.replace(' ', '_')}.mot"


def ik_job(job):
    ds, s, tr, var = job; mot = mot_of(ds, s, tr, var); mot.parent.mkdir(parents=True, exist_ok=True)
    if mot.exists():
        return job
    trc, model = src(ds, s, tr, var); b = AG.D(ds)["base"]
    if ds == "OpenCap":
        tt = FT.time_grid(s, tr); setup = DATA / s / "OpenSimData/Video/HRNet/2-cameras/IK" / f"{tr}_setup_ik.xml"; wins = [(tt[0], tt[-1])]
    else:
        setup = SM.SETUP; wins = SM.windows(s, tr)
    parts = []
    for i, (a, e) in enumerate(wins):
        tool = osim.InverseKinematicsTool(str(setup)); m = osim.Model(str(model)); tool.setModel(m); ts = tool.getIKTaskSet()
        wm = __import__("re").search(r" w(\d+)", var)
        if wm:
            for k in range(ts.getSize()):
                if ts.get(k).getName() in ARM_TASK:
                    ts.get(k).setWeight(ts.get(k).getWeight() * float(wm.group(1)))
        for c in H.ROT:
            if "-lum" in var and c in LUMBAR:
                continue
            k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(AG.W); k.setValueType(osim.IKCoordinateTask.FromFile); ts.cloneAndAppend(k)
        tool.set_coordinate_file(str(b / "hical" / f"{s}_{tr}.mot"))
        pm = mot.with_name(f"{mot.stem}_part{i:03d}.mot"); tool.setName(pm.stem)
        tool.setMarkerDataFileName(str(trc)); tool.setStartTime(float(a)); tool.setEndTime(float(e))
        tool.setOutputMotionFileName(str(pm)); tool.set_report_errors(False); tool.setResultsDir(str(mot.parent)); tool.run(); parts.append(pm)
    vs = [read_mot(p) for p in parts]; cols = [c for c in vs[0] if c != "time"]
    FT.write_mot(mot, np.concatenate([v["time"] for v in vs]), cols, np.concatenate([np.stack([v[c] for c in cols], 1) for v in vs]))
    for p in parts:
        p.unlink()
    return job


def ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))


def eval_job(job):
    ds, s, tr, var = job; d = AG.D(ds); tt = d["grid"](s, tr); te = tt[::d["evstep"]]; ref, mm, mtrc = AG.mocap_src(ds, s, tr)
    tm, TM = read_trc(mtrc); iv = lambda X: np.stack([np.interp(te, tm, X[:, k]) for k in range(3)], 1)
    import hical.positions.marker_calibration as MC
    if var == "floor":
        names = [MC.mocap_name(n) for n in ARM_TASK]; P, MK = AG.poses(mm, ref, te, names); MK = {n: MK[MC.mocap_name(n)] for n in ARM_TASK}; v = ref
    else:
        v = read_mot(mot_of(ds, s, tr, var)); P, MK = AG.poses(src(ds, s, tr, var)[1], v, te, ARM_TASK)
    Pt, _ = AG.poses(mm, ref, te, []); out = dict(ds=ds, s=s, trial=tr, act=SM.act(tr) if ds == "SUMediPose" else next(a for a, rx in FT.C1.ACT.items() if __import__("re").match(rx, tr)), variant=var)
    for p, (vn, mn) in PTS.items():
        dd = []
        for vv, c in (("r", "R"), ("L", "L")):
            X = np.mean([MK[n.format(v=vv)] for n in vn], 0); Y = np.mean([iv(TM[n.format(c=c)]) for n in mn], 0); dd.append(np.linalg.norm(X - Y, axis=1) * 1000)
        out[f"{p}_mm"] = float(np.nanmean(dd))
    dj = np.linalg.norm(P - Pt, axis=2) * 1000; out.update(leg_joint_mm=float(dj[:, :8].mean()), arm_joint_mm=float(dj[:, 8:].mean()))
    Y = np.stack([np.interp(tt, ref["time"], ref[c]) for c in H.ROT], 1); X = np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT], 1)
    out["angle_rmse"] = float(np.sqrt(((Y + (X - Y + 180) % 360 - 180 - Y) ** 2).mean(0)).mean())
    i = {b: 8 + k for k, b in enumerate(AG.ARM_B)}; dr = []
    for sd in ("r", "l"):
        for a_, b_ in ((f"humerus_{sd}", f"ulna_{sd}"), (f"ulna_{sd}", f"hand_{sd}")):
            dr.append(ang(P[:, i[b_]] - P[:, i[a_]], Pt[:, i[b_]] - Pt[:, i[a_]]).mean())
    out["arm_dir_deg"] = float(np.mean(dr)); return out


def main(stage="all"):
    jobs = [(ds, s, tr) for ds in AG.DSS for s in AG.D(ds)["subs"] for tr in AG.meta(ds, s)["tests"]]
    if stage in ("all", "e"):
        with ProcessPoolExecutor(6) as ex:
            for i, _ in enumerate(ex.map(ik_job, [j + (v,) for j in jobs for v in VARS])):
                if i % 100 == 0:
                    print("E", i, flush=True)
    if stage in ("all", "f"):
        with ProcessPoolExecutor(6) as ex:
            df = pd.DataFrame(list(ex.map(eval_job, [j + (v,) for j in jobs for v in ["floor", "A+G"] + VARS])))
        df.to_csv(AG.OUT / "ik_eval.csv", index=False)
        cols = ["shoulder_mm", "elbow_mm", "wrist_mm", "arm_joint_mm", "leg_joint_mm", "angle_rmse", "arm_dir_deg"]
        L = ["# Can the IK follow the corrected arm markers? (participant x activity mean -> mean over participants)\n"]
        for ds in AG.DSS:
            g = df[df.ds == ds].groupby(["variant", "s", "act"])[cols].mean().groupby(["variant", "s"]).mean().groupby("variant").mean().loc[["floor", "A+G"] + VARS]
            L += [f"\n## {ds}\n", "| variant | shoulder (mm) | elbow (mm) | wrist (mm) | arm joint centres (mm) | leg joint centres (mm) | 18-DOF angle (°) | arm segment direction (°) |", "|---|---|---|---|---|---|---|---|"]
            L += [f"| {v} | " + " | ".join(f"{r[c]:.2f}" if c == "angle_rmse" else f"{r[c]:.1f}" for c in cols) + " |" for v, r in g.iterrows()]
        (AG.OUT / "ik_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
