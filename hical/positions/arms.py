# Part of the HiCal code release. Research-stage name: arm_gate_20261103.py (see docs/MODULE_MAP.md).
"""Arm experiments on both datasets, on top of the fixed-geometry final (mocap-scaled model + personal marker calibration +
HiCal coordinate tasks W 0.03; hical.positions.opencap_positions / hical.positions.sumedipose_positions).  Motivation: subject3 DJ1 right wrist keypoint fails for ~0.15 s
(340-380 mm), the IK bends the elbow to ~135 deg; arms are corrected neither by HiCal (18 DOFs) nor by the marker calibration (unpaired names).
Variants (all with HiCal coordinate tasks W 0.03, same held-out participants, calibration trials and HiCal predictions):
  final : existing MS-pers+HC W0.03 (25 / 19 paired markers, no arms)
  G     : keypoint gross-error gate on the final's test markers.  Video-only rule, per side and limb segment (upper arm shoulder->elbow,
          forearm elbow->wrist, thigh HJC->knee, shank knee->ankle; distal point = mean of its lateral/medial markers): frames whose segment
          length deviates > GATE_TOL from the trial median are flagged (dilated +-DIL s); the distal markers are linearly interpolated over
          flagged runs <= MAXGAP s, longer runs are left missing (NaN, ignored by the IK).  Flags computed on the uncorrected input.
  A     : arm markers added to the marker calibration (shoulder, lateral/medial elbow, radial/ulnar wrist; env HICAL_M_ARM=1), recalibrated
          static -> model MS-persA, corrected test markers
  A+G   : both
Metrics: 18-DOF angle RMSE, 8 arm DOFs (arm flex/add/rot, elbow flex, both sides), lower-limb joint centres (8 bodies), arm joint centres
(humerus/ulna/hand origins), arm marker distance to the measured mocap markers; paper-style aggregation.
Output: outputs/arm_20261103/<ds>/..., eval.csv, summary.md.  Usage: python -m hical.positions.arms [stage] (stages: b, cd, e, f, all)"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
os.environ["HICAL_M_ARM"] = "1"; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.core.model as H  # noqa: E402
import hical.positions.opencap_positions as FT  # noqa: E402
import hical.positions.sumedipose_positions as SM  # noqa: E402
import hical.positions.marker_calibration as MC  # noqa: E402
import hical.positions.marker_pose_term as MP  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_v01_ik import write_trc  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

OUT = Path(f"{_hp.OUT}/arm_20261103"); NW = 6; W = 0.03
GATE_TOL, DIL, MAXGAP = 0.15, 0.03, 0.5
GATE_SEGS = ("fore", "shank")      # distal end segments only; the upper-arm check flagged 21-24% of DJ frames (shoulder keypoint, not elbow) and hurt
DSS = ["OpenCap", "SUMediPose"]; VARS = ["G", "A", "A+G"]
if SM.H.C5.FULL:                                            # env SUMEDI_SET=full: SUMediPose only, all subjects
    OUT = Path(f"{_hp.OUT}/arm_full_20261104"); DSS = ["SUMediPose"]
ARM = ["arm_flex_r", "arm_add_r", "arm_rot_r", "elbow_flex_r", "arm_flex_l", "arm_add_l", "arm_rot_l", "elbow_flex_l"]
LEG_B = ["femur_r", "tibia_r", "talus_r", "toes_r", "femur_l", "tibia_l", "talus_l", "toes_l"]; ARM_B = ["humerus_r", "ulna_r", "hand_r", "humerus_l", "ulna_l", "hand_l"]
ARM_MK = [f"{v}_{a}_study" for v in ("r", "L") for a in ("lelbow", "melbow", "lwrist", "mwrist")]


def segs(side):
    v, c = ("r", "R") if side == "r" else ("L", "L")
    return [("upper", [f"{v}_shoulder_study"], [f"{v}_lelbow_study", f"{v}_melbow_study"]),
            ("fore", [f"{v}_lelbow_study", f"{v}_melbow_study"], [f"{v}_lwrist_study", f"{v}_mwrist_study"]),
            ("thigh", [f"{c}HJC_study"], [f"{v}_knee_study", f"{v}_mknee_study"]),
            ("shank", [f"{v}_knee_study", f"{v}_mknee_study"], [f"{v}_ankle_study", f"{v}_mankle_study"])]


# ---------------- dataset plumbing ----------------
def D(ds):
    if ds == "OpenCap":
        return dict(base=FT.OUT, subs=FT.subjects(), grid=FT.time_grid, evstep=4)
    return dict(base=SM.OUT, subs=SM.subjects(), grid=SM.grid, evstep=3)


def meta(ds, s):
    return json.load(open(D(ds)["base"] / "hical" / f"{s}.json"))


def raw_src(ds, s, tr):
    """(raw video coordinates, raw model, raw marker trc)."""
    if ds == "OpenCap":
        return read_mot(FT.V / s / tr / "V03OFF.mot"), FT.V / s / "model_v03.osim", FT.V / s / tr / "V03OFF.trc"
    return SM.raw_video(s, tr), SM.SU / s / "model_video_2cam.osim", SM.SU / s / f"{tr}_video_2cam.trc"


def mocap_src(ds, s, tr):
    if ds == "OpenCap":
        moc = DATA / s / "OpenSimData/Mocap"; return read_mot(moc / "IK" / f"{tr}.mot"), next((moc / "Model").glob("*_scaled.osim")), DATA / s / "MarkerData/Mocap" / f"{tr}.trc"
    return read_mot(SM.SU / s / f"{tr}_mocap.mot"), SM.SU / s / "model_mocap.osim", SM.SU / s / f"{tr}_mocap.trc"


def variant_src(ds, s, tr, var):
    """(markers trc, model) used by the IK of a variant."""
    b = D(ds)["base"]; o = OUT / ds
    return {"final": (b / "markers" / s / f"{tr}.trc", b / "models" / s / "MS-pers/model.osim"),
            "G": (o / "gate" / s / f"{tr}.trc", b / "models" / s / "MS-pers/model.osim"),
            "A": (o / "markers" / s / f"{tr}.trc", b / "models" / s / "MS-persA/model.osim"),
            "A+G": (o / "gateA" / s / f"{tr}.trc", b / "models" / s / "MS-persA/model.osim")}[var]


def mot_path(ds, s, tr, var):
    if var == "final":
        return D(ds)["base"] / "ik" / s / f"{tr}__MS-pers+HC_W0.03.mot"
    return OUT / ds / "ik" / s / f"{tr}__{var}.mot"


# ---------------- gate ----------------
def gate(src, dst, uncorrected):
    """flag on the UNCORRECTED input markers, interpolate the distal markers of the corrected file src; returns flagged fraction per segment."""
    t, M0 = read_trc(uncorrected); ts, M = read_trc(src); M = {n: v.copy() for n, v in M.items()}; assert len(t) == len(ts)
    dt = np.median(np.diff(t)); dil = int(round(DIL / dt)); stats = {}
    for side in ("r", "L"):
        for nm, par, dis in segs(side):
            if nm not in GATE_SEGS or not all(n in M0 for n in par + dis):
                continue
            L = np.linalg.norm(np.mean([M0[n] for n in dis], 0) - np.mean([M0[n] for n in par], 0), axis=1); med = np.nanmedian(L)
            f = ~(np.abs(L - med) <= GATE_TOL * med)
            if dil:
                f = np.convolve(f.astype(int), np.ones(2 * dil + 1, int), "same") > 0
            stats[f"{nm}_{side}"] = float(f.mean())
            if not f.any() or f.all():
                continue
            runs = np.split(np.arange(len(f)), np.where(np.diff(f.astype(int)) != 0)[0] + 1)
            for n in dis:
                X = M[n]; good = ~f & np.isfinite(X).all(1)
                for k in range(3):
                    X[f, k] = np.interp(t[f], t[good], X[good, k])
                for r in runs:
                    if f[r[0]] and (t[r[-1]] - t[r[0]] > MAXGAP or r[0] == 0 or r[-1] == len(f) - 1):
                        X[r] = np.nan                                          # long or edge runs: leave missing
    dst.parent.mkdir(parents=True, exist_ok=True); write_trc(dst, ts, M, int(round(1 / dt))); return stats


# ---------------- stages ----------------
def stage_b(ds):
    f = OUT / ds / "frames.npz"
    if f.exists():
        return np.load(f, allow_pickle=True)["F"].item()
    if ds == "OpenCap":
        jobs = [(sd.name, td.name) for sd in sorted(FT.V.glob("subject*")) for td in sorted(p for p in sd.iterdir() if p.is_dir()) if (td / "V03OFF.trc").exists()]
        fn = MP.frames
    else:
        jobs = [(d["s"], d["t"]) for d in H.load_sumedi()]; fn = SM.frames
    with ProcessPoolExecutor(NW) as ex:
        F = {k: v for k, v in ex.map(fn, jobs) if v is not None}
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, F=np.array(F, dtype=object)); return F


def stage_cd(job):
    ds, s, F = job; m = meta(ds, s); md = OUT / ds / "markers" / s; md.mkdir(parents=True, exist_ok=True)
    pers, var = FT.marker_model(F, s, m["calib"]); json.dump(dict(var=var, pers={n: v.tolist() for n, v in pers.items()}), open(md / "marker_model.json", "w"))
    if ds == "OpenCap":
        qs = read_mot(FT.V / s / "static_v03.mot"); row0 = {c: qs[c][0] for c in qs if c != "time"}
        if not (md / "static.trc").exists():
            FT.correct(s, FT.V / s / "static1_v03.trc", md / "static.trc", pers, lambda t: row0)
        FT.ms_model(s, "MS-persA", md / "static.trc")
        cor = lambda tr, q: FT.correct(s, FT.V / s / tr / "V03OFF.trc", md / f"{tr}.trc", pers, lambda t: {c: np.interp(t, q["time"], q[c]) for c in q if c != "time"})
    else:
        qs = read_mot(SM.SU / s / "model_video_2cam.static.mot"); row0 = {c: qs[c][0] for c in qs if c != "time"}; win = SM.static_window(s)
        if not (md / "static.trc").exists():
            SM.correct(s, SM.SU / s / f"{SM.static_trial(s)}_video_2cam.trc", md / "static.trc", pers, lambda t: row0, keep=win)
        SM.ms_model(s, "MS-persA", md / "static.trc", win)
        cor = lambda tr, q: SM.correct(s, SM.SU / s / f"{tr}_video_2cam.trc", md / f"{tr}.trc", pers, lambda t: {c: np.interp(t, q["time"], q[c]) for c in q if c != "time"})
    st = {}
    for tr in m["tests"]:
        if not (md / f"{tr}.trc").exists():
            cor(tr, raw_src(ds, s, tr)[0])
        unc = raw_src(ds, s, tr)[2]
        st[tr] = gate(variant_src(ds, s, tr, "final")[0], OUT / ds / "gate" / s / f"{tr}.trc", unc)
        gate(md / f"{tr}.trc", OUT / ds / "gateA" / s / f"{tr}.trc", unc)
    json.dump(st, open(md / "gate_stats.json", "w")); return ds, s


def ik_job(job):
    ds, s, tr, var = job; mot = mot_path(ds, s, tr, var); mot.parent.mkdir(parents=True, exist_ok=True)
    if mot.exists():
        return job
    trc, model = variant_src(ds, s, tr, var); b = D(ds)["base"]
    if ds == "OpenCap":
        tt = FT.time_grid(s, tr); setup = DATA / s / "OpenSimData/Video/HRNet/2-cameras/IK" / f"{tr}_setup_ik.xml"; wins = [(tt[0], tt[-1])]
    else:
        setup = SM.SETUP; wins = SM.windows(s, tr)
    parts = []
    for i, (a, e) in enumerate(wins):
        tool = osim.InverseKinematicsTool(str(setup)); m = osim.Model(str(model)); tool.setModel(m); ts = tool.getIKTaskSet()
        for c in H.ROT:
            k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(W); k.setValueType(osim.IKCoordinateTask.FromFile); ts.cloneAndAppend(k)
        tool.set_coordinate_file(str(b / "hical" / f"{s}_{tr}.mot"))
        pm = mot.with_name(f"{mot.stem}_part{i:03d}.mot"); tool.setName(pm.stem)
        tool.setMarkerDataFileName(str(trc)); tool.setStartTime(float(a)); tool.setEndTime(float(e))
        tool.setOutputMotionFileName(str(pm)); tool.set_report_errors(False); tool.setResultsDir(str(mot.parent)); tool.run(); parts.append(pm)
    vs = [read_mot(p) for p in parts]; cols = [c for c in vs[0] if c != "time"]
    FT.write_mot(mot, np.concatenate([v["time"] for v in vs]), cols, np.concatenate([np.stack([v[c] for c in cols], 1) for v in vs]))
    for p in parts:
        p.unlink()
    return job


def poses(model_path, v, te, markers):
    m = osim.Model(str(model_path)); st = m.initSystem(); cs = m.getCoordinateSet(); co = {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}
    cols = [c for c in v if c != "time" and c in co and not c.endswith("_beta")]; full = {c: np.interp(te, v["time"], v[c]) for c in cols}
    B = m.getBodySet(); MS = m.getMarkerSet(); P = np.zeros((len(te), len(LEG_B) + len(ARM_B), 3)); MK = {n: np.zeros((len(te), 3)) for n in markers}
    for i in range(len(te)):
        for c in cols:
            co[c].setValue(st, np.radians(full[c][i]) if co[c].getMotionType() == 1 else full[c][i], False)
        m.assemble(st); m.realizePosition(st)
        P[i] = [B.get(b).getPositionInGround(st).to_numpy() for b in LEG_B + ARM_B]
        for n in markers:
            MK[n][i] = MS.get(n).getLocationInGround(st).to_numpy()
    return P, MK


def eval_job(job):
    ds, s, tr, var = job; d = D(ds); tt = d["grid"](s, tr); te = tt[::d["evstep"]]
    ref, mmodel, mtrc = mocap_src(ds, s, tr)
    if var == "raw":
        v, model, _ = raw_src(ds, s, tr)
    else:
        v, model = read_mot(mot_path(ds, s, tr, var)), variant_src(ds, s, tr, var)[1]
    wr = lambda X, Y: Y + (X - Y + 180) % 360 - 180
    Y = np.stack([np.interp(tt, ref["time"], ref[c]) for c in H.ROT + ARM], 1); X = wr(np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT + ARM], 1), Y)
    rm = np.sqrt(((X - Y) ** 2).mean(0)); Ptrue, _ = poses(mmodel, ref, te, [])
    tm, TM = read_trc(mtrc); names = [n for n in ARM_MK if MC.mocap_name(n) in TM]
    Pv, MK = poses(model, v, te, names); dj = np.linalg.norm(Pv - Ptrue, axis=2) * 1000
    dm = np.stack([np.linalg.norm(MK[n] - np.stack([np.interp(te, tm, TM[MC.mocap_name(n)][:, k]) for k in range(3)], 1), axis=1) for n in names], 1) * 1000
    act = SM.act(tr) if ds == "SUMediPose" else FT.C1 and next(a for a, rx in FT.C1.ACT.items() if __import__("re").match(rx, tr))
    return dict(ds=ds, s=s, trial=tr, act=act, variant=var, angle_rmse=float(rm[:18].mean()), arm_rmse=float(rm[18:].mean()),
                elbow_r=float(rm[18 + 3]), elbow_l=float(rm[18 + 7]), joint_mm=float(np.nanmean(dj[:, :8])), arm_joint_mm=float(np.nanmean(dj[:, 8:])),
                arm_marker_mm=float(np.nanmean(dm)), worst_arm_joint_mm=float(np.nanmax(dj[:, 8:].mean(1))))


def report(df):
    lines = ["# Arm experiments: keypoint gross-error gate (G) and arm markers in the marker calibration (A); all + HiCal W 0.03 on the mocap-scaled model\n"]
    cols = ["angle_rmse", "arm_rmse", "elbow_r", "joint_mm", "arm_joint_mm", "arm_marker_mm"]
    for ds in DSS:
        g = df[df.ds == ds].groupby(["variant", "s", "act"])[cols].mean().groupby(["variant", "s"]).mean(); base = g.loc["final"]
        lines += [f"\n## {ds}\n", "| variant | 18-DOF angle (°) | arm 8 DOF (°) | right elbow flex (°) | leg joint centres (mm) | arm joint centres (mm) | arm markers (mm) | better than final: arm DOF / arm joints |",
                  "|---|---|---|---|---|---|---|---|"]
        for v_ in ["raw", "final"] + VARS:
            sub = g.loc[v_]
            lines.append(f"| {v_} | " + " | ".join(f"{sub[c].mean():.2f}" if c in ("angle_rmse",) else f"{sub[c].mean():.1f}" for c in cols)
                         + f" | {int((sub.arm_rmse < base.arm_rmse).sum())} / {int((sub.arm_joint_mm < base.arm_joint_mm).sum())} |")
        t = df[(df.ds == ds)].pivot_table(index=["s", "trial"], columns="variant", values="elbow_r")
        lines.append(f"\ntrials with right-elbow RMSE > 30°: " + ", ".join(f"{v_} {int((t[v_] > 30).sum())}" for v_ in ["raw", "final"] + VARS) + f" (of {len(t)})")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


def main(stage="all"):
    for ds in DSS:
        subs = D(ds)["subs"]
        if stage in ("all", "b", "cd"):
            F = stage_b(ds); print(ds, "B frames", len(F), flush=True)
            with ProcessPoolExecutor(NW) as ex:
                for r in ex.map(stage_cd, [(ds, s, F) for s in subs]):
                    print("CD", r, flush=True)
            del F
        if stage in ("all", "e"):
            jobs = [(ds, s, tr, v) for s in subs for tr in meta(ds, s)["tests"] for v in VARS]
            with ProcessPoolExecutor(NW) as ex:
                for i, _ in enumerate(ex.map(ik_job, jobs)):
                    if i % 50 == 0:
                        print(ds, "E", i, "/", len(jobs), flush=True)
    if stage in ("all", "f"):
        ev = [(ds, s, tr, v) for ds in DSS for s in D(ds)["subs"] for tr in meta(ds, s)["tests"] for v in ["raw", "final"] + VARS]
        with ProcessPoolExecutor(NW) as ex:
            df = pd.DataFrame(list(ex.map(eval_job, ev)))
        df.to_csv(OUT / "eval.csv", index=False); report(df)
        st = []
        for ds in DSS:
            for s in D(ds)["subs"]:
                for tr, x in json.load(open(OUT / ds / "markers" / s / "gate_stats.json")).items():
                    st.append(dict(ds=ds, s=s, trial=tr, **x))
        st = pd.DataFrame(st); print("\nflagged frame fraction (mean over test trials):\n", st.groupby("ds").mean(numeric_only=True).round(3).to_string())
        st.to_csv(OUT / "gate_stats.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
