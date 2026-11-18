# Part of the HiCal code release. Research-stage name: full10_20261102.py (see docs/MODULE_MAP.md).
"""10-participant LOSO evaluation of the marker + angle combination on a FIXED body model.
Per held-out participant s (OpenCap, 10 subjects; calibration = one random trial per activity, tests = the other 12 trials):
  A  HiCal (frozen v4, hical.core.evaluation.Fold) angle predictions for the tests + per-DOF predictive SD (k_0.9 * sqrt(V) / 1.645)
  B  per-frame body-frame offsets of the 25 paired markers for all 160 trials (video v0.3 vs measured mocap; raw video IK frames)
  C  marker calibration from the 9 other participants + s's calibration trials (offset-only, shrunk; as hical.positions.marker_calibration)
     and per-marker predictive variance (within-trial + between-trial + posterior of the personal offset)
  D  fixed geometry: s's mocap-scaled body sizes (manualScale), video markers placed by MarkerPlacer from the raw / calibrated static
  E  IK variants: MS-raw, MS-raw+HC W0.03, MS-pers, MS-pers+HC W{0.01,0.03,0.1}, MS-pers+fusion c{0.1,1,10}
     fusion = precision-weighted IK: marker weight 1/sigma_m^2 (unpaired markers: setup weight rescaled to the paired mean), coordinate
     weight c / sigma_HiCal^2 per DOF
  F  truth evaluation (angles vs mocap IK; joint centres vs mocap-scaled model + mocap IK; model markers vs measured markers) and
     outer-LOSO choice of W and c (criterion: relative angle + relative joint error vs MS-pers, on the other 9 participants)
Output: outputs/hical.positions.opencap_positions/{hical,markers,models,ik}/..., eval.csv, summary.md.  Usage: python -m hical.positions.opencap_positions [stage]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import json  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402
import hical.positions.marker_calibration as MC  # noqa: E402
import hical.positions.marker_pose_term as MP  # noqa: E402
import hical.positions.ik_truth as T  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_v01_ik import write_trc  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim, MODEL_STEM  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

OUT = Path(f"{_hp.OUT}/full10_20261102"); V = MC.V
for d in ("hical", "markers", "models", "ik"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
ACTS = H.OC_ACTS; NW = 6; EVSTEP = 4
WGRID = [0.01, 0.03, 0.1]; CGRID = [0.1, 1, 10]
VARIANTS = (["MS-raw", "MS-raw+HC W0.03", "MS-pers"] + [f"MS-pers+HC W{w}" for w in WGRID] + [f"MS-pers+fusion c{c}" for c in CGRID])


def subjects():
    return sorted({d["s"] for d in H.load_opencap()}, key=lambda s: int(s[7:]))


def calib(s, trials):
    """one random trial per activity (seeded by the participant), as the HiCal 'one-each' scheme."""
    rng = np.random.default_rng(zlib.crc32(f"full10|{s}".encode()))
    return sorted(rng.choice(sorted(t for t, a in trials if a == act)) for act in ACTS)


def time_grid(s, t):
    """the loader's frame grid: mocap IK times inside the overlap of v0.3, v0.1 and mocap (hical.core.population.load)."""
    ref = read_mot(DATA / s / "OpenSimData/Mocap/IK" / f"{t}.mot"); e3 = read_mot(V / s / t / "V03OFF.mot"); e1 = read_mot(C1.F3T / s / t / "HRNet_2-cameras_RAW.mot")
    lo, hi = max(e3["time"][0], e1["time"][0], ref["time"][0]), min(e3["time"][-1], e1["time"][-1], ref["time"][-1])
    return ref["time"][(ref["time"] >= lo) & (ref["time"] <= hi)]


def write_mot(path, t, cols, X):
    with open(path, "w") as f:
        f.write(f"{path.stem}\nversion=1\nnRows={len(t)}\nnColumns={len(cols) + 1}\ninDegrees=yes\nendheader\ntime\t" + "\t".join(cols) + "\n")
        for i in range(len(t)):
            f.write(f"{t[i]:.4f}\t" + "\t".join(f"{X[i, j]:.6f}" for j in range(len(cols))) + "\n")


# ---------------- A: HiCal ----------------
def stage_a(s):
    meta = OUT / "hical" / f"{s}.json"
    if meta.exists():
        return s
    import hical.core.evaluation as FA
    TT = H.load_opencap(); own = [d for d in TT if d["s"] == s]; cal = calib(s, [(d["t"], d["a"]) for d in own])
    F = FA.Fold(TT, s, ACTS, {}, "opencap"); C = [d for d in own if d["t"] in cal]; tests = [d for d in own if d["t"] not in cal]
    P, Vv, k, w = F.predict(C, tests); sd = {}
    for d, x, v in zip(tests, P["final"], Vv):
        tt = time_grid(s, d["t"]); assert len(tt) == len(x), (s, d["t"], len(tt), len(x))
        write_mot(OUT / "hical" / f"{s}_{d['t']}.mot", tt, H.ROT, x)
        sd[d["t"]] = (k[0.9] * np.sqrt(np.atleast_2d(v).mean(0)) / 1.645).tolist()     # V is per trial x DOF (18,), not per frame
    json.dump(dict(calib=cal, tests=[d["t"] for d in tests], sd_deg=sd, k90=float(k[0.9]), w={a: float(x) for a, x in w.items()}), open(meta, "w"))
    return s


# ---------------- B/C: markers ----------------
def stage_b():
    f = OUT / "markers" / "frames.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True); return z["F"].item()
    jobs = [(sd.name, td.name) for sd in sorted(V.glob("subject*")) for td in sorted(p for p in sd.iterdir() if p.is_dir()) if (td / "V03OFF.trc").exists()]
    with ProcessPoolExecutor(NW) as ex:
        F = {k: v for k, v in ex.map(MP.frames, jobs) if v is not None}
    np.savez(f, F=np.array(F, dtype=object)); return F


def marker_model(F, s, cal):
    """offsets (personal, shrunk) and predictive variance per paired marker for participant s from the 9 others."""
    train = sorted({k[0] for k in F if k[0] != s}); names = sorted({n for v in F.values() for n in v[0]})
    TM = {k: {n: np.nanmean(v[1][:, v[0].index(n)], 0) for n in v[0]} for k, v in F.items()}
    ST = MC.stats({k: o for k, o in TM.items() if k[0] != s}, train, names)
    within = {n: np.nanmean([np.nanvar(v[1][:, v[0].index(n)], 0).sum() for k, v in F.items() if k[0] in train and n in v[0]]) for n in names}
    pers, var = {}, {}
    for n in names:
        mu, tau2, sig2 = ST[n]; cm = [TM[(s, c)][n] for c in cal if (s, c) in TM and n in TM[(s, c)]]
        pers[n] = MC.shrink(ST[n], cm); k_ = max(len(cm), 1); post = tau2 * (sig2 / k_) / (tau2 + sig2 / k_ + 1e-12) if cm else tau2
        var[n] = float(within[n] + sig2.sum() + post.sum())
    return pers, var


def correct(s, src, dst, offsets, rows):
    m, st, co = MC.model(s); t, MK = read_trc(src); MK = {n: v.copy() for n, v in MK.items()}
    for i in range(len(t)):
        MC.pose(m, st, co, rows(t[i]))
        for n, off in offsets.items():
            if n in MK:
                MK[n][i] = MK[n][i] - MC.body_of(m, n).expressVectorInGround(st, osim.Vec3(*off)).to_numpy()
    write_trc(dst, t, MK, 100)


# ---------------- D: fixed-geometry models ----------------
def ms_model(s, name, static_trc):
    od = OUT / "models" / s / name; od.mkdir(parents=True, exist_ok=True)
    if (od / "model.osim").exists():
        return od / "model.osim"
    vdir = DATA / s / "OpenSimData/Video/HRNet/2-cameras"; moc = DATA / s / "OpenSimData/Mocap/Model"
    import hical.positions.reference_scaled_model as MM
    gen = vdir / "Model" / f"{MODEL_STEM}_generic.osim"; g0 = MM.scale_factors(gen); sm = MM.scale_factors(next(moc.glob("*_scaled.osim")))
    xml = "".join(f'<Scale name="{b}"><scales> {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}</scales><segment>{b}</segment><apply>true</apply></Scale>'
                  for b, v in ((b, sm[b] / g0[b]) for b in sm if b in g0))
    (od / "scales.xml").write_text(f'<?xml version="1.0" encoding="UTF-8" ?><OpenSimDocument Version="40000"><ScaleSet name="mocap"><objects>{xml}</objects><groups /></ScaleSet></OpenSimDocument>')
    tool = osim.ScaleTool(str(vdir / "Model" / f"{MODEL_STEM}_setup_scale.xml")); tool.getGenericModelMaker().setModelFileName(str(gen))
    msc = tool.getModelScaler(); order = osim.ArrayStr(); order.append("manualScale"); msc.setScalingOrder(order); msc.setScaleSetFile(str(od / "scales.xml"))
    msc.setMarkerFileName(str(static_trc)); tool.getMarkerPlacer().setMarkerFileName(str(static_trc))
    msc.setOutputModelFileName(str(od / "model_scaled_only.osim")); tool.getMarkerPlacer().setOutputModelFileName(str(od / "model.osim"))
    tool.getMarkerPlacer().setOutputMotionFileName(str(od / "static.mot")); tool.setPathToSubject(""); tool.run()
    return od / "model.osim"


def stage_cd(job):
    """per participant: marker calibration, corrected static + test trials, both fixed-geometry models."""
    s, F = job; meta = json.load(open(OUT / "hical" / f"{s}.json")); md = OUT / "markers" / s; md.mkdir(exist_ok=True)
    pers, var = marker_model(F, s, meta["calib"]); json.dump(dict(var=var, pers={n: v.tolist() for n, v in pers.items()}), open(md / "marker_model.json", "w"))
    qs = read_mot(V / s / "static_v03.mot"); row0 = {c: qs[c][0] for c in qs if c != "time"}
    if not (md / "static.trc").exists():
        correct(s, V / s / "static1_v03.trc", md / "static.trc", pers, lambda t: row0)
    for tr in meta["tests"]:
        if not (md / f"{tr}.trc").exists():
            q = read_mot(V / s / tr / "V03OFF.mot"); correct(s, V / s / tr / "V03OFF.trc", md / f"{tr}.trc", pers, lambda t, q=q: {c: np.interp(t, q["time"], q[c]) for c in q if c != "time"})
    ms_model(s, "MS-raw", V / s / "static1_v03.trc"); ms_model(s, "MS-pers", md / "static.trc")
    return s


# ---------------- E: IK ----------------
def ik_job(job):
    s, tr, var = job; mot = OUT / "ik" / s / f"{tr}__{var.replace(' ', '_')}.mot"; mot.parent.mkdir(parents=True, exist_ok=True)
    if mot.exists():
        return job
    base = "MS-raw" if var.startswith("MS-raw") else "MS-pers"
    trc = V / s / tr / "V03OFF.trc" if base == "MS-raw" else OUT / "markers" / s / f"{tr}.trc"
    tt = time_grid(s, tr); setup = DATA / s / "OpenSimData/Video/HRNet/2-cameras/IK" / f"{tr}_setup_ik.xml"
    tool = osim.InverseKinematicsTool(str(setup)); m = osim.Model(str(OUT / "models" / s / base / "model.osim")); tool.setModel(m); ts = tool.getIKTaskSet()
    cw = None
    if "HC W" in var:
        cw = {c: float(var.split("W")[-1]) for c in H.ROT}
    elif "fusion" in var:
        c_ = float(var.split("c")[-1]); meta = json.load(open(OUT / "hical" / f"{s}.json")); sd = np.radians(meta["sd_deg"][tr])
        cw = {c: c_ / sd[j] ** 2 for j, c in enumerate(H.ROT)}
        mv = json.load(open(OUT / "markers" / s / "marker_model.json"))["var"]
        orig = {ts.get(i).getName(): ts.get(i).getWeight() for i in range(ts.getSize())}
        paired = [n for n in mv if n in orig]; scale = np.mean([1 / mv[n] for n in paired]) / np.mean([orig[n] for n in paired])
        for i in range(ts.getSize()):
            n = ts.get(i).getName(); ts.get(i).setWeight(1 / mv[n] if n in mv else orig[n] * scale)
    if cw:
        for c, wv in cw.items():
            k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(float(wv)); k.setValueType(osim.IKCoordinateTask.FromFile); ts.cloneAndAppend(k)
        tool.set_coordinate_file(str(OUT / "hical" / f"{s}_{tr}.mot"))
    tool.setMarkerDataFileName(str(trc)); tool.setStartTime(float(tt[0])); tool.setEndTime(float(tt[-1]))
    tool.setOutputMotionFileName(str(mot)); tool.set_report_errors(False); tool.setResultsDir(str(mot.parent)); tool.run()
    return job


# ---------------- F: evaluation ----------------
def eval_job(job):
    s, tr, var = job; tt = time_grid(s, tr); te = tt[::EVSTEP]
    ref = read_mot(DATA / s / "OpenSimData/Mocap/IK" / f"{tr}.mot"); Y = np.stack([np.interp(tt, ref["time"], ref[c]) for c in H.ROT], 1)
    if var == "HiCal angles":
        v = read_mot(OUT / "hical" / f"{s}_{tr}.mot"); X = np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT], 1)
        return dict(s=s, trial=tr, act=C1.ACT and next(a for a, rx in C1.ACT.items() if __import__("re").match(rx, tr)), variant=var,
                    angle_rmse=float(np.sqrt(((X - Y) ** 2).mean(0)).mean()))
    if var == "raw":
        mot, mp = V / s / tr / "V03OFF.mot", V / s / "model_v03.osim"
    else:
        base = "MS-raw" if var.startswith("MS-raw") else "MS-pers"; mot, mp = OUT / "ik" / s / f"{tr}__{var.replace(' ', '_')}.mot", OUT / "models" / s / base / "model.osim"
    mm, ms, mc = T.model_of(next((DATA / s / "OpenSimData/Mocap/Model").glob("*_scaled.osim"))); Ptrue, _ = T.poses(mm, ms, mc, ref, te, [])
    vm, vs, vc = T.model_of(mp); tm, TMK = read_trc(DATA / s / "MarkerData/Mocap" / f"{tr}.trc")
    names = [n for n in (vm.getMarkerSet().get(i).getName() for i in range(vm.getMarkerSet().getSize())) if n.replace("_study", "") in TMK]
    v = read_mot(mot); P, MK = T.poses(vm, vs, vc, v, te, names); X = np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT], 1)
    dt = np.stack([np.linalg.norm(MK[n] - np.stack([np.interp(te, tm, TMK[n.replace("_study", "")][:, k]) for k in range(3)], 1), axis=1) for n in names], 1)
    dj = np.linalg.norm(P - Ptrue, axis=2) * 1000
    return dict(s=s, trial=tr, act=next(a for a, rx in C1.ACT.items() if __import__("re").match(rx, tr)), variant=var,
                angle_rmse=float(np.sqrt(((X - Y) ** 2).mean(0)).mean()), joint_mm=float(np.nanmean(dj)),
                **{f"{j}_mm": float(np.nanmean(dj[:, k])) for k, j in enumerate(T.K.JOINTS)}, marker_true_mm=float(np.sqrt(np.nanmean(dt ** 2)) * 1000))


def summarize(df):
    """paper-style: participant x activity mean -> mean over activities -> mean (and SD) over participants."""
    g = df.groupby(["variant", "s", "act"])[["angle_rmse", "joint_mm"]].mean().groupby(["variant", "s"]).mean()
    rows = []
    for v_, sub in g.groupby(level=0):
        sub = sub.droplevel(0); rows.append(dict(variant=v_, angle=sub.angle_rmse.mean(), angle_sd=sub.angle_rmse.std(), joint=sub.joint_mm.mean(),
                                                  joint_sd=sub.joint_mm.std(), n=len(sub)))
    return pd.DataFrame(rows), g


def loso_pick(g, prefix, grid, fmt):
    """per held-out participant choose the grid value minimising (angle/angle_MS-pers + joint/joint_MS-pers) over the other participants."""
    base = g.loc["MS-pers"]; out = []
    for s in base.index:
        sc = {x: np.mean([g.loc[fmt(x)].loc[o, "angle_rmse"] / base.loc[o, "angle_rmse"] + g.loc[fmt(x)].loc[o, "joint_mm"] / base.loc[o, "joint_mm"]
                          for o in base.index if o != s]) for x in grid}
        x = min(sc, key=sc.get); r = g.loc[fmt(x)].loc[s]; out.append(dict(s=s, chosen=x, angle_rmse=r.angle_rmse, joint_mm=r.joint_mm))
    return pd.DataFrame(out)


def main(stage="all"):
    subs = subjects()
    if stage in ("all", "a"):
        with ProcessPoolExecutor(5) as ex:
            for s in ex.map(stage_a, subs):
                print("A", s, flush=True)
    if stage in ("all", "b", "cd"):
        F = stage_b(); print("B frames", len(F), flush=True)
        with ProcessPoolExecutor(NW) as ex:
            for s in ex.map(stage_cd, [(s, F) for s in subs]):
                print("CD", s, flush=True)
    jobs = [(s, tr, v) for s in subs for tr in json.load(open(OUT / "hical" / f"{s}.json"))["tests"] for v in VARIANTS]
    if stage in ("all", "e"):
        jobs.sort(key=lambda j: -len(time_grid(j[0], j[1])))      # longest first for load balance
        with ProcessPoolExecutor(NW) as ex:
            for i, _ in enumerate(ex.map(ik_job, jobs)):
                if i % 50 == 0:
                    print("E", i, "/", len(jobs), flush=True)
    if stage in ("all", "f"):
        ev = [(s, tr, v) for s in subs for tr in json.load(open(OUT / "hical" / f"{s}.json"))["tests"] for v in ["raw", "HiCal angles"] + VARIANTS]
        with ProcessPoolExecutor(NW) as ex:
            df = pd.DataFrame(list(ex.map(eval_job, ev)))
        df.to_csv(OUT / "eval.csv", index=False); report(df)


def report(df):
    sm, g = summarize(df[df.variant != "HiCal angles"]); ga = df.groupby(["variant", "s", "act"]).angle_rmse.mean().groupby(["variant", "s"]).mean()
    lw = loso_pick(g, "W", WGRID, lambda x: f"MS-pers+HC W{x}"); lc = loso_pick(g, "c", CGRID, lambda x: f"MS-pers+fusion c{x}")
    raw = g.loc["raw"]; lines = ["# 10-participant LOSO, fixed body model (mocap-scaled), calibration = one trial per activity\n",
                                 "| variant | angle RMSE (deg) | joint centres (mm) | participants better than raw: angle / joint |", "|---|---|---|---|"]
    def row(name, a, j, sub):
        ba = int((sub.angle_rmse < raw.angle_rmse.loc[sub.index]).sum()) if sub is not None else "-"; bj = int((sub.joint_mm < raw.joint_mm.loc[sub.index]).sum()) if sub is not None and "joint_mm" in sub else "-"
        lines.append(f"| {name} | {a} | {j} | {ba} / {bj} |")
    for v_ in ["raw", "HiCal angles"] + VARIANTS:
        if v_ == "HiCal angles":
            a = ga.loc[v_]; lines.append(f"| HiCal angles (no IK) | {a.mean():.2f} ± {a.std():.2f} | - | {int((a < ga.loc['raw']).sum())} / - |"); continue
        r = sm[sm.variant == v_].iloc[0]; row(v_, f"{r.angle:.2f} ± {r.angle_sd:.2f}", f"{r.joint:.1f} ± {r.joint_sd:.1f}", g.loc[v_])
    for nm, L in (("MS-pers+HC, W by LOSO", lw), ("MS-pers+fusion, c by LOSO", lc)):
        L = L.set_index("s"); row(f"{nm} (chosen {dict(L.chosen.value_counts())})", f"{L.angle_rmse.mean():.2f} ± {L.angle_rmse.std():.2f}", f"{L.joint_mm.mean():.1f} ± {L.joint_mm.std():.1f}", L)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
