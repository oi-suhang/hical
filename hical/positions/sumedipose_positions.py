# Part of the HiCal code release. Research-stage name: sumedi_ms_20261103.py (see docs/MODULE_MAP.md).
"""SUMediPose replication of the fixed-geometry marker + angle combination (OpenCap version: hical.positions.opencap_positions).
Per held-out participant s (10 subjects, 2cam C2+C3, activities walk A1 / squat A3 / squat jump A8, 2 reps; calibration = one random
trial per activity, tests = the other trial of each activity):
  A  HiCal (frozen v4, hical.core.evaluation.Fold, cfg "sumedi") angle predictions for the tests on the loader grid (hical.core.model.load_sumedi:
     mocap frames inside the video/mocap overlap; walk = mocap-front frames, video IK = 1-s restarts from outputs/s4)
  B  per-frame body-frame offsets of the 19 paired markers (video v0.3 "_study" vs Plug-in-Gait mapped to OpenCap mocap names) for all
     trials, video model posed by the raw video IK
  C  marker calibration from the 9 other participants + s's calibration trials (offset-only, shrunk; hical.positions.opencap_positions.marker_model)
  D  fixed geometry: s's mocap-scaled body sizes (manualScale, ratio mocap-scaled / mocap-generic geometry factors) applied to the video
     generic model, video markers placed by MarkerPlacer from the raw / calibrated static window (first 1 s of A3D1, as the original scaling)
  E  IK variants: MS-raw, MS-raw+HC W0.03, MS-pers, MS-pers+HC W{0.01,0.03,0.1}; walk = 1-s restart windows clipped to the front segments
  F  truth evaluation (angles vs mocap IK; joint centres vs mocap-scaled model + mocap IK; model markers vs measured markers) and
     outer-LOSO choice of W (hical.positions.opencap_positions.loso_pick)
Output: outputs/hical.positions.sumedipose_positions/{hical,markers,models,ik}/..., eval.csv, summary.md.  Usage: python -m hical.positions.sumedipose_positions [stage]"""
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

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.core.model as H  # noqa: E402
import hical.positions.opencap_positions as FT  # noqa: E402
import hical.positions.marker_calibration as MC  # noqa: E402
import hical.positions.reference_scaled_model as MM  # noqa: E402
import hical.positions.ik_truth as T  # noqa: E402
import hical.preprocessing.sumedipose_ik as P  # noqa: E402
from hical.preprocessing.opencap_io import read_mot  # noqa: E402
from hical.preprocessing.opencap_v01_ik import write_trc  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim, MODEL_STEM  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

SU = P.OUT; OUT = Path(f"{_hp.OUT}/" + (("sumedi_ms_synth_full_20261105" if H.C5.FULL else "sumedi_ms_synth_20261104") if __import__("os").environ.get("HICAL_SRC") == "synth" else "sumedi_ms_full_20261104" if H.C5.FULL else "sumedi_ms_20261103"))   # env SUMEDI_SET=full: all subjects, D1-D3
for d in ("hical", "markers", "models", "ik"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
ACTS = H.SU_ACTS; ACODE = {"A1": "walk", "A3": "squat", "A8": "sqj"}; NW = 6; EVSTEP = 3; STEP = 3; FS = 60.0
SETUP = P.VID / "IK/DJ1_setup_ik.xml"; VGEN = P.VID / "Model" / f"{MODEL_STEM}_generic.osim"; MGEN = P.MOC / "Model" / f"{MODEL_STEM}_generic.osim"
WGRID = [0.01, 0.03, 0.1]
VARIANTS = ["MS-raw", "MS-raw+HC W0.03", "MS-pers"] + [f"MS-pers+HC W{w}" for w in WGRID]
_M = {}


def act(tr):
    return ACODE[tr[:2]]


def raw_video(s, tr):
    """raw video IK as used by HiCal: walk = 1-s restarted windows concatenated, other activities = whole-trial IK."""
    if tr.startswith("A1"):
        ps = sorted(p for p in (H.S4 / s).glob(f"{tr}_W1_*.mot") if "marker" not in p.name); vs = [read_mot(p) for p in ps]
        t = np.concatenate([v["time"] for v in vs]); o = np.argsort(t)
        return {c: np.concatenate([v[c] for v in vs])[o] for c in vs[0]}
    return read_mot(SU / s / f"{tr}_video_2cam.mot")


def grid(s, tr):
    """the loader's frame grid (hical.core.model.load_sumedi): mocap times in the overlap; walk restricted to mocap-front frames."""
    m = read_mot(SU / s / f"{tr}_mocap.mot"); v = raw_video(s, tr); t = m["time"]
    lo, hi = max(t[0], v["time"][0]), min(t[-1], v["time"][-1]); k = (t >= lo) & (t <= hi) & (t < H.C5.mocap_end(s, tr)); tt = t[k]
    if tr.startswith("A1"):
        tt = tt[H.C5.front_mask(m["pelvis_rotation"][k])]
    return tt


def windows(s, tr):
    """IK time windows: walk = the s4 1-s restart edges clipped to contiguous front segments; others = the whole grid."""
    tt = grid(s, tr)
    if not tr.startswith("A1"):
        return [(tt[0], tt[-1])]
    v0 = read_mot(SU / s / f"{tr}_video_2cam.mot")["time"][0]; brk = np.where(np.diff(tt) > 1.5 / FS)[0]
    out = []
    for a, b in zip(np.r_[0, brk + 1], np.r_[brk, len(tt) - 1]):
        lo, hi = tt[a], tt[b]; e = v0 + np.floor((lo - v0) * (1 + 1e-9)) * 1.0
        while e <= hi:
            w0, w1 = max(e, lo), min(e + 1.0 - 1 / FS, hi)
            if w1 - w0 >= 2 / FS:
                out.append((w0, w1))
            e += 1.0
    return out


def write_mot(path, t, cols, X):
    FT.write_mot(path, t, cols, X)


def vmodel(s):
    if s not in _M:
        m = osim.Model(str(SU / s / "model_video_2cam.osim")); st = m.initSystem(); cs = m.getCoordinateSet()
        _M[s] = (m, st, {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())})
    return _M[s]


def subjects():
    return sorted({d["s"] for d in H.load_sumedi()}, key=lambda s: int(s[1:]))     # subjects with at least one usable trial


def calib(s, trials):
    rng = np.random.default_rng(zlib.crc32(f"sumedi_ms|{s}".encode()))
    return sorted(rng.choice(sorted(t for t, a in trials if a == ac)) for ac in ACTS if any(a == ac for _, a in trials))


# ---------------- A: HiCal ----------------
def stage_a(s):
    meta = OUT / "hical" / f"{s}.json"
    if meta.exists():
        return s
    import hical.core.evaluation as FA
    TT = H.load_sumedi(); own = [d for d in TT if d["s"] == s]; cal = calib(s, [(d["t"], d["a"]) for d in own])
    F = FA.Fold(TT, s, ACTS, {}, "sumedi"); C = [d for d in own if d["t"] in cal]; tests = [d for d in own if d["t"] not in cal]
    Pr, Vv, k, w = F.predict(C, tests)
    for d, x in zip(tests, Pr["final"]):
        tt = grid(s, d["t"]); assert len(tt) == len(x), (s, d["t"], len(tt), len(x))
        write_mot(OUT / "hical" / f"{s}_{d['t']}.mot", tt, H.ROT, x)
    json.dump(dict(calib=cal, tests=[d["t"] for d in tests], w={a: float(x) for a, x in w.items()}), open(meta, "w"))
    return s


# ---------------- B/C: markers ----------------
def frames(job):
    """per-frame body-frame offsets (F, M, 3) of the paired markers + raw video angles (F, 18) for one trial (grid frames, every STEP)."""
    s, tr = job; m, st, co = vmodel(s); q = raw_video(s, tr); tt = grid(s, tr)[::STEP]
    tv, VM = read_trc(SU / s / f"{tr}_video_2cam.trc"); tm, TM = read_trc(SU / s / f"{tr}_mocap.trc")
    names = sorted(n for n in VM if MC.mocap_name(n) in TM and m.getMarkerSet().contains(n)); G = m.getGround(); Dl, X = [], []
    for ti in tt:
        row = {c: np.interp(ti, q["time"], q[c]) for c in q if c != "time"}; MC.pose(m, st, co, row); fr = []
        for n in names:
            d = np.array([np.interp(ti, tv, VM[n][:, k]) - np.interp(ti, tm, TM[MC.mocap_name(n)][:, k]) for k in range(3)])
            fr.append(G.expressVectorInAnotherFrame(st, osim.Vec3(*d), MC.body_of(m, n)).to_numpy() if np.isfinite(d).all() else np.full(3, np.nan))
        Dl.append(fr); X.append([row[c] for c in H.ROT])
    return job, (names, np.array(Dl), np.array(X))


def stage_b():
    f = OUT / "markers" / "frames.npz"
    if f.exists():
        return np.load(f, allow_pickle=True)["F"].item()
    TT = H.load_sumedi(); jobs = [(d["s"], d["t"]) for d in TT]
    with ProcessPoolExecutor(NW) as ex:
        F = dict(ex.map(frames, jobs))
    np.savez(f, F=np.array(F, dtype=object)); return F


def correct(s, src, dst, offsets, rows, keep=None):
    m, st, co = vmodel(s); t, MK = read_trc(src)
    if keep is not None:
        k = (t >= keep[0] - 1e-6) & (t <= keep[1] + 1e-6); t = t[k]; MK = {n: v[k] for n, v in MK.items()}
    MK = {n: v.copy() for n, v in MK.items()}
    for i in range(len(t)):
        if offsets:
            MC.pose(m, st, co, rows(t[i]))
        for n, off in offsets.items():
            if n in MK:
                MK[n][i] = MK[n][i] - MC.body_of(m, n).expressVectorInGround(st, osim.Vec3(*off)).to_numpy()
    write_trc(dst, t, MK, 60)


def static_trial(s):
    """A3D1 as in hical.preprocessing.sumedipose_ik (A8D1 for a subject without squat video, e.g. S2)."""
    return "A3D1" if (SU / s / "A3D1_video_2cam.trc").exists() else "A8D1"


def static_window(s):
    """first 1 s of the static-trial video markers (hical.preprocessing.sumedipose_ik.STATIC, clipped to the video start)."""
    tv, _ = read_trc(SU / s / f"{static_trial(s)}_video_2cam.trc"); a = max(P.STATIC[1] / FS, tv[0]); return a, a + 59 / FS


# ---------------- D: fixed-geometry models ----------------
def ms_model(s, name, static_trc, win):
    od = OUT / "models" / s / name; od.mkdir(parents=True, exist_ok=True)
    if (od / "model.osim").exists():
        return od / "model.osim"
    g0 = MM.scale_factors(MGEN); sm = MM.scale_factors(SU / s / "model_mocap.osim")
    xml = "".join(f'<Scale name="{b}"><scales> {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}</scales><segment>{b}</segment><apply>true</apply></Scale>'
                  for b, v in ((b, sm[b] / g0[b]) for b in sm if b in g0))
    (od / "scales.xml").write_text(f'<?xml version="1.0" encoding="UTF-8" ?><OpenSimDocument Version="40000"><ScaleSet name="mocap"><objects>{xml}</objects><groups /></ScaleSet></OpenSimDocument>')
    tool = osim.ScaleTool(str(P.VID / "Model" / f"{MODEL_STEM}_setup_scale.xml")); tool.getGenericModelMaker().setModelFileName(str(VGEN))
    msc = tool.getModelScaler(); order = osim.ArrayStr(); order.append("manualScale"); msc.setScalingOrder(order); msc.setScaleSetFile(str(od / "scales.xml"))
    tr = osim.ArrayDouble(); tr.append(win[0]); tr.append(win[1])
    for x in (msc, tool.getMarkerPlacer()):
        x.setMarkerFileName(str(static_trc)); x.setTimeRange(tr)
    msc.setOutputModelFileName(str(od / "model_scaled_only.osim")); tool.getMarkerPlacer().setOutputModelFileName(str(od / "model.osim"))
    tool.getMarkerPlacer().setOutputMotionFileName(str(od / "static.mot")); tool.setPathToSubject(""); tool.run()
    hip = []
    for p in (od / "model.osim", SU / s / "model_mocap.osim"):
        m = osim.Model(str(p)); hip.append(m.getJointSet().get("hip_r").get_frames(0).get_translation().to_numpy() * 1000)   # keep m alive
    print(s, name, "hip_r video-MS", hip[0].round(1), "mocap", hip[1].round(1), flush=True)
    return od / "model.osim"


def stage_cd(job):
    s, F = job; meta = json.load(open(OUT / "hical" / f"{s}.json")); md = OUT / "markers" / s; md.mkdir(exist_ok=True)
    pers, var = FT.marker_model(F, s, meta["calib"]); json.dump(dict(var=var, pers={n: v.tolist() for n, v in pers.items()}), open(md / "marker_model.json", "w"))
    qs = read_mot(SU / s / "model_video_2cam.static.mot"); row0 = {c: qs[c][0] for c in qs if c != "time"}; win = static_window(s)
    for nm, off in (("static_raw", {}), ("static_pers", pers)):
        if not (md / f"{nm}.trc").exists():
            correct(s, SU / s / f"{static_trial(s)}_video_2cam.trc", md / f"{nm}.trc", off, lambda t: row0, keep=win)
    for tr in meta["tests"]:
        if not (md / f"{tr}.trc").exists():
            q = raw_video(s, tr); correct(s, SU / s / f"{tr}_video_2cam.trc", md / f"{tr}.trc", pers, lambda t, q=q: {c: np.interp(t, q["time"], q[c]) for c in q if c != "time"})
    ms_model(s, "MS-raw", md / "static_raw.trc", win); ms_model(s, "MS-pers", md / "static_pers.trc", win)
    return s


# ---------------- E: IK ----------------
def ik_job(job):
    s, tr, var = job; mot = OUT / "ik" / s / f"{tr}__{var.replace(' ', '_')}.mot"; mot.parent.mkdir(parents=True, exist_ok=True)
    if mot.exists():
        return job
    base = "MS-raw" if var.startswith("MS-raw") else "MS-pers"
    trc = SU / s / f"{tr}_video_2cam.trc" if base == "MS-raw" else OUT / "markers" / s / f"{tr}.trc"; parts = []
    for i, (a, b) in enumerate(windows(s, tr)):
        tool = osim.InverseKinematicsTool(str(SETUP)); m = osim.Model(str(OUT / "models" / s / base / "model.osim")); tool.setModel(m); ts = tool.getIKTaskSet()
        if "HC W" in var:
            for c in H.ROT:
                k = osim.IKCoordinateTask(); k.setName(c); k.setApply(True); k.setWeight(float(var.split("W")[-1])); k.setValueType(osim.IKCoordinateTask.FromFile); ts.cloneAndAppend(k)
            tool.set_coordinate_file(str(OUT / "hical" / f"{s}_{tr}.mot"))
        pm = mot.with_name(f"{mot.stem}_part{i:03d}.mot"); tool.setName(pm.stem)
        tool.setMarkerDataFileName(str(trc)); tool.setStartTime(float(a)); tool.setEndTime(float(b))
        tool.setOutputMotionFileName(str(pm)); tool.set_report_errors(False); tool.setResultsDir(str(mot.parent)); tool.run(); parts.append(pm)
    vs = [read_mot(p) for p in parts]; cols = [c for c in vs[0] if c != "time"]
    write_mot(mot, np.concatenate([v["time"] for v in vs]), cols, np.concatenate([np.stack([v[c] for c in cols], 1) for v in vs]))
    for p in parts:
        p.unlink()
    return job


# ---------------- F: evaluation ----------------
def eval_job(job):
    s, tr, var = job; tt = grid(s, tr); te = tt[::EVSTEP]
    ref = read_mot(SU / s / f"{tr}_mocap.mot"); Y = np.stack([np.interp(tt, ref["time"], ref[c]) for c in H.ROT], 1)
    base = dict(s=s, trial=tr, act=act(tr), variant=var)
    if var == "HiCal angles":
        v = read_mot(OUT / "hical" / f"{s}_{tr}.mot"); X = np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT], 1)
        return dict(**base, angle_rmse=H.rmse(H.C5.wrap(X), Y))
    if var == "raw":
        v, mp = raw_video(s, tr), SU / s / "model_video_2cam.osim"
    else:
        b_ = "MS-raw" if var.startswith("MS-raw") else "MS-pers"; v, mp = read_mot(OUT / "ik" / s / f"{tr}__{var.replace(' ', '_')}.mot"), OUT / "models" / s / b_ / "model.osim"
    mm, ms, mc = T.model_of(SU / s / "model_mocap.osim"); Ptrue, _ = T.poses(mm, ms, mc, ref, te, [])
    vm, vs, vc = T.model_of(mp); tm, TMK = read_trc(SU / s / f"{tr}_mocap.trc")
    names = [n for n in (vm.getMarkerSet().get(i).getName() for i in range(vm.getMarkerSet().getSize())) if MC.mocap_name(n) in TMK]
    Pv, MK = T.poses(vm, vs, vc, v, te, names); X = np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT], 1)
    dt = np.stack([np.linalg.norm(MK[n] - np.stack([np.interp(te, tm, TMK[MC.mocap_name(n)][:, k]) for k in range(3)], 1), axis=1) for n in names], 1)
    dj = np.linalg.norm(Pv - Ptrue, axis=2) * 1000
    return dict(**base, angle_rmse=H.rmse(H.C5.wrap(X), Y), joint_mm=float(np.nanmean(dj)), **{f"{j}_mm": float(np.nanmean(dj[:, k])) for k, j in enumerate(T.K.JOINTS)},
                marker_true_mm=float(np.sqrt(np.nanmean(dt ** 2)) * 1000))


def report(df):
    sm, g = FT.summarize(df[df.variant != "HiCal angles"]); ga = df.groupby(["variant", "s", "act"]).angle_rmse.mean().groupby(["variant", "s"]).mean()
    lw = FT.loso_pick(g, "W", WGRID, lambda x: f"MS-pers+HC W{x}"); raw = g.loc["raw"]
    lines = [f"# SUMediPose {g.index.get_level_values(1).nunique()}-participant LOSO (2cam), fixed body model (mocap-scaled), calibration = one trial per activity\n",
             "| variant | angle RMSE (deg) | joint centres (mm) | participants better than raw: angle / joint |", "|---|---|---|---|"]
    for v_ in ["raw", "HiCal angles"] + VARIANTS:
        if v_ == "HiCal angles":
            a = ga.loc[v_]; lines.append(f"| HiCal angles (no IK) | {a.mean():.2f} ± {a.std():.2f} | - | {int((a < ga.loc['raw']).sum())} / - |"); continue
        r = sm[sm.variant == v_].iloc[0]; sub = g.loc[v_]
        lines.append(f"| {v_} | {r.angle:.2f} ± {r.angle_sd:.2f} | {r.joint:.1f} ± {r.joint_sd:.1f} | {int((sub.angle_rmse < raw.angle_rmse).sum())} / {int((sub.joint_mm < raw.joint_mm).sum())} |")
    L = lw.set_index("s")
    lines.append(f"| MS-pers+HC, W by LOSO (chosen {dict(L.chosen.value_counts())}) | {L.angle_rmse.mean():.2f} ± {L.angle_rmse.std():.2f} | "
                 f"{L.joint_mm.mean():.1f} ± {L.joint_mm.std():.1f} | {int((L.angle_rmse < raw.angle_rmse).sum())} / {int((L.joint_mm < raw.joint_mm).sum())} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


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
    tests = {s: json.load(open(OUT / "hical" / f"{s}.json"))["tests"] for s in subs}
    if stage in ("all", "e"):
        jobs = [(s, tr, v) for s in subs for tr in tests[s] for v in VARIANTS]
        with ProcessPoolExecutor(NW) as ex:
            for i, _ in enumerate(ex.map(ik_job, jobs)):
                if i % 20 == 0:
                    print("E", i, "/", len(jobs), flush=True)
    if stage in ("all", "f"):
        ev = [(s, tr, v) for s in subs for tr in tests[s] for v in ["raw", "HiCal angles"] + VARIANTS]
        with ProcessPoolExecutor(NW) as ex:
            df = pd.DataFrame(list(ex.map(eval_job, ev)))
        df.to_csv(OUT / "eval.csv", index=False); report(df)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
