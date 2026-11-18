# Part of the HiCal code release. Research-stage name: marker_cal_pilot_20261102.py (see docs/MODULE_MAP.md).
"""Marker-level calibration pilot (HiCal-M, offset-only).
Error model per paired marker m (video v0.3 "<name>_study" vs measured mocap "<name>", 25 pairs), expressed in the marker's parent-body frame
taken from the RAW video IK (video only): d = mu_m + b_{s,m} + noise.  mu = population mean of subject means (training subjects); personal
offset b by shrinkage tau^2 / (tau^2 + sigma^2 / n) of the calibration-trial mean (per marker and axis; tau^2 between-subject, sigma^2
between-trial variance of trial means).  Unpaired markers are left unchanged.
Pipeline for the held-out subject: correct the static markers (static pose from static_v03.mot) -> re-scale with the dataset video scale setup
(MarkerPlacer on, so constant local offsets are absorbed into the model; the correction acts through scaling) -> correct the test-trial
markers frame by frame (body frames from the raw video IK) -> IK with the dataset video IK setup.
Pilot: test subject3, training = other 9 subjects, calibration = walking2 + squatsAsym1 + STS1 + DJ2 (as Fig. 3), test = squats1 + DJ1.
Variants: M-pop (mu), M-pers (mu + b from all calibration trials), M-act (mu + b from the same-activity calibration trial),
M-oracle (the test trial's own mean offset for the dynamic markers, M-pers offsets for the static; reference only).
Output: outputs/marker_cal_20261102/<variant>/{model.osim, static.trc, <trial>.trc, <trial>.mot}, offsets.npz, pilot.csv"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.positions.ik_coordinate_tasks as K  # noqa: E402
import hical.positions.ik_truth as T  # noqa: E402
import hical.core.model as H  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402
from hical.preprocessing.opencap_v01_ik import write_trc  # noqa: E402
from hical.preprocessing.opencap_ideal_keypoints import osim, MODEL_STEM  # noqa: E402
from hical.preprocessing.opencap_keypoint_errors import read_trc  # noqa: E402

V = Path(f"{_hp.OUT}/v03off"); OUT = Path(f"{_hp.OUT}/marker_cal_20261102"); OUT.mkdir(parents=True, exist_ok=True)
TEST_S = "subject3"; CAL = ["walking2", "squatsAsym1", "STS1", "DJ2"]; TESTS = ["squats1", "DJ1"]; STEP_TR = 10
ACT = lambda t: "walk" if t.startswith("walk") else "squat" if t.startswith("squat") else "sts" if t.startswith("STS") else "dj"
_M = {}
# HICAL_M_HJC=1 also pairs the video hip-joint-centre markers with the mocap HJC virtual markers (names differ; env so worker processes see it)
ALIAS = {"RHJC_study": "R_HJC", "LHJC_study": "L_HJC"} if __import__("os").environ.get("HICAL_M_HJC") == "1" else {}
# HICAL_M_ARM=1 also pairs the video arm markers with the mocap arm markers (lateral elbow/wrist = radial side; hical.positions.arms)
if __import__("os").environ.get("HICAL_M_ARM") == "1":
    ALIAS.update({f"{v}_{a}_study": f"{m}_{b}" for v, m in (("r", "R"), ("L", "L")) for a, b in
                  (("shoulder", "Shoulder"), ("lelbow", "elbow_lat"), ("melbow", "elbow_med"), ("lwrist", "wrist_radius"), ("mwrist", "wrist_ulna"))})
mocap_name = lambda n: ALIAS.get(n, n.replace("_study", ""))


def model(s):
    if s not in _M:
        m = osim.Model(str(V / s / "model_v03.osim")); st = m.initSystem(); cs = m.getCoordinateSet()
        _M[s] = (m, st, {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())})
    return _M[s]


def pose(m, st, co, row):
    for c, v in row.items():
        if c in co and not c.endswith("_beta"):
            co[c].setValue(st, np.radians(v) if co[c].getMotionType() == 1 else v, False)
    m.assemble(st); m.realizePosition(st)


def body_of(m, n):
    return m.getBodySet().get(m.getMarkerSet().get(n).getParentFrameName().split("/")[-1])


def trial_offsets(job):
    """mean local-frame offset per paired marker for one (subject, trial), frames every STEP_TR."""
    s, tr = job; m, st, co = model(s)
    f = DATA / s / "MarkerData/Mocap" / f"{tr}.trc"; mot = V / s / tr / "V03OFF.mot"
    if not (f.exists() and mot.exists()):
        return job, None
    tv, VM = read_trc(V / s / tr / "V03OFF.trc"); tm, TM = read_trc(f); q = read_mot(mot)
    pairs = [n for n in VM if mocap_name(n) in TM and m.getMarkerSet().contains(n)]; G = m.getGround(); acc = {n: [] for n in pairs}
    for i in range(0, len(tv), STEP_TR):
        if tv[i] < tm[0] or tv[i] > tm[-1] or tv[i] < q["time"][0] or tv[i] > q["time"][-1]:
            continue
        pose(m, st, co, {c: np.interp(tv[i], q["time"], q[c]) for c in q if c != "time"})
        for n in pairs:
            y = np.array([np.interp(tv[i], tm, TM[mocap_name(n)][:, k]) for k in range(3)]); d = VM[n][i] - y
            if np.isfinite(d).all():
                acc[n].append(G.expressVectorInAnotherFrame(st, osim.Vec3(*d), body_of(m, n)).to_numpy())
    return job, {n: np.mean(v, 0) for n, v in acc.items() if len(v) >= 3}


def stats(D, train_subs, markers):
    """mu, tau2, sigma2 per marker (3,) from trial means of training subjects."""
    out = {}
    for n in markers:
        subm, within, ns = [], [], []
        for s in train_subs:
            X = np.array([o[n] for (s2, _), o in D.items() if s2 == s and n in o])
            if len(X):
                subm.append(X.mean(0)); ns.append(len(X))
                if len(X) >= 2:
                    within.append(X.var(0, ddof=1))
        subm = np.array(subm); sig2 = np.mean(within, 0); tau2 = np.clip(subm.var(0, ddof=1) - np.mean([sig2 / k for k in ns], 0), 0, None)
        out[n] = (subm.mean(0), tau2, sig2)
    return out


def shrink(st_, cal_means):
    mu, tau2, sig2 = st_
    if not cal_means:
        return mu
    k = len(cal_means); return mu + tau2 / (tau2 + sig2 / k + 1e-12) * (np.mean(cal_means, 0) - mu)


def correct_trc(src, dst, offsets, q_rows):
    """subtract body-frame offsets (expressed in ground with the raw-IK pose of each frame) from the paired markers; q_rows(t) -> coord dict."""
    m, st, co = model(TEST_S); t, MK = read_trc(src); MK = {n: v.copy() for n, v in MK.items()}
    for i in range(len(t)):
        pose(m, st, co, q_rows(t[i]))
        for n, off in offsets.items():
            MK[n][i] = MK[n][i] - body_of(m, n).expressVectorInGround(st, osim.Vec3(*off)).to_numpy()
    write_trc(dst, t, MK, 100)


def run_variant(job):
    name, off_static, off_dyn = job; od = OUT / name; od.mkdir(exist_ok=True)
    vdir = DATA / TEST_S / "OpenSimData/Video/HRNet/2-cameras"
    qs = read_mot(V / TEST_S / "static_v03.mot"); row0 = {c: qs[c][0] for c in qs if c != "time"}
    correct_trc(V / TEST_S / "static1_v03.trc", od / "static.trc", off_static, lambda t: row0)
    tool = osim.ScaleTool(str(vdir / "Model" / f"{MODEL_STEM}_setup_scale.xml"))
    tool.getGenericModelMaker().setModelFileName(str(vdir / "Model" / f"{MODEL_STEM}_generic.osim"))
    tool.getModelScaler().setMarkerFileName(str(od / "static.trc")); tool.getMarkerPlacer().setMarkerFileName(str(od / "static.trc"))
    tool.getModelScaler().setOutputModelFileName(str(od / "model_scaled_only.osim")); tool.getMarkerPlacer().setOutputModelFileName(str(od / "model.osim"))
    tool.getMarkerPlacer().setOutputMotionFileName(str(od / "static.mot")); tool.setPathToSubject(""); tool.run()
    for tr in TESTS:
        q = read_mot(V / TEST_S / tr / "V03OFF.mot"); rows = lambda t: {c: np.interp(t, q["time"], q[c]) for c in q if c != "time"}
        correct_trc(V / TEST_S / tr / "V03OFF.trc", od / f"{tr}.trc", off_dyn[tr], rows)
        tt = read_mot(K.ANIM / f"{tr}_mocap.mot")["time"]
        ik = osim.InverseKinematicsTool(str(K.SETUP / f"{tr}_setup_ik.xml")); mm = osim.Model(str(od / "model.osim")); ik.setModel(mm)
        ik.setMarkerDataFileName(str(od / f"{tr}.trc")); ik.setStartTime(float(tt[0])); ik.setEndTime(float(tt[-1]))
        ik.setOutputMotionFileName(str(od / f"{tr}.mot")); ik.set_report_errors(False); ik.setResultsDir(str(od)); ik.run()
    return name


def evaluate(job):
    """angles vs mocap IK, joint centres vs mocap-model truth, markers vs measured / v0.3 video markers (as hical.positions.ik_truth)."""
    tr, name, mot, mpath = job; S = T.STEP
    ref = read_mot(K.ANIM / f"{tr}_mocap.mot"); tt = ref["time"][::S]; Y = np.stack([ref[c][::S] for c in H.ROT], 1)
    mm, ms, mc = T.model_of(next((T.MOC / "Model").glob("*_scaled.osim"))); Ptrue, _ = T.poses(mm, ms, mc, read_mot(T.MOC / "IK" / f"{tr}.mot"), tt, [])
    vm, vs, vc = T.model_of(mpath)
    tv, VMK = read_trc(V / TEST_S / tr / "V03OFF.trc"); tm, TMK = read_trc(DATA / TEST_S / "MarkerData/Mocap" / f"{tr}.trc")
    names = [n for n in VMK if vm.getMarkerSet().contains(n)]; pair = {n: n.replace("_study", "") for n in names if n.replace("_study", "") in TMK}
    v = read_mot(mot); P, MK = T.poses(vm, vs, vc, v, tt, names)
    X = np.stack([np.interp(tt, v["time"], v[c]) for c in H.ROT], 1)
    iv = lambda t, A: np.stack([np.interp(tt, t, A[:, k]) for k in range(3)], 1)
    dv = np.stack([np.linalg.norm(MK[n] - iv(tv, VMK[n]), axis=1) for n in names], 1)
    dt = np.stack([np.linalg.norm(MK[n] - iv(tm, TMK[t_]), axis=1) for n, t_ in pair.items()], 1); dj = np.linalg.norm(P - Ptrue, axis=2) * 1000
    return dict(trial=tr, variant=name, angle_rmse=float(np.sqrt(((X - Y) ** 2).mean(0)).mean()), joint_true_mm=float(np.nanmean(dj)),
                **{f"{j}_true_mm": float(np.nanmean(dj[:, k])) for k, j in enumerate(K.JOINTS)},
                marker_true_mm=float(np.sqrt(np.nanmean(dt ** 2)) * 1000), marker_video_mm=float(np.sqrt(np.nanmean(dv ** 2)) * 1000),
                **{f"rmse_{c}": float(np.sqrt(((X[:, k] - Y[:, k]) ** 2).mean())) for k, c in enumerate(H.ROT)})


VARS = ["M-pop", "M-pers", "M-act", "M-oracle"]


def build_offsets():
    """trial offsets for all subjects -> population stats on the training subjects -> pop / personal / same-activity offsets for TEST_S."""
    jobs = [(sd.name, td.name) for sd in sorted(V.glob("subject*")) for td in sorted(p for p in sd.iterdir() if p.is_dir()) if (td / "V03OFF.trc").exists()]
    with ProcessPoolExecutor(6) as ex:      # 14 workers ran out of memory (16 GB machine)
        D = {k: o for k, o in ex.map(trial_offsets, jobs) if o}
    markers = sorted({n for o in D.values() for n in o}); train = sorted({s for s, _ in D if s != TEST_S})
    ST = stats({k: o for k, o in D.items() if k[0] != TEST_S}, train, markers)
    own = {tr: D[(TEST_S, tr)] for tr in CAL + TESTS if (TEST_S, tr) in D}
    print("training subjects", len(train), "trials", sum(k[0] != TEST_S for k in D), "| paired markers", len(markers), flush=True)
    pop = {n: ST[n][0] for n in markers}
    pers = {n: shrink(ST[n], [own[c][n] for c in CAL if c in own and n in own[c]]) for n in markers}
    act = {tr: {n: shrink(ST[n], [own[c][n] for c in CAL if c in own and ACT(c) == ACT(tr) and n in own[c]]) for n in markers} for tr in TESTS}
    return markers, own, pop, pers, act


def main():
    if sys.argv[1:] == ["eval"]:      # models and IK already built: evaluation only
        return evaluate_all()
    markers, own, pop, pers, act = build_offsets()
    stat_or = pers      # oracle static = calibrated personal offsets (the static trial has no own-offset estimate here)
    var = [("M-pop", pop, {tr: pop for tr in TESTS}), ("M-pers", pers, {tr: pers for tr in TESTS}), ("M-act", pers, act),
           ("M-oracle", {n: stat_or.get(n, pers[n]) for n in markers}, {tr: {n: own[tr].get(n, pers[n]) for n in markers} for tr in TESTS})]
    np.savez(OUT / "offsets.npz", **{f"{v}|{n}": o[n] for v, o, _ in var for n in o})
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(run_variant, var))
    evaluate_all()


def evaluate_all():
    ev = [(tr, "raw", V / TEST_S / tr / "V03OFF.mot", K.MODEL) for tr in TESTS] + [(tr, "hical-posthoc", K.ANIM / f"{tr}_final.mot", K.MODEL) for tr in TESTS]
    ev += [(tr, "hical+IK W0.03", K.OUT / f"{tr}_W0.03.mot", K.MODEL) for tr in TESTS] + [(tr, v, OUT / v / f"{tr}.mot", OUT / v / "model.osim") for v in VARS for tr in TESTS]
    with ProcessPoolExecutor(8) as ex:
        df = pd.DataFrame(list(ex.map(evaluate, ev)))
    df.to_csv(OUT / "pilot.csv", index=False)
    print(df[["trial", "variant", "angle_rmse", "joint_true_mm", "tibia_r_true_mm", "marker_true_mm", "marker_video_mm"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
