# Part of the HiCal code release. Research-stage name: marker_pose_20261102.py (see docs/MODULE_MAP.md).
"""Pose-dependent marker calibration pilot.  Extends the offset-only marker calibration (hical.positions.marker_calibration, M-pers)
with a population pose term, as HiCal does for angles: body-frame offset of paired marker m in activity a at frame t
    d_m(t) = mu_m + b_m + G_{a,m} (z(t) - mean_trial z),   z = first K principal components of the 18 RAW video angles (per activity, PCA on
training frames; video only).  G (K x 3) by within-trial-centred ridge on the 9 training subjects; mu + b are the M-pers offsets.  The static
trial (pose term = 0) and hence the re-scaled model are those of M-pers, so the pose term acts only on the dynamic IK.
Steps: per-frame offsets of all trials -> fit G -> marker-level check on subject3's 16 trials (within-trial RMS before/after) -> correct
squats1 + DJ1 -> IK with the M-pers model (alone and + HiCal W = 0.03) -> truth evaluation.
Output: outputs/marker_cal_20261102/MP-pers/..., marker_pose.csv.  Usage: python -m hical.positions.marker_pose_term"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.positions.marker_calibration as MC  # noqa: E402
import hical.positions.marker_calibration_combo as CB  # noqa: E402

K_, H, osim, read_mot, read_trc, DATA = MC.K, MC.H, MC.osim, MC.read_mot, MC.read_trc, MC.DATA
S = MC.TEST_S; KPC = 3; LAM = 0.01; STEP = 5; OUTD = MC.OUT / "MP-pers"


def frames(job):
    """per-frame body-frame offsets (F, M, 3) of the paired markers + raw video angles (F, 18) for one trial."""
    s, tr = job; m, st, co = MC.model(s)
    f = DATA / s / "MarkerData/Mocap" / f"{tr}.trc"; mot = MC.V / s / tr / "V03OFF.mot"
    if not (f.exists() and mot.exists()):
        return job, None
    tv, VM = read_trc(MC.V / s / tr / "V03OFF.trc"); tm, TM = read_trc(f); q = read_mot(mot)
    names = sorted(n for n in VM if MC.mocap_name(n) in TM and m.getMarkerSet().contains(n)); G = m.getGround(); Dl, X = [], []
    for i in range(0, len(tv), STEP):
        if not (max(tm[0], q["time"][0]) <= tv[i] <= min(tm[-1], q["time"][-1])):
            continue
        row = {c: np.interp(tv[i], q["time"], q[c]) for c in q if c != "time"}; MC.pose(m, st, co, row); fr = []
        for n in names:
            y = np.array([np.interp(tv[i], tm, TM[MC.mocap_name(n)][:, k]) for k in range(3)]); d = VM[n][i] - y
            fr.append(G.expressVectorInAnotherFrame(st, osim.Vec3(*d), MC.body_of(m, n)).to_numpy() if np.isfinite(d).all() else np.full(3, np.nan))
        Dl.append(fr); X.append([row[c] for c in H.ROT])
    return job, (names, np.array(Dl), np.array(X))


def pca(X):
    mu, sd = X.mean(0), X.std(0) + 1e-6; _, _, Vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
    return lambda A: ((A - mu) / sd) @ Vt[:KPC].T


def fit(F, train):
    """per activity: PCA of training video angles; per marker: ridge of within-trial-centred offsets on within-trial-centred z."""
    model = {}
    for a in sorted({MC.ACT(tr) for (_, tr) in F}):
        rows = [(k, v) for k, v in F.items() if k[0] in train and MC.ACT(k[1]) == a]
        P = pca(np.concatenate([v[2] for _, v in rows])); names = rows[0][1][0]; G = {}
        for j, n in enumerate(names):
            Z, Y = [], []
            for _, (nm, D, X) in rows:
                d = D[:, nm.index(n)]; ok = np.isfinite(d).all(1)
                if ok.sum() < 5:
                    continue
                z = P(X[ok]); Z.append(z - z.mean(0)); Y.append(d[ok] - d[ok].mean(0))
            Z, Y = np.concatenate(Z), np.concatenate(Y)
            G[n] = np.linalg.solve(Z.T @ Z + LAM * len(Z) * np.eye(KPC), Z.T @ Y)
        model[a] = (P, G)
    return model


def correct_trial(tr, model, pers):
    """M-pers offsets + pose term at every frame of the test trial; writes OUTD/<tr>.trc."""
    m, st, co = MC.model(S); t, MK = read_trc(MC.V / S / tr / "V03OFF.trc"); MK = {n: v.copy() for n, v in MK.items()}
    q = read_mot(MC.V / S / tr / "V03OFF.mot"); P, G = model[MC.ACT(tr)]
    X = np.stack([np.interp(t, q["time"], q[c]) for c in H.ROT], 1); z = P(X); z -= z.mean(0)
    for i in range(len(t)):
        MC.pose(m, st, co, {c: np.interp(t[i], q["time"], q[c]) for c in q if c != "time"})
        for n, off in pers.items():
            loc = off + (z[i] @ G[n] if n in G else 0)
            MK[n][i] = MK[n][i] - MC.body_of(m, n).expressVectorInGround(st, osim.Vec3(*loc)).to_numpy()
    MC.write_trc(OUTD / f"{tr}.trc", t, MK, 100)


if __name__ == "__main__":
    jobs = [(sd.name, td.name) for sd in sorted(MC.V.glob("subject*")) for td in sorted(p for p in sd.iterdir() if p.is_dir()) if (td / "V03OFF.trc").exists()]
    with ProcessPoolExecutor(6) as ex:
        F = {k: v for k, v in ex.map(frames, jobs) if v is not None}
    train = sorted({s for s, _ in F if s != S}); model = fit(F, train)
    # marker-level check on all of subject3's trials: within-trial (frame-varying) marker error, before / after the population pose term
    before, after = [], []
    for (s, tr), (nm, D, X) in F.items():
        if s != S:
            continue
        P, G = model[MC.ACT(tr)]; z = P(X); z -= z.mean(0)
        for j, n in enumerate(nm):
            d = D[:, j]; ok = np.isfinite(d).all(1); r = d[ok] - d[ok].mean(0)
            before.append(np.linalg.norm(r, axis=1)); after.append(np.linalg.norm(r - z[ok] @ G[n], axis=1))
    print(f"subject3, {sum(1 for k in F if k[0] == S)} trials: frame-varying marker error {np.sqrt(np.mean(np.concatenate(before) ** 2)) * 1000:.1f} mm "
          f"-> {np.sqrt(np.mean(np.concatenate(after) ** 2)) * 1000:.1f} mm with the population pose term", flush=True)
    _, _, _, pers, _ = MC.build_offsets()
    OUTD.mkdir(exist_ok=True); (OUTD / "model.osim").write_bytes((MC.OUT / "M-pers" / "model.osim").read_bytes())
    for tr in MC.TESTS:
        correct_trial(tr, model, pers)
    with ProcessPoolExecutor(4) as ex:
        ev = list(ex.map(CB.solve, [("MP-pers", tr, 0.03) for tr in MC.TESTS]))
    for tr in MC.TESTS:
        tt = read_mot(K_.ANIM / f"{tr}_mocap.mot")["time"]
        tool = osim.InverseKinematicsTool(str(K_.SETUP / f"{tr}_setup_ik.xml")); mm = osim.Model(str(OUTD / "model.osim")); tool.setModel(mm)
        tool.setMarkerDataFileName(str(OUTD / f"{tr}.trc")); tool.setStartTime(float(tt[0])); tool.setEndTime(float(tt[-1]))
        tool.setOutputMotionFileName(str(OUTD / f"{tr}.mot")); tool.set_report_errors(False); tool.setResultsDir(str(OUTD)); tool.run()
        ev.append((tr, "MP-pers", OUTD / f"{tr}.mot", OUTD / "model.osim"))
    with ProcessPoolExecutor(4) as ex:
        df = pd.DataFrame(list(ex.map(MC.evaluate, ev)))
    old = pd.read_csv(MC.OUT / "mocap_model.csv"); keep = old.variant.isin(["raw", "hical+IK W0.03", "M-pers", "M-pers + HiCal W0.03"])
    df = pd.concat([old[keep], df], ignore_index=True); df.to_csv(MC.OUT / "marker_pose.csv", index=False)
    print(df[["trial", "variant", "angle_rmse", "joint_true_mm", "femur_r_true_mm", "tibia_r_true_mm", "talus_r_true_mm", "marker_true_mm"]].round(2)
          .sort_values(["trial", "variant"]).to_string(index=False))
