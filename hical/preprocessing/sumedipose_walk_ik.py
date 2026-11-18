# Part of the HiCal code release. Research-stage name: s4_ik_restart_20261020.py (see docs/MODULE_MAP.md).
"""Strengthening 4 (video-only): IK restart without mocap, on SUMediPose walk (A1) 2cam.
Diagnosis so far: (1) whole-trial IK gets stuck in a ~180 deg basin after back-facing segments; restarting IK per mocap-defined
front window fixed it (cx6b: 8.55 -> 5.04 deg). (2) Video-only facing detection is not reliable with 2 front cameras: back-facing
frames are often mirrored by the 2D detector and look frontal (frame agreement with mocap mask 0.67, s4_facing_rule).
Here: video-only restart = independent IK on fixed windows of W seconds (W = 1, 2), each starting from the default pose; marker
errors are reported so that the per-frame IK marker RMSE can be tested as a video-only reliability flag.
Evaluation only (not method): 18-DOF RMSE vs mocap IK on mocap-front frames; AUC of marker RMSE for 'bad frame' (error > 10 deg)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.core.offsets as C5  # noqa: E402
from hical.preprocessing.opencap_io import read_mot  # noqa: E402

OUT = Path(f"{_hp.OUT}/" + ("s4_synth" if __import__("os").environ.get("HICAL_SRC") == "synth" else "s4")); IK = C5.IK; WINS = [1.0, 2.0]


def ik_err(setup_xml, model, trc, t0, t1, mot):
    import hical.preprocessing.sumedipose_ik as P  # noqa: F401
    from hical.preprocessing.opencap_ideal_keypoints import osim
    tool = osim.InverseKinematicsTool(str(setup_xml)); tool.setName(mot.stem); m = osim.Model(str(model)); tool.setModel(m)   # keep m alive
    tool.setMarkerDataFileName(str(trc)); tool.setStartTime(t0); tool.setEndTime(t1); tool.setOutputMotionFileName(str(mot))
    tool.set_report_errors(True); tool.setResultsDir(str(mot.parent)); tool.run()


def read_sto(p):
    lines = Path(p).read_text().splitlines(); i = next(k for k, l in enumerate(lines) if l.strip() == "endheader")
    df = pd.read_csv(p, sep="\t", skiprows=i + 1); return df


def job(args):
    s, tr, W = args
    import hical.preprocessing.sumedipose_ik as P
    b = IK / f"S{s}" / tr; trc = Path(f"{b}_video_2cam.trc"); od = OUT / f"S{s}"; od.mkdir(parents=True, exist_ok=True)
    v = read_mot(Path(f"{b}_video_2cam.mot")); t = v["time"]; t0, t1 = t[0], t[-1]; edges = np.arange(t0, t1, W)
    for i, a in enumerate(edges):
        mot = od / f"{tr}_W{W:g}_{i:03d}.mot"
        if not mot.exists():
            ik_err(P.VID / "IK/DJ1_setup_ik.xml", IK / f"S{s}" / "model_video_2cam.osim", trc, a, min(a + W - 1 / 60, t1), mot)
    return s, tr, W


def collect():
    rows, frames = [], []
    for s in C5.SUBS:
        for tr in ("A1D1", "A1D2"):
            b = IK / f"S{s}" / tr
            if not Path(f"{b}_mocap.mot").exists():
                continue
            m = read_mot(Path(f"{b}_mocap.mot")); full = read_mot(Path(f"{b}_video_2cam.mot")); t = m["time"]
            keep = C5.front_mask(m["pelvis_rotation"]); Y = np.stack([m[c] for c in C5.ROT], 1)
            ests = {"full": (full["time"], np.stack([full[c] for c in C5.ROT], 1), None)}
            mw = sorted(IK.glob(f"S{s}/{tr}_video_2cam_win*.mot"))
            if mw:
                tt = np.concatenate([read_mot(p)["time"] for p in mw]); XX = np.concatenate([np.stack([read_mot(p)[c] for c in C5.ROT], 1) for p in mw])
                ests["mocap-window"] = (tt, XX, None)
            for W in WINS:
                ps = sorted((OUT / f"S{s}").glob(f"{tr}_W{W:g}_*.mot")); ps = [p for p in ps if "marker_errors" not in p.name]
                if not ps:
                    continue
                tt = np.concatenate([read_mot(p)["time"] for p in ps]); XX = np.concatenate([np.stack([read_mot(p)[c] for c in C5.ROT], 1) for p in ps])
                er = []
                for p in ps:
                    f = p.parent / f"{p.stem}_ik_marker_errors.sto"
                    er.append(read_sto(f)["marker_error_RMS"].values if f.exists() else np.full(len(read_mot(p)["time"]), np.nan))
                ests[f"restart-{W:g}s"] = (tt, XX, np.concatenate(er))
            for name, (tt, XX, er) in ests.items():
                o = np.argsort(tt); tt, XX = tt[o], XX[o]
                X = np.stack([np.interp(t, tt, XX[:, j]) for j in range(C5.ND)], 1); e = C5.wrap(X - Y)
                frmse = np.sqrt((e ** 2).mean(1))
                rows.append(dict(sub=s, trial=tr, est=name, n_front=int(keep.sum()), rmse_front=np.sqrt((e[keep] ** 2).mean(0)).mean() if keep.sum() else np.nan,
                                 rmse_all=np.sqrt((e ** 2).mean(0)).mean(), pelvrot_front=np.sqrt((e[keep, C5.ROT.index("pelvis_rotation")] ** 2).mean()) if keep.sum() else np.nan))
                if er is not None:
                    ee = np.interp(t, tt, er[o])
                    frames.append(pd.DataFrame(dict(sub=s, trial=tr, est=name, front=keep, frame_rmse=frmse, marker_rms=ee)))
    return pd.DataFrame(rows), pd.concat(frames) if frames else pd.DataFrame()


def auc(score, label):
    from scipy.stats import rankdata
    ok = np.isfinite(score); score, label = score[ok], label[ok]; r = rankdata(score); n1 = label.sum(); n0 = len(label) - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--collect" not in sys.argv:
        jobs = [(s, tr, W) for W in WINS for s in C5.SUBS for tr in ("A1D1", "A1D2") if Path(f"{IK}/S{s}/{tr}_video_2cam.trc").exists()]
        with ProcessPoolExecutor(4) as ex:
            for r in ex.map(job, jobs):
                print("done", *r, flush=True)
    R, Fm = collect(); R.to_csv(OUT / "s4_trials.csv", index=False); Fm.to_csv(OUT / "s4_frames.csv.gz", index=False)
    pd.set_option("display.width", 220)
    P = R.pivot_table(index=["sub", "trial"], columns="est", values="rmse_front")
    print("18-DOF RMSE on mocap-front frames (deg):\n", P.round(2).to_string())
    w = R.groupby(["sub", "trial"]).n_front.first().reindex(P.index)
    print("\nframe-weighted:", {c: round(float((P[c] * w)[P[c].notna()].sum() / w[P[c].notna()].sum()), 2) for c in P.columns})
    print("subject mean:", P.groupby("sub").mean().mean().round(2).to_dict())
    print("pelvis_rotation RMSE front:", R.groupby("est").pelvrot_front.mean().round(1).to_dict())
    print("RMSE over ALL frames (incl. back-facing):", R.groupby("est").rmse_all.mean().round(2).to_dict())
    if len(Fm):
        for est, g in Fm.groupby("est"):
            bad = g.frame_rmse.values > 10
            print(f"{est}: bad-frame (>10 deg) rate all {bad.mean():.2f}, front {bad[g.front.values].mean():.2f};"
                  f" AUC marker RMS -> bad frame {auc(g.marker_rms.values, bad):.2f}; AUC marker RMS -> back-facing {auc(g.marker_rms.values, ~g.front.values):.2f}")


if __name__ == "__main__":
    main()
