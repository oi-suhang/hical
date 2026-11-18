# Part of the HiCal code release. Research-stage name: arm_det_20261103.py (see docs/MODULE_MAP.md).
"""Stronger arm keypoint detectors on SUMediPose, pilot on the 27 LOSO test trials (C2 + C3, every STEP-th common WCS frame).
Question: are the arm points (shoulder / elbow / wrist) of a stronger 2-D detector closer to the mocap markers than the current ones
(rtmlib RTMPose-m Halpe26 -> triangulation -> v0.3 enhancer markers)?
  rtmx  : RTMPose-x body7 (COCO-17, 384x288; locally cached ONNX), top-down on the dataset person boxes   [pytorch env]
  synth : SynthPose-huge (ViTPose-huge fine-tuned on OpenCap-style anatomical markers: rshoulder, r_lelbow, r_melbow, r_lwrist,
          r_mwrist, ...; Pose2Sim/models/synthpose-vitpose-huge-hf), top-down on the same boxes            [synthpose_mmpose env]
Both triangulated exactly like hical.preprocessing.sumedipose_triangulate (mirrored normalized coordinates, score-weighted DLT, cams.json).
Compared at the same frames with the current stages (keypoints, enhancer markers, A+G corrected markers), all uncalibrated except A+G.
Points: shoulder = acromion marker; elbow / wrist = mean of the lateral and medial markers (keypoint models: the joint keypoint).
Usage: python -m hical.positions.arm_detectors frames|rtmx|synth|eval  (rtmx / eval / frames in the pytorch env, synth in synthpose_mmpose)
Output: outputs/hical.positions.arm_detectors/{jobs.json, rtmx.npz, synth.npz, eval.csv, summary.md}"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(f"{_hp.OUT}/arm_det_20261103"); OUT.mkdir(parents=True, exist_ok=True)
STEP = 3; CAMS = ("C2", "C3")
SUBS = [1, 3, 6, 7, 11, 13, 17, 19, 24, 25]


def read_img(zf, name):
    import cv2
    return cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)


# ---------------- frames: which images, which boxes ----------------
def frames():
    import pandas as pd
    tests = {f"S{s}": json.load(open(f"{_hp.OUT}/sumedi_ms_20261103/hical/S{s}.json"))["tests"] for s in SUBS}
    csv = pd.read_csv(f"{_hp.SUMEDI}/SUMediPose.csv", usecols=["cam", "subject", "action", "speed", "index", "path", "bbx"])
    csv = csv[csv.cam.isin(CAMS) & csv.subject.isin(list(tests))]
    jobs = []
    for s, trs in tests.items():
        for tr in trs:
            q = csv[(csv.subject == s) & (csv.action == tr[:2]) & (csv.speed == tr[2:])]; per = {}
            for c in CAMS:
                z = np.load(f"{_hp.OUT}/sumedi/kp/{c}{s}{tr}.npz"); kb = dict(zip(z["frame"].tolist(), z["box"]))
                per[c] = {}
                for _, r in q[q.cam == c].iterrows():
                    if isinstance(r.bbx, str):                  # dataset box is [x, y, w, h] (checked against keypoint extents) -> xyxy
                        x, y, w, h = json.loads(r.bbx); box = [x, y, x + w, y + h]
                    else:                                   # no dataset box: our keypoint extent, padded 15%
                        b = kb.get(int(re.search(r"_(\d+)\.jpg", r.path).group(1)))
                        if b is None or not np.isfinite(b).all():
                            continue
                        w, h = b[2] - b[0], b[3] - b[1]; box = [float(b[0] - .15 * w), float(b[1] - .15 * h), float(b[2] + .15 * w), float(b[3] + .15 * h)]
                    per[c][int(r["index"])] = (r.path, box)
            common = sorted(set(per["C2"]) & set(per["C3"]))[::STEP]
            for c in CAMS:
                jobs += [dict(s=s, tr=tr, cam=c, index=i, path=per[c][i][0], box=per[c][i][1]) for i in common]
    json.dump(jobs, open(OUT / "jobs.json", "w")); print(len(jobs), "images")


def iter_images():
    jobs = json.load(open(OUT / "jobs.json")); zf = {}
    for j in jobs:
        zp = Path(f"{_hp.SUMEDI}") / Path(j["path"]).parent.with_suffix(".zip")
        if zp not in zf:
            zf.clear(); zf[zp] = zipfile.ZipFile(zp); names = {Path(n).name: n for n in zf[zp].namelist()}
        yield j, read_img(zf[zp], names[Path(j["path"]).name])


# ---------------- detectors ----------------
def rtmx():
    import os
    _DLL = rf"{_hp.CUDA_DLL_DIR}"
    if _DLL:
        os.add_dll_directory(_DLL); os.environ["PATH"] = _DLL + ";" + os.environ["PATH"]
    from rtmlib import RTMPose
    m = RTMPose(str(Path.home() / ".cache/rtmlib/hub/checkpoints/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx"),
                model_input_size=(288, 384), backend="onnxruntime", device="cuda")
    K, S = [], []
    for n, (j, img) in enumerate(iter_images()):
        k, sc = m(img, bboxes=[j["box"]]); K.append(k[0]); S.append(sc[0])
        if n % 2000 == 0:
            print("rtmx", n, flush=True)
    np.savez_compressed(OUT / "rtmx.npz", kp=np.array(K, np.float32), score=np.array(S, np.float32),
                        names=np.array(["Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
                                        "L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"]))


def synth():
    import torch
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    mp = f"{_hp.SYNTHPOSE_MODEL}"
    proc = AutoProcessor.from_pretrained(mp); model = VitPoseForPoseEstimation.from_pretrained(mp, torch_dtype=torch.float16).to("cuda").eval()
    names = [model.config.id2label[i] for i in range(len(model.config.id2label))]; K, S = [], []
    for n, (j, img) in enumerate(iter_images()):
        b = j["box"]; box = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]])
        inp = proc(img[..., ::-1], boxes=[box], return_tensors="pt").to("cuda"); inp["pixel_values"] = inp["pixel_values"].half()
        with torch.no_grad():
            out = model(**inp)
        out.heatmaps = out.heatmaps.float(); r = proc.post_process_pose_estimation(out, boxes=[box])[0][0]
        K.append(r["keypoints"].float().cpu().numpy()); S.append(r["scores"].float().cpu().numpy())
        if n % 2000 == 0:
            print("synth", n, flush=True)
    np.savez_compressed(OUT / "synth.npz", kp=np.array(K, np.float32), score=np.array(S, np.float32), names=np.array(names))


# ---------------- evaluation ----------------
def triangulate(jobs, kp, score, smap, cams):
    """{(s, tr): (indices, X (N, J, 3) WCS mm)} by score-weighted DLT over C2 + C3 (as hical.preprocessing.sumedipose_triangulate)."""
    sys.path.insert(0, f"{_hp.REPO}")
    from hical.preprocessing.sumedipose_triangulate import norm_mirror
    by = {}
    for n, j in enumerate(jobs):
        by.setdefault((j["s"], j["tr"]), {}).setdefault(j["index"], {})[j["cam"]] = n
    out = {}
    for (s, tr), D in by.items():
        g = smap[s]; prm = {c: cams[f"{g}|{c}"] for c in CAMS}; P = {c: np.c_[np.array(p["R"]), np.array(p["t"]).reshape(3, 1)] for c, p in prm.items()}
        idx = sorted(i for i, d in D.items() if all(c in d for c in CAMS)); X = np.full((len(idx), kp.shape[1], 3), np.nan)
        for a, i in enumerate(idx):
            U = {c: norm_mirror(kp[D[i][c]], prm[c]["K"], prm[c]["dist"]) for c in CAMS}
            for k in range(kp.shape[1]):
                A = []
                for c in CAMS:
                    w = score[D[i][c], k]
                    if w > 0.3 and np.isfinite(U[c][k]).all():
                        A.append(w * (U[c][k, 0] * P[c][2] - P[c][0])); A.append(w * (U[c][k, 1] * P[c][2] - P[c][1]))
                if len(A) >= 4:
                    _, _, vt = np.linalg.svd(np.array(A)); X[a, k] = vt[-1, :3] / vt[-1, 3]
        out[(s, tr)] = (np.array(idx), X)
    return out


def evaluate():
    import os
    os.environ["HICAL_M_ARM"] = "1"
    import pandas as pd
    sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
    import hical.preprocessing.sumedipose_ik as P
    import hical.positions.sumedipose_positions as SM
    from hical.preprocessing.opencap_keypoint_errors import read_trc
    jobs = json.load(open(OUT / "jobs.json")); smap = json.load(open(f"{_hp.SUMEDI_META}/subject_map.json"))
    cams = json.load(open(f"{_hp.OUT}/sumedi/cams.json"))
    det = {}
    for nm in ("rtmx", "synth"):
        if (OUT / f"{nm}.npz").exists():
            z = np.load(OUT / f"{nm}.npz"); det[nm] = (list(z["names"]), triangulate(jobs, z["kp"], z["score"], smap, cams))
    PT = {"shoulder": {"rtmx": ["{C}_Shoulder"], "synth": ["{c}shoulder"], "kp": ["{C}Shoulder"], "mk": ["{v}_shoulder_study"], "moc": ["{M}_Shoulder"]},
          "elbow": {"rtmx": ["{C}_Elbow"], "synth": ["{c}_lelbow", "{c}_melbow"], "kp": ["{C}Elbow"], "mk": ["{v}_lelbow_study", "{v}_melbow_study"], "moc": ["{M}_elbow_lat", "{M}_elbow_med"]},
          "wrist": {"rtmx": ["{C}_Wrist"], "synth": ["{c}_lwrist", "{c}_mwrist"], "kp": ["{C}Wrist"], "mk": ["{v}_lwrist_study", "{v}_mwrist_study"], "moc": ["{M}_wrist_radius", "{M}_wrist_ulna"]}}
    rows = []
    for (s, tr) in sorted({(j["s"], j["tr"]) for j in jobs}):
        grid = SM.grid(s, tr); tm, TM = read_trc(SM.SU / s / f"{tr}_mocap.trc"); tr_raw, RAW = read_trc(SM.SU / s / f"{tr}_video_2cam.trc")
        tc, COR = read_trc(Path(f"{_hp.OUT}/arm_20261103/SUMediPose/gateA") / s / f"{tr}.trc")
        z = np.load(P.TRI / f"{s}{tr}_2cam.npz"); kpi = {int(i): k for k, i in enumerate(z["idx"])}
        for side, (C, c, v, M) in {"r": ("R", "r", "r", "R"), "l": ("L", "l", "L", "L")}.items():
            for p, d in PT.items():
                f = lambda lst: [x.format(C=C, c=c, v=v, M=M) for x in lst]
                for src in ["kp", "enhancer", "A+G corrected"] + list(det):
                    if src in det:
                        names, tri = det[src]; idx, X = tri[(s, tr)]; t = idx / P.FS
                        pts = P.to_os(np.mean([X[:, names.index(n)] for n in f(d[src])], 0))
                    elif src == "kp":
                        idx = np.array(sorted(set(kpi) & {j["index"] for j in jobs if j["s"] == s and j["tr"] == tr})); t = idx / P.FS
                        pts = P.to_os(np.mean([z["X"][[kpi[i] for i in idx], P.H26[n]] for n in f(d["kp"])], 0))
                    else:
                        idx = np.array(sorted({j["index"] for j in jobs if j["s"] == s and j["tr"] == tr})); t = idx / P.FS
                        tt_, Q = (tr_raw, RAW) if src == "enhancer" else (tc, COR)
                        pts = np.mean([np.stack([np.interp(t, tt_, Q[n][:, k]) for k in range(3)], 1) for n in f(d["mk"])], 0)
                    keep = np.isin(np.round(t * P.FS).astype(int), np.round(grid * P.FS).astype(int)) & np.isfinite(pts).all(1)
                    moc = np.mean([np.stack([np.interp(t, tm, TM[n][:, k]) for k in range(3)], 1) for n in f(d["moc"])], 0)
                    D = (pts - moc)[keep] * 1000
                    if len(D) < 10:
                        continue
                    dist = np.linalg.norm(D, axis=1); mu = D.mean(0)
                    rows.append(dict(s=s, trial=tr, act=SM.act(tr), side=side, point=p, source=src, dist=dist.mean(), const=np.linalg.norm(mu),
                                     varying=np.linalg.norm(D - mu, axis=1).mean(), fail=(dist > 100).mean(), n=len(D)))
    df = pd.DataFrame(rows); df.to_csv(OUT / "eval.csv", index=False)
    order = ["kp", "enhancer", "A+G corrected"] + list(det)
    g = df.groupby(["point", "source", "s", "act"])[["dist", "const", "varying", "fail"]].mean().groupby(["point", "source", "s"]).mean().groupby(["point", "source"]).mean()
    L = ["# SUMediPose arm points vs mocap markers by detector (27 test trials, C2+C3, every 3rd frame; participant-level means)\n",
         "| point | source | mean distance (mm) | constant offset (mm) | time-varying (mm) | frames > 100 mm |", "|---|---|---|---|---|---|"]
    for p in PT:
        for src in order:
            if (p, src) in g.index:
                r = g.loc[(p, src)]; L.append(f"| {p} | {src} | {r.dist:.1f} | {r.const:.1f} | {r.varying:.1f} | {r.fail:.1%} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    {"frames": frames, "rtmx": rtmx, "synth": synth, "eval": evaluate}[sys.argv[1]]()
