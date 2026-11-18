# Part of the HiCal code release. Research-stage name: synth_e2e_20261104.py (see docs/MODULE_MAP.md).
"""End-to-end SynthPose pilot on the frozen 10-subject SUMediPose set.
Replaces the video marker source (RTMPose Halpe26 -> v0.3 enhancer) by SynthPose-huge anatomical markers detected directly in every
image, keeps everything else of the fixed-geometry pipeline (hical.positions.sumedipose_positions: mocap-scaled body model, person marker calibration,
HiCal LOSO with IK coordinate tasks W 0.03) so the comparison with outputs/hical.positions.sumedipose_positions isolates the marker source.
  frames : every common C2+C3 image of the 10 subjects x A1/A3/A8 x D1-D2 (dataset boxes, xywh -> xyxy)         [pytorch env]
  synth  : SynthPose-huge per (camera, subject, trial) -> outputs/hical.positions.synthpose/kp/<cam><S><trial>.npz        [synthpose_mmpose env]
  write  : triangulation (as hical.preprocessing.sumedipose_triangulate) -> 60 Hz gap fill -> 12 Hz low-pass (as hical.preprocessing.sumedipose_ik) -> OpenCap study marker
           names; HJC (not detected by SynthPose; used by scaling and IK) = Harrington 2007 regression from SynthPose ASIS / PSIS;
           thigh / shank cluster markers absent (IK weight 4 each).  Mocap files are copied unchanged from outputs/sumedi/ik.
           Then video scaling (OpenCap video setup, first 1 s of A3D1) + IK, into outputs/sumedi_synth/ik/S<s>/ (same layout).
Downstream with env HICAL_SRC=synth (paths switch in cx5 / sumedi_ik / s4 / hical.core.model / sumedi_ms): s4 walk restarts, sumedi_ms all.
Usage: python -m hical.positions.synthpose frames|synth|write"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(f"{_hp.OUT}/synth_e2e_20261104"); KPD = OUT / "kp"; KPD.mkdir(parents=True, exist_ok=True)
IKD = Path(f"{_hp.OUT}/sumedi_synth/ik"); SRC = Path(f"{_hp.OUT}/sumedi/ik")
SUBS = [1, 3, 6, 7, 11, 13, 17, 19, 24, 25]; TRIALS = [f"A{a}D{d}" for a in (1, 3, 8) for d in (1, 2)]; CAMS = ("C2", "C3")
if __import__("os").environ.get("SUMEDI_SET") == "full":   # all 25 participants with C2+C3 video, repetitions D1-D3
    SUBS = [s for s in range(1, 29) if s not in (5, 10, 22)]; TRIALS = [f"A{a}D{d}" for a in (1, 3, 8) for d in (1, 2, 3)]
STUDY = {"C7": "C7_study", "rshoulder": "r_shoulder_study", "lshoulder": "L_shoulder_study",
         **{f"{c}_{m}": f"{v}_{m}_study" for c, v in (("r", "r"), ("l", "L")) for m in ("lelbow", "melbow", "lwrist", "mwrist", "knee", "mknee",
                                                                                    "ankle", "mankle", "toe", "5meta", "calc")},
         **{f"{c}_{m}": f"{v}.{m}_study" for c, v in (("r", "r"), ("l", "L")) for m in ("ASIS", "PSIS")}}


def frames():
    import pandas as pd
    csv = pd.read_csv(f"{_hp.SUMEDI}/SUMediPose.csv", usecols=["cam", "subject", "action", "speed", "index", "path", "bbx"])
    csv = csv[csv.cam.isin(CAMS) & csv.subject.isin([f"S{s}" for s in SUBS])]; jobs = []
    for s in SUBS:
        for tr in TRIALS:
            if not all(Path(f"{_hp.OUT}/sumedi/kp/{c}S{s}{tr}.npz").exists() for c in CAMS):
                continue
            q = csv[(csv.subject == f"S{s}") & (csv.action == tr[:2]) & (csv.speed == tr[2:])]; per = {}
            for c in CAMS:
                z = np.load(f"{_hp.OUT}/sumedi/kp/{c}S{s}{tr}.npz"); kb = dict(zip(z["frame"].tolist(), z["box"])); per[c] = {}
                for _, r in q[q.cam == c].iterrows():
                    if isinstance(r.bbx, str):
                        x, y, w, h = json.loads(r.bbx); box = [x, y, x + w, y + h]
                    else:
                        b = kb.get(int(re.search(r"_(\d+)\.jpg", r.path).group(1)))
                        if b is None or not np.isfinite(b).all():
                            continue
                        w, h = b[2] - b[0], b[3] - b[1]; box = [float(b[0] - .15 * w), float(b[1] - .15 * h), float(b[2] + .15 * w), float(b[3] + .15 * h)]
                    per[c][int(r["index"])] = (r.path, box)
            common = sorted(set(per["C2"]) & set(per["C3"]))
            for c in CAMS:
                jobs += [dict(s=f"S{s}", tr=tr, cam=c, index=i, path=per[c][i][0], box=per[c][i][1]) for i in common]
    json.dump(jobs, open(OUT / "jobs.json", "w")); print(len(jobs), "images")


def synth():
    import cv2
    import torch
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    mp = f"{_hp.SYNTHPOSE_MODEL}"
    proc = AutoProcessor.from_pretrained(mp); model = VitPoseForPoseEstimation.from_pretrained(mp, torch_dtype=torch.float16).to("cuda").eval()
    names = np.array([model.config.id2label[i] for i in range(len(model.config.id2label))])
    groups = {}
    for j in json.load(open(OUT / "jobs.json")):
        groups.setdefault((j["cam"], j["s"], j["tr"]), []).append(j)
    for g, (key, js) in enumerate(groups.items()):
        f = KPD / f"{''.join(key)}.npz"
        if f.exists():
            continue
        zf = zipfile.ZipFile(Path(f"{_hp.SUMEDI}") / Path(js[0]["path"]).parent.with_suffix(".zip")); nm = {Path(n).name: n for n in zf.namelist()}; K, S = [], []
        for j in js:
            img = cv2.imdecode(np.frombuffer(zf.read(nm[Path(j["path"]).name]), np.uint8), cv2.IMREAD_COLOR)
            b = j["box"]; box = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]])
            inp = proc(img[..., ::-1], boxes=[box], return_tensors="pt").to("cuda"); inp["pixel_values"] = inp["pixel_values"].half()
            with torch.no_grad():
                out = model(**inp)
            out.heatmaps = out.heatmaps.float(); r = proc.post_process_pose_estimation(out, boxes=[box])[0][0]
            K.append(r["keypoints"].float().cpu().numpy()); S.append(r["scores"].float().cpu().numpy())
        np.savez_compressed(f, index=np.array([j["index"] for j in js]), kp=np.array(K, np.float32), score=np.array(S, np.float32), names=names)
        print(f"{g + 1}/{len(groups)}", *key, len(js), flush=True)
    print("SYNTH DONE", flush=True)


def harrington(M):
    """HJC (m, OpenSim frame) from ASIS / PSIS, Harrington et al. 2007 (PW = inter-ASIS width, PD = mid-ASIS to mid-PSIS depth)."""
    ra, la, rp, lp = (M[k] for k in ("r.ASIS_study", "L.ASIS_study", "r.PSIS_study", "L.PSIS_study"))
    o = (ra + la) / 2; mp = (rp + lp) / 2; u = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    z = u(ra - la); x = u(o - mp); y = u(np.cross(z, x)); x = np.cross(y, z)
    PW = np.linalg.norm(ra - la, axis=1, keepdims=True); PD = np.linalg.norm(o - mp, axis=1, keepdims=True)
    cx, cy, cz = -0.24 * PD - 0.0099, -0.30 * PW - 0.0109, 0.33 * PW + 0.0073
    return {"RHJC_study": o + cx * x + cy * y + cz * z, "LHJC_study": o + cx * x + cy * y - cz * z}


def write_subject(s):
    sys.path.insert(0, f"{_hp.REPO}"); sys.path.insert(0, f"{_hp.REPO}")
    import pandas as pd
    import hical.preprocessing.sumedipose_ik as P
    from hical.positions.arm_detectors import triangulate
    from hical.preprocessing.opencap_v01_ik import write_trc
    smap = json.load(open(f"{_hp.SUMEDI_META}/subject_map.json")); cams = json.load(open(f"{_hp.OUT}/sumedi/cams.json"))
    info = pd.read_csv(f"{_hp.SUMEDI_META}/subject_info.tab", sep=None, engine="python").set_index("subject").loc[f"S{s}"]
    mass = float(info.weight); od = IKD / f"S{s}"; od.mkdir(parents=True, exist_ok=True)
    for f in (SRC / f"S{s}").iterdir():                                   # mocap side unchanged
        if "mocap" in f.name and not (od / f.name).exists():
            shutil.copy2(f, od / f.name)
    vtrc = {}
    for tr in TRIALS:
        fs = [KPD / f"{c}S{s}{tr}.npz" for c in CAMS]
        if not all(f.exists() for f in fs) or not (od / f"{tr}_mocap.mot").exists():
            continue
        f = od / f"{tr}_video_2cam.trc"
        if not f.exists():
            Z = [np.load(x) for x in fs]; jobs, kp, sc = [], [], []
            for c, z in zip(CAMS, Z):
                jobs += [dict(s=f"S{s}", tr=tr, cam=c, index=int(i)) for i in z["index"]]; kp.append(z["kp"]); sc.append(z["score"])
            names = list(Z[0]["names"]); idx, X = triangulate(jobs, np.concatenate(kp), np.concatenate(sc), smap, cams)[(f"S{s}", tr)]
            grid = np.arange(idx.min(), idx.max() + 1).astype(float); Xg = P.lowpass(P.fill(idx.astype(float), X, grid))
            M = {st: P.to_os(Xg[:, names.index(sp)]) for sp, st in STUDY.items()}
            if any(not np.isfinite(v).all() for v in M.values()):
                print(f"S{s} {tr}: missing marker series, skipped", flush=True); continue
            M.update(harrington(M)); write_trc(f, grid / P.FS, M, 60)
        t0, t1 = _trc_span(f); vtrc[tr] = (f, np.arange(round(t0 * P.FS), round(t1 * P.FS) + 1))
    st = "A3D1" if "A3D1" in vtrc else "A8D1"; a = P.STATIC[1]; vm = od / "model_video_2cam.osim"
    if not vm.exists():
        g = vtrc[st][1]; a2 = max(a, g[0]); P.scale(P.VID, vtrc[st][0], a2 / P.FS, (a2 + 59) / P.FS, mass, vm)
    for tr, (f, g) in vtrc.items():
        mot = od / f"{tr}_video_2cam.mot"
        if not mot.exists():
            P.ik(P.VID / "IK/DJ1_setup_ik.xml", vm, f, g[0] / P.FS, g[-1] / P.FS, mot)
    print("S", s, "written", len(vtrc), flush=True)


def _trc_span(f):
    L = [l.split("\t") for l in f.read_text().splitlines()[6:] if l.strip()]
    return float(L[0][1]), float(L[-1][1])


def write():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(write_subject, SUBS))
    print("WRITE DONE", flush=True)


if __name__ == "__main__":
    {"frames": frames, "synth": synth, "write": write}[sys.argv[1]]()
