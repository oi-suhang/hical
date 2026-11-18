# Part of the HiCal code release. Research-stage name: f3_run_20261017.py (see docs/MODULE_MAP.md).
"""LOSO humerus long-axis scale correction of the released
video-scaled model; IK on the frozen F1 REAL.trc.   python f3_run.py check | run"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, f"{_hp.REPO}")
sys.path.insert(0, f"{_hp.REPO}")
SRC = Path(f"{_hp.OUT}/pose2sim/opencap_ik_bias_correction_20261010")
OUT = Path(f"{_hp.OUT}/f3"); MOUT = OUT / "models"
SUBS = sorted(p.name for p in SRC.iterdir() if p.is_dir())
HUM = ("humerus_r", "humerus_l")


def ratios():
    from hical.preprocessing.opencap_scaled_models import read_scales
    R = {}
    for s in SUBS:
        v = read_scales(f"{_hp.OUT}/f2/models/{s}_VS_scales.xml")
        m = read_scales(f"{_hp.OUT}/f2/models/{s}_MS_scales.xml")
        R[s] = {b: v[b][1] / m[b][1] for b in HUM}
    return R


def k_loso(j, R):
    return {b: 1.0 / np.exp(np.mean([np.log(R[i][b]) for i in SUBS if i != j])) for b in HUM}


def scaled_model(subject, k, tag):
    from hical.preprocessing.opencap_ideal_keypoints import DATA, osim
    MOUT.mkdir(parents=True, exist_ok=True)
    out = MOUT / f"{subject}_{tag}.osim"
    src = glob.glob(str(DATA / subject / "OpenSimData/Video/HRNet/2-cameras/Model/*_scaled.osim"))[0]
    m = osim.Model(src); st = m.initSystem()
    ss = osim.ScaleSet(); bs = m.getBodySet()
    for i in range(bs.getSize()):
        b = bs.get(i).getName(); sc = osim.Scale()
        sc.setSegmentName(b); sc.setScaleFactors(osim.Vec3(1.0, k.get(b, 1.0), 1.0) if b in k else osim.Vec3(1.0, 1.0, 1.0)); sc.setApply(True)
        ss.cloneAndAppend(sc)
    m.scale(st, ss, True)
    m.printToXML(str(out))
    return src, out


def geometry(path):
    from hical.preprocessing.opencap_ideal_keypoints import osim
    m = osim.Model(str(path)); m.initSystem(); g = {}
    js = m.getJointSet()
    for i in range(js.getSize()):
        j = js.get(i)
        for f in range(2):
            fr = j.get_frames(f); p = fr.get_translation()
            g[f"joint:{j.getName()}:{fr.findBaseFrame().getName()}"] = np.array([p.get(0), p.get(1), p.get(2)])
    ms = m.getMarkerSet()
    for i in range(ms.getSize()):
        k = ms.get(i); p = k.get_location(); g[f"marker:{k.getName()}:{k.getParentFrameName()}"] = np.array([p.get(0), p.get(1), p.get(2)])
    bs = m.getBodySet()
    for i in range(bs.getSize()):
        b = bs.get(i); g[f"mass:{b.getName()}"] = np.array([b.getMass()]); I = b.get_inertia(); g[f"inertia:{b.getName()}"] = np.array([I.get(k) for k in range(6)])
    return g


def check():
    R = ratios()
    print("ratios r_i (video/mocap, Y):", {s: tuple(round(v, 3) for v in R[s].values()) for s in SUBS})
    ks = {s: k_loso(s, R) for s in SUBS}; print("k_j:", {s: tuple(round(v, 4) for v in ks[s].values()) for s in SUBS})
    s = SUBS[0]; src, out = scaled_model(s, ks[s], "F3")
    a, b = geometry(src), geometry(out)
    bad = []
    for key in a:
        on_hum = any(h in key for h in HUM)
        exp = a[key].copy()
        if key.startswith("inertia"):
            continue
        parent = key.split(":")[-1].split("/")[-1]
        if key.split(":")[0] in ("joint", "marker") and parent in HUM:
            exp = exp * np.array([1, ks[s][parent], 1])
        if not np.allclose(b[key], exp, atol=1e-9):
                bad.append((key, a[key].round(5), b[key].round(5), exp.round(5)))
    print("geometry check (joint frames / markers / masses) mismatches:", len(bad)); [print("  ", x) for x in bad[:12]]
    print("inertia changes:", {k: (a[k].round(5), b[k].round(5)) for k in a if k.startswith("inertia") and not np.allclose(a[k], b[k])})
    print("humerus-attached items:", [(k, a[k].round(4), b[k].round(4)) for k in a if k.split(":")[-1].split("/")[-1] in HUM and k.split(":")[0] in ("joint", "marker")])


def ik(args):
    subject, tag = args
    from hical.preprocessing.opencap_ideal_keypoints import DATA, osim
    R = ratios(); k = {b: 1.0 for b in HUM} if tag == "K1" else k_loso(subject, R)
    _, mpath = scaled_model(subject, k, tag)
    for tdir in sorted((SRC / subject).iterdir()):
        t = tdir.name; od = OUT / subject / t; od.mkdir(parents=True, exist_ok=True); mot = od / f"{tag}.mot"
        if mot.exists() or not (tdir / "REAL.trc").exists():
            continue
        tool = osim.InverseKinematicsTool(str(DATA / subject / "OpenSimData/Video/HRNet/2-cameras/IK" / f"{t}_setup_ik.xml"))
        model = osim.Model(str(mpath)); tool.setModel(model)
        tool.setMarkerDataFileName(str(tdir / "REAL.trc")); tool.setOutputMotionFileName(str(mot))
        tool.set_report_errors(False); tool.setResultsDir(str(od)); tool.run()
        print(subject, t, tag, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        tags = sys.argv[2:] or ["F3"]
        with ProcessPoolExecutor(4) as ex:
            list(ex.map(ik, [(s, tg) for tg in tags for s in SUBS]))
        print("ALL DONE")
