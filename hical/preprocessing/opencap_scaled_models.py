# Part of the HiCal code release. Research-stage name: f2_models_20261017.py (see docs/MODULE_MAP.md).
"""Scaling (video/mocap ModelScaler) x attachment
(video MarkerPlacer VA / generic template GA). VS-VA = released video-scaled model; MS-GA = F1 PVM model."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, f"{_hp.REPO}")
sys.path.insert(0, f"{_hp.REPO}")
from hical.preprocessing.opencap_ideal_keypoints import DATA, MODEL_STEM, osim  # noqa: E402

MOUT = Path(f"{_hp.OUT}/f2/models"); MOUT.mkdir(parents=True, exist_ok=True)


def scale(subject, side):
    """ModelScaler only (MarkerPlacer off) on the side's generic model (+ generic *_study markers); returns model and scale file."""
    out = MOUT / f"{subject}_{side}S_GA.osim"; sfile = MOUT / f"{subject}_{side}S_scales.xml"
    if out.exists() and sfile.exists():
        return out, sfile
    mdir = DATA / subject / "OpenSimData" / ("Mocap" if side == "M" else "Video/HRNet/2-cameras") / "Model"
    generic = osim.Model(str(mdir / f"{MODEL_STEM}_generic.osim"))
    if side == "M":
        vgm = osim.Model(str(DATA / subject / "OpenSimData/Video/HRNet/2-cameras/Model" / f"{MODEL_STEM}_generic.osim")); vg = vgm.getMarkerSet()
        for i in range(vg.getSize()):
            if vg.get(i).getName().endswith("_study"):
                generic.updMarkerSet().cloneAndAppend(vg.get(i))
        generic.finalizeConnections()
    gp = MOUT / f"{subject}_{side}_generic.osim"; generic.printToXML(str(gp))
    static = DATA / subject / "MarkerData" / ("Mocap/static1.trc" if side == "M" else "Video/HRNet/2-cameras/static1_videoAndMocap.trc")
    tool = osim.ScaleTool(str(mdir / f"{MODEL_STEM}_setup_scale.xml"))
    tool.getGenericModelMaker().setModelFileName(str(gp)); tool.getGenericModelMaker().setMarkerSetFileName("Unassigned")
    ms = tool.getModelScaler(); ms.setMarkerFileName(str(static)); ms.setOutputModelFileName(str(out)); ms.setPreserveMassDist(True)
    ms.setOutputScaleFileName(str(sfile))
    tool.getMarkerPlacer().setApply(False); tool.setPathToSubject("")
    tool.run()
    if not out.exists():
        raise RuntimeError(f"scale failed {subject} {side}")
    return out, sfile


def read_scales(sfile):
    ss = osim.ScaleSet(str(sfile)); return {ss.get(i).getSegmentName(): np.array([ss.get(i).getScaleFactors().get(k) for k in range(3)]) for i in range(ss.getSize())}


def study_markers(path):
    m = osim.Model(str(path)); ms = m.getMarkerSet(); out = {}
    for i in range(ms.getSize()):
        k = ms.get(i)
        if k.getName().endswith("_study"):
            v = k.get_location(); out[k.getName()] = (k.getParentFrameName().split("/")[-1], np.array([v.get(0), v.get(1), v.get(2)]))
    return out


def transplant(subject, src_model, s_from, s_to, out_path):
    """Move *_study attachments of src_model (body-local, scaled by s_from) into the target scaling: loc * s_to / s_from."""
    base_path = MOUT / f"{subject}_{'M' if out_path.name.startswith(subject + '_MS') else 'V'}S_GA.osim"
    m = osim.Model(str(base_path)); ms = m.updMarkerSet()
    for name, (body, loc) in study_markers(src_model).items():
        new = loc * s_to[body] / s_from[body]
        k = ms.get(name)
        assert k.getParentFrameName().split("/")[-1] == body, (name, body)
        k.set_location(osim.Vec3(*new))
    m.finalizeConnections(); m.printToXML(str(out_path)); return out_path


def build(subject):
    vs_va = next((DATA / subject / "OpenSimData/Video/HRNet/2-cameras/Model").glob("*_scaled.osim"))
    vs_ga, vsf = scale(subject, "V"); ms_ga, msf = scale(subject, "M")
    sv, sm = read_scales(vsf), read_scales(msf)
    ms_va = transplant(subject, vs_va, sv, sm, MOUT / f"{subject}_MS_VA.osim")
    # checks: round trip VS->MS->VS and same-scale identity; body geometry of VS-GA vs released video model
    rt = transplant(subject, ms_va, sm, sv, MOUT / f"{subject}_VS_rt.osim")
    a, b = study_markers(vs_va), study_markers(rt)
    rt_err = max(np.abs(a[n][1] - b[n][1]).max() for n in a) * 1000
    ident = transplant(subject, vs_va, sv, sv, MOUT / f"{subject}_VS_id.osim"); c = study_markers(ident)
    id_err = max(np.abs(a[n][1] - c[n][1]).max() for n in a) * 1000
    return dict(VS_VA=vs_va, VS_GA=vs_ga, MS_GA=ms_ga, MS_VA=ms_va, rt_mm=rt_err, id_mm=id_err)


def joint_geometry(path):
    m = osim.Model(str(path)); js = m.getJointSet(); out = {}
    for i in range(js.getSize()):
        j = js.get(i); p = j.get_frames(0).get_translation(); out[j.getName()] = np.array([p.get(0), p.get(1), p.get(2)])
    return out


if __name__ == "__main__":
    r = build(sys.argv[1] if len(sys.argv) > 1 else "subject2")
    print({k: (round(v, 5) if isinstance(v, float) else Path(v).name) for k, v in r.items()})
    gv, gr = joint_geometry(r["VS_GA"]), joint_geometry(r["VS_VA"])
    print("max joint-offset diff VS_GA vs released video model (mm):", round(max(np.abs(gv[k] - gr[k]).max() for k in gv) * 1000, 3))
