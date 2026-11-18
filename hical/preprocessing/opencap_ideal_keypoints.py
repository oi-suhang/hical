# Part of the HiCal code release. Research-stage name: opencap_ideal_keypoints.py (see docs/MODULE_MAP.md).
"""Synthesize 'ideal' video keypoints for OpenCap LabValidation trials.

Mirrors the marker-enhancer training-data synthesis (Falisse et al. 2025): the 20
OpenCap video-keypoint virtual markers (LaiUhlrich2022_markers_openpose.xml) are
added to the generic model, the model is re-scaled with the authors' mocap scale
setup and static trial, and the mocap IK coordinates drive forward kinematics.
Output: keypoint trajectories (metres, mocap lab frame, mocap IK time base).
"""

from __future__ import annotations

import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import os
import sys
from pathlib import Path

import numpy as np

OPENSIM_ROOT = Path(rf"{_hp.OPENSIM}")
os.environ["PATH"] = str(OPENSIM_ROOT / "bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(OPENSIM_ROOT / "sdk" / "Python"))
import opensim as osim  # noqa: E402

DATA = Path(rf"{_hp.OPENCAP}")
KEYPOINT_XML = Path(rf"{_hp.OPENCAP_CORE}\opensimPipeline\Models\LaiUhlrich2022_markers_openpose.xml")
CACHE = Path(f"{_hp.OUT}/pose2sim/opencap_ideal_keypoints")
MODEL_STEM = "LaiArnoldModified2017_poly_withArms_weldHand"


def scaled_model_with_keypoints(subject: str) -> Path:
    out = CACHE / subject / f"{MODEL_STEM}_scaled_keypoints.osim"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    mdir = DATA / subject / "OpenSimData" / "Mocap" / "Model"
    generic = osim.Model(str(mdir / f"{MODEL_STEM}_generic.osim"))
    keypoints = osim.MarkerSet(str(KEYPOINT_XML))
    for i in range(keypoints.getSize()):
        generic.updMarkerSet().cloneAndAppend(keypoints.get(i))
    generic.finalizeConnections()
    generic_path = out.parent / "generic_with_keypoints.osim"
    generic.printToXML(str(generic_path))
    tool = osim.ScaleTool(str(mdir / f"{MODEL_STEM}_setup_scale.xml"))
    static = str(DATA / subject / "MarkerData" / "Mocap" / "static1.trc")
    tool.getGenericModelMaker().setModelFileName(str(generic_path))
    tool.getGenericModelMaker().setMarkerSetFileName("Unassigned")
    tool.getModelScaler().setMarkerFileName(static)
    tool.getModelScaler().setOutputModelFileName(str(out))
    tool.getModelScaler().setPreserveMassDist(True)
    # MarkerPlacer drops markers absent from the static trial and only moves
    # markers; segment geometry comes from the ModelScaler output.
    tool.getMarkerPlacer().setApply(False)
    tool.setPathToSubject("")
    tool.run()  # return value is unreliable when MarkerPlacer is disabled
    if not out.exists():
        raise RuntimeError(f"ScaleTool failed for {subject}")
    return out


def ideal_keypoints(subject: str, trial: str, names: list[str] | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    model = osim.Model(str(scaled_model_with_keypoints(subject)))
    state = model.initSystem()
    table = osim.TimeSeriesTable(str(DATA / subject / "OpenSimData" / "Mocap" / "IK" / f"{trial}.mot"))
    labels = list(table.getColumnLabels())
    times = np.asarray(table.getIndependentColumn())
    values = table.getMatrix().to_numpy()
    in_degrees = table.getTableMetaDataAsString("inDegrees").strip().lower() == "yes"
    coords = model.getCoordinateSet()
    markers = model.getMarkerSet()
    if names is None:
        kp = osim.MarkerSet(str(KEYPOINT_XML))
        names = [kp.get(i).getName() for i in range(kp.getSize())]
    out = {n: np.zeros((len(times), 3)) for n in names}
    for f in range(len(times)):
        for c, label in enumerate(labels):
            if not coords.contains(label):
                continue
            coord = coords.get(label)
            v = values[f, c]
            if in_degrees and coord.getMotionType() == 1:  # rotational
                v = np.deg2rad(v)
            coord.setValue(state, v, False)
        model.realizePosition(state)
        for n in names:
            loc = markers.get(n).getLocationInGround(state)
            out[n][f] = [loc.get(0), loc.get(1), loc.get(2)]
    return times, out
