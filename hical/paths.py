"""Locations of the datasets, external tools and outputs used by the HiCal code.

Every value is read, in this order, from
  1. the environment variable HICAL_<NAME> (for example HICAL_OUT),
  2. configs/paths.json in the repository (copy configs/paths.example.json and edit it),
  3. the default below.
All values are strings with forward slashes, so they can be used directly in f-strings and Path(...).
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1].as_posix()
_CFG_FILE = Path(REPO) / "configs" / "paths.json"
_CFG = json.loads(_CFG_FILE.read_text(encoding="utf-8")) if _CFG_FILE.exists() else {}


def _get(name, default):
    value = os.environ.get("HICAL_" + name) or _CFG.get(name) or default
    value = str(value).replace("\\", "/").rstrip("/")
    if value and name not in ("PY_MAIN", "PY_SYNTHPOSE") and not Path(value).is_absolute():
        value = (Path(REPO) / value).as_posix()                    # relative entries are relative to the repository root
    return value


# results root: every script writes below this folder (intermediate files, tables, figures)
OUT = _get("OUT", REPO + "/outputs")

# datasets
OPENCAP = _get("OPENCAP", REPO + "/data/OpenCap/LabValidation_withVideos")   # OpenCap LabValidation (Uhlrich et al. 2023), with videos
SUMEDI = _get("SUMEDI", REPO + "/data/SUMediPose")              # SUMediPose (Harvard Dataverse doi:10.7910/DVN/GRRROM): frames/C1|C2|C3, WCS/, SUMediPose.csv
SUMEDI_META = _get("SUMEDI_META", REPO + "/data/SUMediPose_meta")   # SUMediPose metadata (subject_info.tab, calibration files)

# external software and models
OPENCAP_CORE = _get("OPENCAP_CORE", REPO + "/external/opencap-core")   # clone of github.com/stanfordnmbl/opencap-core (setups, models, enhancer weights)
OPENSIM = _get("OPENSIM", "C:/OpenSim 4.5")                     # OpenSim 4.5 installation: Python bindings (sdk/Python), bin/, bone geometry
SYNTHPOSE_MODEL = _get("SYNTHPOSE_MODEL", REPO + "/external/synthpose-vitpose-huge-hf")   # Hugging Face stanfordmimi/synthpose-vitpose-huge-hf
METHCOMP = _get("METHCOMP", REPO + "/references/methcomp")      # R reference results for the MethComp re-implementations
CUDA_DLL_DIR = _get("CUDA_DLL_DIR", "")                         # Windows only: folder with cuDNN/CUDA DLLs for onnxruntime-gpu (e.g. <env>/Lib/site-packages/torch/lib)

# Python interpreters used by the pipeline drivers (the detection and SynthPose steps need their own environments)
PY_MAIN = _get("PY_MAIN", "") or sys.executable
PY_SYNTHPOSE = _get("PY_SYNTHPOSE", "") or sys.executable
