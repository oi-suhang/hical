# HiCal: personal calibration of markerless joint angles from a few paired trials

Code for the paper *A personal calibration method using a few paired trials to reduce joint-angle error in markerless
motion capture* (Hang Su and Tingfeng Wang).

HiCal is a correction layer placed after a fixed video-based (markerless) motion-capture pipeline. It learns the error shared by
all people from training participants and, from a few trials recorded with both video and optical motion capture, estimates a new
person's own error: pose-dependent terms and an offset that is correlated across activities, so activities that were not
calibrated are corrected too. Every corrected angle comes with a prediction interval.

## Installation

Python 3.8 (required by the OpenSim 4.5 Python bindings). Tested on Windows 10 with a 4 GB RTX 3050.

```bash
conda create -n hical python=3.8
conda activate hical
pip install -r requirements/main.txt
pip install -e .
```

Also needed: [OpenSim 4.5](https://simtk.org/projects/opensim) with its Python bindings, and a clone of
[opencap-core](https://github.com/stanfordnmbl/opencap-core) (OpenSim setups, models and marker-enhancer weights).

## Data and configuration

| Dataset | Source | Setting |
|---|---|---|
| OpenCap LabValidation, with videos | https://simtk.org/projects/opencap | `OPENCAP` |
| SUMediPose (CC BY-NC-SA 4.0) | Harvard Dataverse, doi:10.7910/DVN/GRRROM; `python -m hical.preprocessing.sumedipose_download` | `SUMEDI` |
| SUMediPose metadata | same record: `SUMediPose.csv` into `SUMEDI`; `subject_info.tab`, `markers_points.json`, `external_calibration.tab`, `subject_map.json` and `calibration/external/matrix/*.npz` (subfolder `calibration_external_matrix`) into `SUMEDI_META` | `SUMEDI_META` |

Copy `configs/paths.example.json` to `configs/paths.json` and set the dataset folders, `OPENCAP_CORE`, `OPENSIM` and `OUT`
(results root), or use environment variables `HICAL_<NAME>`. All commands run from the repository root. `SUMEDI_SET=full`
selects all 25 SUMediPose participants; `FA_WORKERS` sets the number of parallel workers.

## Reproducing the paper

One driver runs every step in order (later steps read earlier outputs):

```bash
python -m hical.pipelines.reproduce              # all steps
python -m hical.pipelines.reproduce 3            # from step 3 on (e.g. after a stop)
python -m hical.pipelines.reproduce 4 4          # only step 4
python -m hical.pipelines.reproduce --dry-run    # list the commands without running them
```

1. OpenCap: video keypoints, marker enhancer and inverse kinematics.
2. SUMediPose: download, 2-D detection (GPU), triangulation, inverse kinematics and evaluation of all participants.
3. Main evaluation and the comparison methods.
4. Personal-offset components, fine-tuned GRU for uncalibrated activities, attribution tables.
5. Second pipeline configurations, segment positions, per-DOF errors, timing, learning curve and tuned Seq2Seq.
6. Figures 2-6 and Supplementary Figure S1, written to `<OUT>/paper/manuscript_figures` (Figure 1 is drawn in TikZ).

The run stops at the first failing module and logs to `<OUT>/reproduce.log`. `docs/MODULE_MAP.md` describes every module.

## Using HiCal on other data

The method is in `hical.core.model` (`Final`), `hical.core.quadratic` (`QuadG`) and `hical.core.evaluation` (`Fold`: pooled
branch, averaging weights and prediction intervals). A trial is a dict with keys `s` (participant), `t` (trial), `a` (activity),
`Y` (reference angles, frames x 18) and `"v0.3"` (video angles, frames x 18); see `hical.core.model.load_opencap`. The population
parameters belong to one fixed pipeline and must be learned again for another pipeline.

## Verification

The released code was re-run on the research-stage inputs and compared with the stored results behind the paper; see
`docs/VERIFICATION.md`.

## Licence and citation

MIT (`LICENSE`), except `hical/comparators/altreg.py` and `hical/comparators/methcomp.py` (GPL-2.0-or-later, following the R
package MethComp; `LICENSES/GPL-2.0.txt`). Third-party software, model weights and data are not included (`NOTICE.md`). If you
use this code, please cite the paper (`CITATION.cff`).
