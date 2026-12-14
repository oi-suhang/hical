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

Run the steps in order; later steps read earlier outputs.

```bash
# 1. OpenCap: video keypoints -> marker enhancer -> inverse kinematics
python -m hical.preprocessing.opencap_video_ik
python -m hical.preprocessing.opencap_v03_ik
python -m hical.preprocessing.opencap_v01_ik
python -m hical.preprocessing.opencap_scaled_models_run
python -m hical.preprocessing.opencap_v01_released_ik

# 2. SUMediPose: frames -> keypoints (GPU) -> triangulation -> inverse kinematics, then the evaluation steps for all participants
python -m hical.preprocessing.sumedipose_download
python -m hical.preprocessing.sumedipose_detect > <OUT>/sumedi/detect_full_20261104.log
python -m hical.preprocessing.sumedipose_triangulate
python -m hical.pipelines.sumedipose_full                     # restart from step k with: ... sumedipose_full k

# 3. Main evaluation and comparators
python -m hical.core.evaluation opencap                       # SUMediPose: run by the step-2 driver
python -m hical.comparators.carstensen_methcomp opencap
python -m hical.comparators.constant_offsets opencap
python -m hical.comparators.carstensen2004_personal opencap
SUMEDI_SET=full python -m hical.comparators.carstensen2004_personal sumedi
python -m hical.comparators.seq2seq opencap
SUMEDI_SET=full python -m hical.comparators.seq2seq sumedi
python -m hical.comparators.gru_comparators opencap
SUMEDI_SET=full python -m hical.comparators.gru_finetuned sumedi
python -m hical.analyses.by_target
PAPER_SU=full python -m hical.figures.result_tables

# 4. Offsets, attribution and the GRU for uncalibrated targets
python -m hical.analyses.offset_components opencap
SUMEDI_SET=full python -m hical.analyses.offset_components sumedi
python -m hical.comparators.gru_others opencap
SUMEDI_SET=full python -m hical.comparators.gru_others sumedi
python -m hical.analyses.attribution_tables
python -m hical.analyses.attribution_summary

# 5. Second pipeline configurations, segment positions, per-DOF errors and other runs
python -m hical.core.evaluation opencap_v01
python -m hical.pipelines.sumedipose_3cam
python -m hical.positions.opencap_positions all
python -m hical.analyses.positions_table
python -m hical.pipelines.extra_experiments cpu               # per-DOF errors, timing, learning curve
python -m hical.pipelines.extra_experiments gpu               # BlazePose-Seq2Seq with per-fold tuning
python -m hical.analyses.supplementary_summary
python -m hical.analyses.reference_ranges                     # McGinley et al. (2009) ranges (Discussion)

# 6. Figures (written to <OUT>/paper/manuscript_figures)
python -m hical.figures.make_paper
```

| Manuscript item | Produced by | Output |
|---|---|---|
| Table 2 (comparison with published methods) | `analyses.comparison_table`; extra rows from `analyses.attribution_tables` and `attribution_summary` | `paper/results_20261104/comparison.md`, `review_20261209/` |
| Table 3 (angle and joint-centre error of the position pipeline) | `analyses.positions_table` | `paper/results_20261104/positions.md` |
| Figures 2-6, Supplementary Figure S1 | `figures.make_paper` | `paper/manuscript_figures/` |
| Supplementary Table S1 (per-DOF error) | `pipelines.extra_experiments cpu`, `analyses.supplementary_summary` | `exp_20261107/` |
| Supplementary Tables S2 and S4 (attribution, variance components) | `analyses.offset_components`, `analyses.attribution_tables` | `review_20261209/tableS3_rows.tex`, `tableS4_rows.tex` |
| Supplementary Table S3 (calibrated vs uncalibrated targets) | `analyses.by_target`, `comparators.gru_others` | `final/by_target.csv` |
| Supplementary Section S6 (second configurations, fewer training participants, tuned Seq2Seq) | step 5 | `final/`, `exp_20261107/` |
| Numbers quoted in the text (calibration-free share, interval coverage, GRU cells) | `analyses.attribution_summary` | `review_20261209/analysis.md` |

Figure 1 (study design) is drawn in TikZ. Folder names under `<OUT>` (`final`, `exp_20261107`, `review_20261209`, ...) were kept
from the research code, because scripts read each other's outputs. `docs/MODULE_MAP.md` lists every module and its research-stage
file.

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
