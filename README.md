# HiCal: personal calibration of markerless joint angles from a few paired trials

Code for the paper *A personal calibration method using a few paired trials to reduce joint-angle error in markerless
motion capture* (Hang Su and Tingfeng Wang).

HiCal is a calibration layer placed after a fixed video-based (markerless) motion-capture pipeline. It learns the error that all
people share from training participants and, from a few calibration trials recorded with both video and optical motion capture,
estimates a new person's own error: terms that change with pose, and an offset that is correlated across activities and therefore
also corrects activities that were not calibrated. Every corrected angle comes with a prediction interval. The repository contains
the method, the comparison methods, the preprocessing of the two public datasets, and the scripts behind every table and data
figure of the paper.

## Repository layout

```
hical/
  paths.py          dataset, tool and output locations (environment variables or configs/paths.json)
  preprocessing/    public data -> joint angles (OpenCap LabValidation, SUMediPose)
  core/             the HiCal method and the main leave-one-subject-out evaluation
  comparators/      published and learned comparison methods
  analyses/         tables and supplementary analyses
  positions/        corrected angles inside inverse kinematics (segment and joint-centre positions)
  figures/          figures
  pipelines/        drivers that run several steps in order
configs/            paths.example.json (copy to paths.json)
docs/MODULE_MAP.md  every module, the research-stage file it came from, and its purpose
references/methcomp R scripts that produce reference values for the MethComp re-implementations
requirements/       package versions used for the paper
```

The code is the research code reorganised for release: modules were renamed and grouped, and every hard-coded location now comes
from `hical/paths.py`; the computations are unchanged (see "Verification" below). Names of folders inside the output directory
(`final`, `cx13`, `exp_20261107`, ...) were kept from the research stage, because many scripts read each other's outputs.

## Installation

The main environment uses **Python 3.8**, because the code imports the Python bindings shipped with **OpenSim 4.5**
(`<OpenSim>/sdk/Python`, built for Python 3.8). Tested on Windows 10 with a 4 GB RTX 3050.

```bash
conda create -n hical python=3.8
conda activate hical
pip install -r requirements/main.txt
pip install -e .
```

You also need

1. **OpenSim 4.5** (https://simtk.org/projects/opensim), installed with its Python bindings (`sdk/Python`).
2. **opencap-core** (`git clone https://github.com/stanfordnmbl/opencap-core`): OpenSim setups and models and the marker-enhancer
   weights.
3. Optional environments: `requirements/synthpose.txt` for SynthPose detection (Supplementary Note 2) and
   `requirements/render.txt` (pyvista) for the bone-mesh renders of Appendix Fig. A1.

## Data

| Dataset | Where | Setting |
|---|---|---|
| OpenCap LabValidation, with videos (Uhlrich et al., PLoS Comput Biol 2023) | https://simtk.org/projects/opencap | `OPENCAP` = the `LabValidation_withVideos` folder |
| SUMediPose (Harvard Dataverse, doi:10.7910/DVN/GRRROM; CC BY-NC-SA 4.0) | `python -m hical.preprocessing.sumedipose_download` fetches the camera C2 and C3 frame zips (walk A1, squat A3, squat jump A8) and the mocap `WCS/` zips | `SUMEDI` |
| SUMediPose metadata | download from the same Dataverse record: `SUMediPose.csv` (into `SUMEDI`) and `subject_info.tab`, `markers_points.json`, `external_calibration.tab`, `subject_map.json`, the `calibration/external/matrix/*.npz` files (into `SUMEDI_META`, the `.npz` files in a subfolder `calibration_external_matrix`) | `SUMEDI_META` |
| SUMediPose camera C1 (3-camera configuration only) | `python -m hical.preprocessing.sumedipose_download_c1` (into `SUMEDI/frames/C1`) | `SUMEDI` |

## Configuration

Copy `configs/paths.example.json` to `configs/paths.json` and edit it, or set environment variables `HICAL_<NAME>`
(for example `HICAL_OUT`). Relative paths are relative to the repository root.

| Name | Meaning |
|---|---|
| `OUT` | results root; every script writes below it |
| `OPENCAP`, `SUMEDI`, `SUMEDI_META` | datasets (see above) |
| `OPENCAP_CORE` | opencap-core clone |
| `OPENSIM` | OpenSim 4.5 installation |
| `SYNTHPOSE_MODEL` | local copy of `stanfordmimi/synthpose-vitpose-huge-hf` (Supplementary Note 2 only) |
| `METHCOMP` | folder with the MethComp reference results (`references/methcomp`) |
| `CUDA_DLL_DIR` | Windows only: folder with the cuDNN/CUDA DLLs needed by onnxruntime-gpu (for example `<env>/Lib/site-packages/torch/lib`) |
| `PY_MAIN`, `PY_SYNTHPOSE` | Python interpreters used by the drivers (default: the current one) |

Every command below is run from the repository root as `python -m <module>`. Several scripts accept a number of worker
processes; the evaluation also reads `FA_WORKERS`.

## Reproducing the paper

The steps must run in this order, because later steps read earlier outputs. `SUMEDI_SET=full` selects all 25 SUMediPose
participants (without it, the 10-participant development subset is used).

### 1. OpenCap: video keypoints to joint angles

```bash
python -m hical.preprocessing.opencap_video_ik            # keypoints -> enhancer v0.3 -> IK; <OUT>/pose2sim/...
python -m hical.preprocessing.opencap_v03_ik              # main configuration (enhancer v0.3): <OUT>/v03off
python -m hical.preprocessing.opencap_v01_ik              # released v0.1 markers -> IK: <OUT>/g0r
python -m hical.preprocessing.opencap_scaled_models_run   # scale factors: <OUT>/f2
python -m hical.preprocessing.opencap_v01_released_ik     # second configuration (enhancer v0.1): <OUT>/f3t
```

### 2. SUMediPose: frames to joint angles

```bash
python -m hical.preprocessing.sumedipose_download
python -m hical.preprocessing.sumedipose_detect > <OUT>/sumedi/detect_full_20261104.log   # RTMPose keypoints (GPU)
python -m hical.preprocessing.sumedipose_triangulate      # camera poses (PnP) and triangulation, calibration participants
python -m hical.pipelines.sumedipose_full                 # remaining steps for all participants (see below)
```

`hical.pipelines.sumedipose_full` waits until the detection log ends with `ALL DONE`, then runs triangulation of all participants,
video and mocap IK, the walking IK with 1-s restarts, the position pipeline, the arm analysis, the main evaluation, the
Carstensen-type and constant-offset comparators, the split by target activity, the stage gains, the population-term selection
and the quadratic-term variants. It can be restarted from a given step (`python -m hical.pipelines.sumedipose_full 6`).

### 3. Main evaluation and comparators (Table 1, Fig. 3, Supplementary Tables S2, S5, S8, S9)

```bash
python -m hical.core.evaluation opencap                     # <OUT>/final/opencap
SUMEDI_SET=full python -m hical.core.evaluation sumedi      # <OUT>/final_sumedi_full_20261104/sumedi (also run by the driver)
python -m hical.comparators.carstensen_methcomp opencap     # constant-bias and proportional-bias models
python -m hical.comparators.constant_offsets opencap        # personal bias correction
python -m hical.comparators.carstensen2004_personal opencap # linear conversion + personal random effects
SUMEDI_SET=full python -m hical.comparators.carstensen2004_personal sumedi
python -m hical.comparators.seq2seq opencap                 # BlazePose-Seq2Seq
SUMEDI_SET=full python -m hical.comparators.seq2seq sumedi
python -m hical.comparators.gru_comparators opencap         # learned comparators (Supplementary Table S6)
SUMEDI_SET=full python -m hical.comparators.gru_finetuned sumedi
python -m hical.analyses.comparison_table                   # Table 1
python -m hical.analyses.by_target                          # Supplementary Tables S8, S9
PAPER_SU=full python -m hical.figures.result_tables         # <OUT>/paper/paper_figs/final_su25/tables.md (values behind Supplementary Tables S2-S6)
```

### 4. Second pipeline configurations (Supplementary Table S3)

```bash
python -m hical.core.evaluation opencap_v01
python -m hical.pipelines.sumedipose_3cam                   # downloads C1, detection, 3-camera IK, evaluation
```

### 5. Positions (Table 2, Fig. 7, Supplementary Note 3)

```bash
python -m hical.positions.opencap_positions all             # <OUT>/full10_20261102
SUMEDI_SET=full python -m hical.positions.sumedipose_positions all   # also run by the SUMediPose driver
python -m hical.analyses.positions_table                    # Table 2
python -m hical.positions.arms all                          # arm handling (secondary analysis)
python -m hical.pipelines.synthpose_full                    # SynthPose marker source (Supplementary Note 2, Table S7)
```

### 6. Per-DOF errors, learning curve, inverse dynamics, tuned Seq2Seq (Appendix Tables A1-A4)

```bash
python -m hical.pipelines.extra_experiments cpu     # per-DOF errors and learning curve
python -m hical.pipelines.extra_experiments id      # inverse dynamics (OpenCap force plates)
python -m hical.pipelines.extra_experiments gpu     # Seq2Seq with per-fold Bayesian tuning
python -m hical.analyses.supplementary_summary      # summary tables A1-A3
python -m hical.analyses.reference_ranges           # McGinley et al. (2009) reference ranges (Discussion)
```

### 7. Figures

```bash
python -m hical.figures.visual_example select       # choose the example participant, trials and key frames
python -m hical.figures.mesh_pose                   # bone poses at the key frames
python -m hical.figures.mesh_render                 # render environment (pyvista): flat renders and camera
python -m hical.figures.mesh_error_render err       # render environment: bones coloured by angle error
python -m hical.figures.mesh_error_render solo      # render environment: renders for the joint insets
python -m hical.pipelines.extra_experiments vis     # skeletons drawn on the OpenCap video
python -m hical.figures.visual_example              # Appendix Figs. A1 and A2
python -m hical.figures.make_paper                  # all data figures under the manuscript's file names
```

Figs. 1 and 2 of the paper (study design and computation flowchart) are drawn in TikZ in the manuscript sources.

## Using HiCal on other data

The method is in `hical.core.model` (`Final`, linear terms and personal offsets), `hical.core.quadratic` (`QuadG`, quadratic
term) and `hical.core.evaluation` (`Fold`: pooled branch, averaging weights and prediction intervals). A trial is a dict with
keys `s` (participant), `t` (trial), `a` (activity), `Y` (reference angles, frames x 18) and `"v0.3"` (video angles, frames x 18);
see `hical.core.model.load_opencap` and `load_sumedi` for the expected format. All population parameters are specific to one
fixed pipeline and have to be learned again for another pipeline.

## Verification of the release

After the reorganisation, single held-out participants were re-run with this code on the research-stage inputs and compared
with the stored results from which the paper's tables were made (all scheme x method x activity cells), and the reference-range
analysis was re-run on the stored per-DOF results; see `docs/VERIFICATION.md`.

## Licence and citation

MIT licence (`LICENSE`), except `hical/comparators/altreg.py` and `hical/comparators/methcomp.py`, which follow the methods of the
R package MethComp and are released under GPL-2.0-or-later (`LICENSES/GPL-2.0.txt`). Third-party software, model weights and data
are not included; see `NOTICE.md`. If you use this code,
please cite the paper (see `CITATION.cff`).
