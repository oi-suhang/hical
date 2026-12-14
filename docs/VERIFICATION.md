# Verification of the release

The release code is the research code with renamed modules and configurable file locations. To check that nothing changed in
the computations, the release code was run on the research-stage inputs (joint angles and intermediate files) and its results were
compared with the stored results from which the paper was written. The release scripts only read those inputs; results were
written to a separate folder.

| Check | Release command | Compared with | Result |
|---|---|---|---|
| Main evaluation, OpenCap, one held-out participant (subject3), all calibration schemes, draws, methods and activities | `hical.core.evaluation._sub(("opencap", "subject3"))` | stored `final/opencap/cells.csv` | identical: 288 of 288 cells, largest difference 8.9e-16 deg (floating-point rounding) |
| Main evaluation, SUMediPose 25 participants, one held-out participant (S7) | `SUMEDI_SET=full`, `_sub(("sumedi", "S7"))` | stored `final_sumedi_full_20261104/sumedi/cells.csv` | all 216 cells present; equal to at least 6 decimal places, largest difference 2.3e-7 deg (122 cells differ by more than 1e-9 deg). The paper reports 2 decimals, so no reported value changes. The OpenCap fold is bit-identical; the cause of the tiny SUMediPose differences was not traced; their size is that of floating-point rounding (for example a different order of summation in linear algebra routines) |
| Table 2 (comparison with published methods) | `python -m hical.analyses.comparison_table` | stored `comparison.md` | identical for every row in the stored file; the three rows added later (Carstensen 2004 x 2, BlazePose-Seq2Seq) match the paper |
| Table 3 (position pipeline) | `python -m hical.analyses.positions_table` | stored `positions.md` | identical |
| Supplementary Table S3 (calibrated vs uncalibrated targets) | `python -m hical.analyses.by_target` (OpenCap; SUMediPose with `SUMEDI_SET=full`) | stored `by_target.csv` | OpenCap identical; SUMediPose identical for all 40 stored rows, plus 5 fine-tuned GRU rows that were computed after the stored file and match the paper |
| McGinley reference ranges (Discussion) | `python -m hical.analyses.reference_ranges` | numbers in the paper | identical (e.g. DOFs above 5 deg: OpenCap 6 -> 0, SUMediPose 11 -> 4) |
| Oracle after the population term and variance components (added December 2026) | `hical.analyses.offset_components._sub` for OpenCap subject3, the all-participant job, and SUMediPose S7 (`SUMEDI_SET=full`) | stored `review_20261209/<cfg>/cells_extra.csv`, `vc_folds.csv`, `vc_full.csv`, `trials.csv` | cells identical (largest difference 1.8e-15 deg OpenCap, 3.2e-8 deg SUMediPose); trial counts identical; variance components within 2.5e-4 deg^2 (rho within 3.2e-5), the convergence tolerance of the REML fit; Supplementary Table S4 prints tau and sigma to 1 decimal and rho to 2, so no printed value changes |
| Fine-tuned GRU, 'all other activities' (added December 2026) | `hical.comparators.gru_others._sub(('opencap', 'subject3'))` | stored `final/opencap/learned_others.csv` | identical: 24 of 24 rows, largest difference 4.4e-16 deg |
| Supplementary Tables S2 and S4, numbers of the December 2026 analyses | `python -m hical.analyses.attribution_tables`, `python -m hical.analyses.attribution_summary` on copies of the stored inputs | stored `review_20261209/tableS3_rows.tex`, `tableS4_rows.tex`, `s3_values.csv`, `analysis.md` | byte-identical |
| Figures of the CMPB manuscript | `python -m hical.figures.make_paper` (output redirected) | the figure files submitted with the manuscript | Figures 2-6 pixel-identical when rendered at 100 dpi; Supplementary Figure S1 identical in text and numbers, 0.45% of pixels differ slightly (anti-aliasing from a different drawing order) |
| Imports | every module imported in its own process (Python 3.8 environment) | | all modules import, except: the two pyvista renderers (import in the render environment), six modules that run their analysis at import (no `__main__` guard; byte-compiled instead), and `opencap_humerus_scale`, which lists `<OUT>/pose2sim/...` at import and therefore needs step 1 of the OpenCap preprocessing first |

Changes to code behaviour made for the release (all other changes are imports and file locations):

* `hical/figures/overlay.py`: the pose of the video frame used to draw skeletons on the OpenCap video (`RT.npy`) is loaded only if
  it exists. It is used only for overlay figures that are not in the paper; position results never read it. The research
  scripts that estimated it (`overlay_calib*`, `overlay_register`) are not part of the release.
* `hical/preprocessing/sumedipose_detect.py`, `hical/positions/arm_detectors.py`: the CUDA DLL folder for onnxruntime-gpu is
  added only if `CUDA_DLL_DIR` is set.
* The method is labelled "Ours" in `hical/figures/paper_figures.py` (participant and coverage figures), `hical/figures/cohort.py` and
  `hical/figures/body_map.py`, as in the CMPB manuscript (the research stage replaced the label when drawing the final figures).
* `hical/preprocessing/sumedipose_download.py`: default parallelism lowered to 2 files x 2 connections (the research run used
  3 x 12) to keep the load on Harvard Dataverse moderate; the downloaded files are the same.
* Added: `hical/paths.py`, `hical/analyses/reference_ranges.py` (the McGinley analysis, previously an interactive script) and
  `hical/figures/make_paper.py` (calls existing figure functions and copies the outputs under the manuscript file names).
