# Module map

Each module of the release and the research-stage file it was renamed from. The code of every module is the research code with only
imports and file locations changed (locations now come from `hical/paths.py`); output folder names inside `<OUT>` were kept, so
names such as `cx13`, `final` or `exp_20261107` refer to the research stage that first produced them.

Table and figure numbers in the Purpose column refer to an earlier draft of the paper unless they are marked CMPB; the README
lists which command produces each table and figure of the CMPB manuscript.

## Preprocessing: from public data to joint angles

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.preprocessing.marker_enhancer` | `pose2sim-main/Pose2Sim/biomechanics/marker_enhancer_torch.py` | PyTorch port of the OpenCap LSTM marker enhancer (v0.1-v0.3); loads the original weights from opencap-core. |
| `hical.preprocessing.opencap_humerus_scale` | `source_attr/f3_run_20261017.py` | Leave-one-subject-out humerus scale factors (used by `opencap_v01_released_ik`). |
| `hical.preprocessing.opencap_ideal_keypoints` | `pose2sim-main/Pose2Sim/biomechanics/opencap_ideal_keypoints.py` | OpenSim helpers (import of `opensim`, model names) and 'ideal' keypoints from mocap IK for OpenCap LabValidation. |
| `hical.preprocessing.opencap_io` | `source_attr/f1_analysis_20261016.py` | OpenCap I/O and statistics helpers (`read_mot`, dataset location, participant bootstrap). |
| `hical.preprocessing.opencap_keypoint_errors` | `pose2sim-main/Pose2Sim/experiments/opencap_keypoint_error_structure_20261010.py` | Error structure of triangulated OpenCap keypoints against ideal keypoints (bias, slow and fast parts). |
| `hical.preprocessing.opencap_scaled_models` | `source_attr/f2_models_20261017.py` | OpenSim model scaling helpers (video- and mocap-scaled models, scale factors). |
| `hical.preprocessing.opencap_scaled_models_run` | `source_attr/f2_run_20261017.py` | Builds the scaled models and scale-factor files for every OpenCap participant (`<OUT>/f2`). |
| `hical.preprocessing.opencap_v01_ik` | `source_attr/g0r_run_20261017.py` | OpenCap video IK with marker enhancer v0.1 (second pipeline configuration). |
| `hical.preprocessing.opencap_v01_released_ik` | `source_attr/f3t_run_20261018.py` | OpenCap IK on the released enhancer v0.1 markers (`<OUT>/f3t`; the HRNet 2-camera RAW files are the v0.1 configuration). |
| `hical.preprocessing.opencap_v03_ik` | `source_attr/v03off_run_20261018.py` | OpenCap video IK with marker enhancer v0.3 on the full keypoint sequences (main configuration, `<OUT>/v03off`). |
| `hical.preprocessing.opencap_video_ik` | `pose2sim-main/Pose2Sim/experiments/opencap_ik_bias_correction_20261010.py` | OpenCap keypoints -> marker enhancer -> OpenSim IK with the dataset's video setups (shared IK utilities). |
| `hical.preprocessing.sumedipose_detect` | `external/sumedi_detect_20261018.py` | SUMediPose 2-D keypoints (RTMPose Halpe26 via rtmlib) read directly from the frame zips. |
| `hical.preprocessing.sumedipose_download` | `external/sumedi_download_full_c23_20261103.py` | Download of the SUMediPose files used (cameras C2 + C3, walk / squat / squat jump, mocap WCS) from Harvard Dataverse. |
| `hical.preprocessing.sumedipose_download_c1` | `external/sumedi_download_c1_20261104.py` | Download of the front camera C1 for the 3-camera configuration. |
| `hical.preprocessing.sumedipose_ik` | `external/sumedi_ik_20261019.py` | SUMediPose video and mocap kinematics with the OpenCap toolchain (enhancer v0.3, scaling, IK). |
| `hical.preprocessing.sumedipose_triangulate` | `external/sumedi_tri_20261019.py` | Camera poses by PnP against the mocap joint centres and DLT triangulation (10 calibration participants). |
| `hical.preprocessing.sumedipose_triangulate_full` | `external/sumedi_tri_full_20261104.py` | Triangulation for all participants with the camera poses of `sumedipose_triangulate` (2 or 3 cameras). |
| `hical.preprocessing.sumedipose_walk_ik` | `correction/s4_ik_restart_20261020.py` | Video-only IK of SUMediPose walking with 1-s restarts (2 cameras). |
| `hical.preprocessing.sumedipose_walk_ik_3cam` | `correction/s4b_restart_3cam_20261020.py` | Video-only IK of SUMediPose walking with 1-s restarts (3 cameras). |

## HiCal method and main evaluation

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.core.activity_covariance` | `correction/cx8b_activity_cov_20261019.py` | Unstructured activity covariance variant of the offset model (sensitivity analysis). |
| `hical.core.derived_metrics` | `correction/cx17_athlete_metrics_20261020.py` | Derived kinematic metrics (peak angles, range of motion, left-right difference), ICC and limits of agreement. |
| `hical.core.design` | `correction/cx8_optimal_design_20261019.py` | Activity indexing (`setup`) and the posterior-variance criterion for choosing calibration activities (Supplementary Fig. S1). |
| `hical.core.evaluation` | `correction/final_all_20261020.py` | Main evaluation: leave-one-subject-out over participants, calibration schemes and draws, weights, intervals (`<OUT>/final`). |
| `hical.core.intervals_base` | `correction/cx3_uncertainty_20261018.py` | Prediction-interval building blocks (posterior variance, weighted quantiles). |
| `hical.core.model` | `correction/hical_final.py` | The HiCal model (`Final`) with the pooled branch and simple comparators; dataset loaders and static poses. |
| `hical.core.offsets` | `correction/cx5_sumedi_20261019.py` | Personal offsets: REML variance components and BLUP; SUMediPose trial loader and helpers. |
| `hical.core.population` | `correction/cx1_ab_20261018.py` | Population term g_a (nested selection among none / constant / linear / ridge), OpenCap loader and shared helpers. |
| `hical.core.quadratic` | `correction/hical_q.py` | Quadratic pose term (orthogonalised features, ridge with penalty alpha_a) and the non-hierarchical comparator. |
| `hical.core.shrinkage` | `correction/cx2_shrink_20261018.py` | Shrinkage helpers and the cross-session check used by the interval code. |
| `hical.core.slope_gate` | `correction/cx13b_slope_general_20261020.py` | Gate c_a for the personal slope, chosen by inner leave-one-subject-out validation. |
| `hical.core.slopes` | `correction/cx13_random_slope_20261020.py` | Personal linear pose slope: PCA pose features, trial slopes, covariances Psi and Omega, empirical-Bayes shrinkage. |

## Comparison methods

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.comparators.altreg` | `correction/altreg_py.py` | Python port of MethComp AltReg (Carstensen 2004 linear conversion between methods). |
| `hical.comparators.altreg_validate` | `correction/altreg_validate_20261106.py` | Check of `altreg` against reference results of the original R implementation. |
| `hical.comparators.carstensen2004` | `correction/cx18d_carstensen2004_20261106.py` | Carstensen (2004) linear conversion, population only. |
| `hical.comparators.carstensen2004_personal` | `correction/cx18e_carstensen2004_blup_20261106.py` | Carstensen (2004) linear conversion with personal random effects (Table 1). |
| `hical.comparators.carstensen_methcomp` | `correction/cx18c_carstensen_faithful_20261021.py` | Constant-bias and proportional-bias comparators on the joint-angle data (Table 1). |
| `hical.comparators.constant_offsets` | `correction/const_baseline_20261027.py` | Constant personal offsets estimated from the calibration trials (personal bias correction, Table 1). |
| `hical.comparators.donahue_check` | `correction/check_donahue_style_20261106.py` | Bias correction applied as published by Donahue et al. (2026), next to our constant-offset comparator. |
| `hical.comparators.gru` | `correction/cx16e_learned_fixed_20261020.py` | Bidirectional GRU correctors (population and personally fine-tuned) on packed sequences. |
| `hical.comparators.gru_comparators` | `correction/cx21e_learned_v3_20261022.py` | Learned comparators and model averages against HiCal (Supplementary Table S6). |
| `hical.comparators.gru_ensemble` | `correction/cx16g_ensemble_weights_20261021.py` | Weights of the 50/50 averages of HiCal and GRU models. |
| `hical.comparators.gru_finetuned` | `correction/cx21e_learned_lite_20261105.py` | Personally fine-tuned GRU only, for the full SUMediPose set. |
| `hical.comparators.gru_others` | `correction/review_gru_others_20261209.py` | Personally fine-tuned GRU for the 'all other activities' scheme (added December 2026; CMPB Table 2, Supplementary Table S3). |
| `hical.comparators.methcomp` | `correction/methcomp_py.py` | Python re-implementation of MethComp BA.est and DA.reg (Carstensen-type constant- and proportional-bias models). |
| `hical.comparators.seq2seq` | `correction/cx22_seq2seq_20261106.py` | Reproduction of BlazePose-Seq2Seq (Hulleck et al. 2024) with the fixed configuration (Table 1). |
| `hical.comparators.seq2seq_tuned` | `correction/cx22b_seq2seq_tuned_20261107.py` | BlazePose-Seq2Seq with per-fold Bayesian hyperparameter search (Appendix Table A3). |

## Analyses for the tables and supplementary results

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.analyses.ablation` | `correction/cx20_ablation_20261020.py` | Ablation ladder from the raw pipeline to the full method. |
| `hical.analyses.by_target` | `correction/tables_by_target_20261025.py` | Results split by whether the target activity was calibrated (Supplementary Tables S8, S9; script). |
| `hical.analyses.attribution_summary` | `correction/review_analyze_20261209.py` | Numbers from the December 2026 analyses: extra Table 2 rows, share of the reduction without calibration, GRU cells, interval coverage below 0.80, variance components (CMPB). |
| `hical.analyses.attribution_tables` | `correction/review_tables_20261209.py` | LaTeX rows of CMPB Supplementary Tables S2 (attribution of the error reduction) and S4 (variance components). |
| `hical.analyses.offset_components` | `correction/review_exp_20261209.py` | Oracle after the population term, variance components of the personal offsets and trial counts, per held-out participant (added December 2026; CMPB Table 2, Supplementary Table S4). |
| `hical.analyses.comparison_hical_rs` | `correction/cx14_main_final_20261020.py` | Comparison runner of the linear-slope HiCal version (used by `config_generality`). |
| `hical.analyses.comparison_table` | `correction/results_comparison_20261105.py` | Main-text Table 1 (HiCal against published correction methods). |
| `hical.analyses.config_generality` | `correction/cx18_config_generality_20261020.py` | Second pipeline configurations (OpenCap enhancer v0.1, SUMediPose 3 cameras). |
| `hical.analyses.intervals` | `correction/cx23_intervals_final_20261020.py` | Prediction intervals around the final method: coverage and interval score. |
| `hical.analyses.inverse_dynamics` | `correction/cx26_inverse_dynamics_20261107.py` | Joint moments by inverse dynamics with the measured ground reaction forces (Appendix Table A4). |
| `hical.analyses.per_dof_and_learning_curve` | `correction/cx25_perdof_lc_20261107.py` | Per-DOF errors, per-frame dumps, timing and the training-size learning curve (Appendix Tables A1, A2). |
| `hical.analyses.population_selection` | `correction/popterm_selection_20261026.py` | Which population-term candidate was selected and how much it helped (Supplementary Fig. S3). |
| `hical.analyses.positions_table` | `correction/results_positions_20261104.py` | Main-text Table 2 (angle and joint-centre errors as the position pipeline is assembled). |
| `hical.analyses.quadratic_symmetric` | `correction/cx21r_ridge_sym_20261022.py` | Quadratic term with coefficients shared between left and right sides (Supplementary Note 1). |
| `hical.analyses.quadratic_variants` | `correction/cx21q_quad_comparators_20261022.py` | Variants of the quadratic term (Supplementary Note 1 and Table S4). |
| `hical.analyses.quadratic_variants_summary` | `correction/cx21q_analyze_20261022.py` | Summary of the quadratic-term variants (script; runs on import). |
| `hical.analyses.stage_gains` | `correction/stage_gains_20261026.py` | Error after each step of the method in computation order. |
| `hical.analyses.supplementary_summary` | `correction/cx28_exp_summary_20261107.py` | Summary tables of the per-DOF, tuned Seq2Seq, timing and learning-curve runs. |
| `hical.analyses.unseen_activity` | `correction/cx24_unseen_final_20261020.py` | Transfer to activities without calibration and the cross-session check. |
| `hical.analyses.waveform` | `correction/cx27_waveform_20261107.py` | Waveform agreement over the gait cycle, raw pipeline vs HiCal. |

## Segment positions (corrected angles inside inverse kinematics)

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.positions.arm_detectors` | `correction/arm_det_20261103.py` | Stronger arm keypoint detectors on SUMediPose (RTMPose-x, SynthPose). |
| `hical.positions.arm_ik` | `correction/arm_ik_20261103.py` | Arm point distances after IK for the arm variants. |
| `hical.positions.arm_ik_full` | `correction/arm_w5_full_20261104.py` | Arm IK evaluation on the full SUMediPose set. |
| `hical.positions.arm_stages` | `correction/arm_stage_20261103.py` | Shoulder, elbow and wrist distances stage by stage. |
| `hical.positions.arms` | `correction/arm_gate_20261103.py` | Arm handling on top of the position pipeline: keypoint-error gate, arm marker calibration, IK weights. |
| `hical.positions.fixed_geometry_comparison` | `correction/ms_compare_20261102.py` | All position variants on the reference-scaled model, so that gains are attributable. |
| `hical.positions.ik_coordinate_tasks` | `correction/ik_hical_20261102.py` | Inverse kinematics with the corrected angles as OpenSim coordinate tasks (weight W). |
| `hical.positions.ik_truth` | `correction/ik_hical_truth_20261102.py` | Joint-centre errors against the reference model for the IK variants. |
| `hical.positions.leg_detectors` | `correction/leg_det_20261104.py` | Pelvis and lower-limb point distances by keypoint detector. |
| `hical.positions.marker_calibration` | `correction/marker_cal_pilot_20261102.py` | Personal marker calibration (segment-frame offsets with shrinkage) and shared OpenCap helpers. |
| `hical.positions.marker_calibration_combo` | `correction/marker_cal_combo_20261102.py` | Marker calibration combined with the HiCal coordinate tasks (pilot). |
| `hical.positions.marker_pose_term` | `correction/marker_pose_20261102.py` | Pose-dependent population term for marker offsets (pilot, not in the final pipeline). |
| `hical.positions.opencap_positions` | `correction/full10_20261102.py` | OpenCap position pipeline, leave-one-subject-out over 10 participants (Table 2). |
| `hical.positions.reference_scaled_model` | `correction/mocap_model_20261102.py` | Video model scaled with the segment factors of the participant's reference model. |
| `hical.positions.sumedipose_positions` | `correction/sumedi_ms_20261103.py` | SUMediPose position pipeline (Table 2; `all` runs every stage). |
| `hical.positions.synthpose` | `correction/synth_e2e_20261104.py` | SynthPose as marker source: frame list, detection, markers and IK (Supplementary Note 2). |

## Figures

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.figures.cohort` | `correction/cx32_fig_cohort_20261108.py` | Cohort figures: error over trial time and trial x DOF comparison (main-text figures). |
| `hical.figures.body_map` | `correction/fig_bodymap_20261204.py` | CMPB Figure 4: error over the body (body maps and per-DOF dot plots), raw pipeline and ours. |
| `hical.figures.examples` | `correction/fig_examples_final_20261020.py` | Example time series and overlay of one held-out participant. |
| `hical.figures.mesh_error_render` | `correction/cx30c_mesh_err_render_20261109.py` | Error-coloured bone-mesh renders (pyvista). |
| `hical.figures.mesh_pose` | `correction/cx30a_mesh_fk_20261108.py` | Pose of the OpenSim bone meshes at the example frames. |
| `hical.figures.mesh_render` | `correction/cx30b_mesh_render_20261108.py` | Rendering of the posed bone meshes (pyvista). |
| `hical.figures.overlay` | `correction/fig_overlay_20261020.py` | Skeleton overlay on the synchronised OpenCap video. |
| `hical.figures.overlay_calibration` | `correction/overlay_calib_20261020.py` | Rotation between the OpenSim and checkerboard frames for the overlay. |
| `hical.figures.paper_figures` | `correction/fig_scirep_20261025.py` | Main-text figures: participants, ablation, hierarchy, coverage, positions. |
| `hical.figures.population_term` | `correction/fig_popterm_20261026.py` | Supplementary Fig. S3 (population-term selection). |
| `hical.figures.result_tables` | `correction/fig_final_20261020.py` | Result tables (`tables.md`) and supplementary figures from the main evaluation. |
| `hical.figures.stages` | `correction/fig_stages_scirep_20261027.py` | Error after each correction step (figure). |
| `hical.figures.terms` | `correction/fig_terms_20261023.py` | Explanatory figures of the individual terms (figure style also used by other figures). |
| `hical.figures.terms_extract` | `correction/fig_terms_extract_20261023.py` | Data for the per-term figures (one outer fold). |
| `hical.figures.video_overlay` | `correction/cx31_video_overlay_20261108.py` | Mocap, raw and HiCal skeletons drawn on the real video (stages kp, fk, reg, render). |
| `hical.figures.visual_example` | `correction/cx29_fig_visual_20261108.py` | Appendix Figs. A1 and A2 (example participant: skeletons, joint angles). |

## Drivers

| Module | Research-stage file | Purpose |
|---|---|---|
| `hical.pipelines.extra_experiments` | `correction/exp_runner_20261107.py` | Resumable queue runner for the per-DOF, inverse-dynamics, tuned Seq2Seq and video-overlay runs. |
| `hical.pipelines.sumedipose_3cam` | `correction/run_sumedi_3cam_20261105.py` | Driver: 3-camera SUMediPose configuration (download C1, detection, IK, evaluation). |
| `hical.pipelines.sumedipose_full` | `correction/run_sumedi_full_20261104.py` | Driver: full SUMediPose set from triangulation to tables. |
| `hical.pipelines.synthpose_full` | `correction/run_synth_full_20261105.py` | Driver: SynthPose marker source on all SUMediPose participants. |

## Added for the release

| Module | Purpose |
|---|---|
| `hical.paths` | Dataset, tool and output locations (environment variables, `configs/paths.json`, defaults). |
| `hical.analyses.reference_ranges` | Share of degrees of freedom within the McGinley et al. (2009) reference ranges (Discussion). |
| `hical.pipelines.reproduce` | Runs every step of the paper in order (`python -m hical.pipelines.reproduce [first] [last] [--dry-run]`). |
| `hical.figures.make_paper` | Draws the data figures of the CMPB manuscript (Figures 2-6, Supplementary Figure S1) under the manuscript file names. |
