# Third-party software and data

The code in this repository is released under the MIT licence (see `LICENSE`). It does not include third-party code, model
weights or data; those are obtained separately and remain under their own terms.

| Item | Used for | Licence / terms | Included here? |
|---|---|---|---|
| [opencap-core](https://github.com/stanfordnmbl/opencap-core) | OpenSim setups and models, marker-enhancer LSTM weights (v0.1, v0.3) | Apache License 2.0 | No. Clone it and set `OPENCAP_CORE`. `hical/preprocessing/marker_enhancer.py` re-implements the enhancer network in PyTorch and loads the original weights from that clone. |
| [OpenSim 4.5](https://simtk.org/projects/opensim) | Scaling, inverse kinematics and dynamics, bone geometry | Apache License 2.0 | No. Install it and set `OPENSIM` (the Python bindings in `sdk/Python` are used). |
| [rtmlib](https://github.com/Tau-J/rtmlib) / RTMPose | 2-D keypoints on SUMediPose | Apache License 2.0 | No (pip package; models are downloaded by rtmlib). |
| [SynthPose](https://huggingface.co/stanfordmimi/synthpose-vitpose-huge-hf) | Alternative marker source (Supplementary Note 2) | See the model card | No. Download it and set `SYNTHPOSE_MODEL`. |
| [MethComp](https://cran.r-project.org/src/contrib/Archive/MethComp/) 1.30.0 (R) | Reference results for the Python re-implementations of BA.est, DA.reg and AltReg | GPL-2 | No. `references/methcomp/` holds only our R scripts that call it. |
| OpenCap LabValidation dataset (Uhlrich et al., PLoS Comput Biol 2023) | Videos, keypoints, motion capture | See the dataset page on SimTK | No. Set `OPENCAP`. |
| SUMediPose (Harvard Dataverse, doi:10.7910/DVN/GRRROM) | Videos, motion capture, calibration | CC BY-NC-SA 4.0 | No. Set `SUMEDI` and `SUMEDI_META`. |
