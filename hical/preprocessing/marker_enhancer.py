# Part of the HiCal code release. Research-stage name: marker_enhancer_torch.py (see docs/MODULE_MAP.md).
"""PyTorch port of the OpenCap Keras LSTM marker enhancer (v0.1-v0.3).

Loads ``model.json`` + ``weights.h5`` from opencap-core MarkerAugmenter/LSTM/<version>
without TensorFlow. Keras LSTM gate order (i, f, c, o) matches PyTorch (i, f, g, o);
Keras kernels are (in, 4h) and are transposed. Pre/post-processing follows
opencap-core ``utilsAugmenter.augmentTRC`` (root-centring at midHip, height
normalisation, height/weight features, train mean/std standardisation).
"""

from __future__ import annotations

import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

OPENCAP_ROOT = Path(rf"{_hp.OPENCAP_CORE}")
ENHANCER_DIR = OPENCAP_ROOT / "MarkerAugmenter" / "LSTM"

LOWER_V3 = (["Neck", "RShoulder", "LShoulder", "RHip", "LHip", "RKnee", "LKnee", "RAnkle", "LAnkle",
             "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe"],
            ['r.ASIS_study', 'L.ASIS_study', 'r.PSIS_study', 'L.PSIS_study', 'r_knee_study', 'r_mknee_study',
             'r_ankle_study', 'r_mankle_study', 'r_toe_study', 'r_5meta_study', 'r_calc_study', 'L_knee_study',
             'L_mknee_study', 'L_ankle_study', 'L_mankle_study', 'L_toe_study', 'L_calc_study', 'L_5meta_study',
             'r_shoulder_study', 'L_shoulder_study', 'C7_study', 'r_thigh1_study', 'r_thigh2_study',
             'r_thigh3_study', 'L_thigh1_study', 'L_thigh2_study', 'L_thigh3_study', 'r_sh1_study',
             'r_sh2_study', 'r_sh3_study', 'L_sh1_study', 'L_sh2_study', 'L_sh3_study', 'RHJC_study',
             'LHJC_study'])
UPPER_V3 = (["Neck", "RShoulder", "LShoulder", "RElbow", "LElbow", "RWrist", "LWrist"],
            ["r_lelbow_study", "r_melbow_study", "r_lwrist_study", "r_mwrist_study",
             "L_lelbow_study", "L_melbow_study", "L_lwrist_study", "L_mwrist_study"])

LOWER_V1 = (LOWER_V3[0],
            ["C7_study", "r_shoulder_study", "L_shoulder_study", "r.ASIS_study", "L.ASIS_study", "r.PSIS_study",
             "L.PSIS_study", "r_knee_study", "L_knee_study", "r_mknee_study", "L_mknee_study", "r_ankle_study",
             "L_ankle_study", "r_mankle_study", "L_mankle_study", "r_calc_study", "L_calc_study", "r_toe_study",
             "L_toe_study", "r_5meta_study", "L_5meta_study", "r_thigh1_study", "r_thigh2_study",
             "r_thigh3_study", "L_thigh1_study", "L_thigh2_study", "L_thigh3_study", "r_sh1_study",
             "r_sh2_study", "r_sh3_study", "L_sh1_study", "L_sh2_study", "L_sh3_study", "RHJC_study",
             "LHJC_study"])
UPPER_V1 = (UPPER_V3[0],
            ["r_lelbow_study", "L_lelbow_study", "r_melbow_study", "L_melbow_study", "r_lwrist_study",
             "L_lwrist_study", "r_mwrist_study", "L_mwrist_study"])


class KerasLSTMStack(nn.Module):
    def __init__(self, model_dir: Path):
        super().__init__()
        cfg = json.loads((model_dir / "model.json").read_text())
        layers = [l for l in cfg["config"]["layers"] if l["class_name"] in ("LSTM", "TimeDistributed")]
        self.lstms = nn.ModuleList()
        with h5py.File(model_dir / "weights.h5", "r") as h5:
            groups = h5["model_weights"] if "model_weights" in h5 else h5
            names = [n.decode() if isinstance(n, bytes) else n for n in groups.attrs["layer_names"]]
            params = []
            for name in names:
                g = groups[name]
                wn = [w.decode() if isinstance(w, bytes) else w for w in g.attrs["weight_names"]]
                if wn:
                    params.append((name, [np.asarray(g[w]) for w in wn]))
        lstm_params = [p for n, p in params if len(p) == 3]
        dense_params = [p for n, p in params if len(p) == 2][-1]
        for kernel, recurrent, bias in lstm_params:
            hidden = recurrent.shape[0]
            layer = nn.LSTM(kernel.shape[0], hidden, batch_first=True)
            with torch.no_grad():
                layer.weight_ih_l0.copy_(torch.from_numpy(kernel.T))
                layer.weight_hh_l0.copy_(torch.from_numpy(recurrent.T))
                layer.bias_ih_l0.copy_(torch.from_numpy(bias))
                layer.bias_hh_l0.zero_()
            self.lstms.append(layer)
        w, b = dense_params
        self.head = nn.Linear(w.shape[0], w.shape[1])
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(w.T))
            self.head.bias.copy_(torch.from_numpy(b))
        assert len(self.lstms) == sum(l["class_name"] == "LSTM" for l in layers)

    def forward(self, x):
        for layer in self.lstms:
            x, _ = layer(x)
        return self.head(x)


class MarkerEnhancer:
    """Run lower+upper enhancers on (T, K, 3) keypoints in metres, keyed by name."""

    def __init__(self, version: str = "v0.3", device: str = "cpu"):
        self.version = version
        self.device = device
        self.parts = []
        lists = (("lower", LOWER_V3), ("upper", UPPER_V3)) if version == "v0.3" else (("lower", LOWER_V1), ("upper", UPPER_V1))
        for suffix, (features, responses) in lists:
            d = ENHANCER_DIR / f"{version}_{suffix}"
            model = KerasLSTMStack(d).double().to(device).eval()
            mean = np.load(d / "mean.npy", allow_pickle=True) if (d / "mean.npy").exists() else 0.0
            std = np.load(d / "std.npy", allow_pickle=True) if (d / "std.npy").exists() else 1.0
            ref = json.loads((d / "metadata.json").read_text())["reference_marker"]
            self.parts.append((features, responses, model, mean, std, ref))

    @torch.no_grad()
    def __call__(self, keypoints: dict[str, np.ndarray], height_m: float, mass_kg: float) -> dict[str, np.ndarray]:
        out = {}
        for features, responses, model, mean, std, ref in self.parts:
            root = keypoints[ref]
            x = np.concatenate([(keypoints[f] - root) / height_m for f in features], axis=1)
            x = np.concatenate([x, np.full((len(x), 1), height_m), np.full((len(x), 1), mass_kg)], axis=1)
            x = (x - mean) / std
            y = model(torch.from_numpy(x[None]).to(self.device)).cpu().numpy()[0] * height_m
            for i, name in enumerate(responses):
                out[name] = y[:, 3 * i:3 * i + 3] + root
        return out
