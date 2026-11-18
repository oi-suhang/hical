# Part of the HiCal code release. Research-stage name: sumedi_detect_20261018.py (see docs/MODULE_MAP.md).
"""SUMediPose 2D keypoints (Halpe26: COCO-17 + feet + neck/hip-mid/head) for the plan-A zips, read directly from the zips.
rtmlib BodyWithFeet 'balanced' (YOLOX-m + RTMPose-m halpe26, locally cached ONNX), CUDA. Largest person per frame.
Output: outputs/sumedi/kp/C{c}S{s}A{a}D{d}.npz with frame (image index), kp (N x 26 x 2), score (N x 26), box (N x 4)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import os
# onnxruntime 1.16 needs CUDA 11.8 + cuDNN 8: borrow the DLLs shipped with the mmpose env's torch (cu118, cudnn64_8)
_DLL = rf"{_hp.CUDA_DLL_DIR}"
if _DLL:   # folder with the cuDNN/CUDA DLLs that onnxruntime-gpu needs on Windows (configs/paths.json: CUDA_DLL_DIR)
    os.add_dll_directory(_DLL); os.environ["PATH"] = _DLL + ";" + os.environ["PATH"]
import cv2
import numpy as np

OUT = Path(f"{_hp.OUT}/sumedi/kp")


def main():
    from rtmlib import BodyWithFeet
    OUT.mkdir(parents=True, exist_ok=True)
    model = BodyWithFeet(mode="balanced", backend="onnxruntime", device="cuda")
    zips = sorted(Path(f"{_hp.SUMEDI}/frames").glob("C*/S*/*.zip"))
    t0 = time.time(); done = 0
    for zp in zips:
        out = OUT / (zp.stem + ".npz")
        if out.exists():
            continue
        z = zipfile.ZipFile(zp); names = sorted((n for n in z.namelist() if n.lower().endswith(".jpg")), key=lambda n: int(re.search(r"_(\d+)\.jpg", n).group(1)))
        F, K, S, B = [], [], [], []
        for n in names:
            im = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            kp, sc = model(im)
            if kp is None or len(kp) == 0:
                K.append(np.full((26, 2), np.nan)); S.append(np.zeros(26)); B.append(np.full(4, np.nan))
            else:
                ext = [(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min()) for k in kp]; j = int(np.argmax(ext))
                K.append(kp[j]); S.append(sc[j]); B.append(np.r_[kp[j].min(0), kp[j].max(0)])
            F.append(int(re.search(r"_(\d+)\.jpg", n).group(1)))
        np.savez_compressed(out, frame=np.array(F), kp=np.array(K, np.float32), score=np.array(S, np.float32), box=np.array(B, np.float32))
        done += len(F)
        print(f"{zp.stem}: {len(F)} frames, {done / (time.time() - t0):.1f} fps overall", flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
