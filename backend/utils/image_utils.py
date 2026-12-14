from __future__ import annotations

import base64
import cv2
import numpy as np
import torch

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_and_preprocess(b64_string: str) -> tuple[torch.Tensor, np.ndarray]:
    """
    Decode upload with cv2.imdecode, convert BGR to RGB with cv2.cvtColor,
    then resize with cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR).
    Normalize as (pixel/255 - mean)/std with mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225).
    Return tensor of shape (1, 3, 224, 224) and resized 224x224 RGB float array in [0, 1] for Grad-CAM.
    """
    img_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image from base64 string")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

    # float in [0, 1] for Grad-CAM overlay
    rgb_float = img_resized.astype(np.float32) / 255.0

    # Normalization: (pixel/255 - mean) / std
    normalized = (rgb_float - _MEAN) / _STD

    # Convert to PyTorch tensor: (H, W, C) -> (C, H, W) -> (1, C, H, W)
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).contiguous().float()

    return tensor, rgb_float
