from __future__ import annotations

from pathlib import Path
import timm
import torch
import torch.nn as nn
from backend.config import CNN_CHECKPOINT_PATH

_model = None
_labels = None
_val_acc = None
_num_classes = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    """
    Build model with timm.create_model('efficientnet_b3', pretrained=False, num_classes=38),
    replace classifier with nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model.classifier.in_features, 38)),
    and load models/cnn/checkpoints/best_model.pth with torch.load(map_location='cpu', weights_only=False).

    Raises clear exception at startup if checkpoint file is missing or invalid.
    No stub fallback.
    """
    global _model, _labels, _val_acc, _num_classes
    if _model is not None:
        return _model, _labels

    checkpoint_path = Path(CNN_CHECKPOINT_PATH)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"CNN checkpoint file not found at '{checkpoint_path}'. "
            "Server cannot start with a fake model (stub mode removed). "
            "Please place the trained best_model.pth checkpoint at this location."
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load CNN checkpoint from '{checkpoint_path}': {e}") from e

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")

    required_keys = ["model_state_dict", "idx_to_class"]
    missing = [k for k in required_keys if k not in checkpoint]
    if missing:
        raise KeyError(f"Checkpoint missing required keys {missing} in '{checkpoint_path}'")

    _num_classes = checkpoint.get("num_classes", 38)
    _val_acc = checkpoint.get("val_acc", None)

    # Build architecture
    m = timm.create_model("efficientnet_b3", pretrained=False, num_classes=_num_classes)
    in_features = m.classifier.in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, _num_classes),
    )

    # Load model state dict with strict=True
    m.load_state_dict(checkpoint["model_state_dict"], strict=True)
    m.to(_device)
    m.eval()

    # Extract class names ordered by integer index
    raw_idx_to_class = checkpoint["idx_to_class"]
    _labels = [
        raw_idx_to_class.get(str(i), raw_idx_to_class.get(i))
        for i in range(_num_classes)
    ]

    _model = m
    return _model, _labels


def is_model_loaded() -> bool:
    return _model is not None


def get_checkpoint_val_acc() -> float | None:
    return _val_acc


def get_num_classes() -> int | None:
    return _num_classes


def get_device() -> torch.device:
    return _device
