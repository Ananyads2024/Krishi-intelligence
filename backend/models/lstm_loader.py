from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from backend.config import BASE_DIR

SUPPORTED_COMMODITIES = [
    "tomato",
    "onion",
    "potato",
    "wheat",
    "rice",
    "maize",
    "chilli",
    "cotton",
    "groundnut",
]

CHECKPOINTS_DIR = BASE_DIR / "models" / "lstm" / "checkpoints"
PROCESSED_DIR   = BASE_DIR / "data" / "processed" / "lstm"
SCALER_DIR      = PROCESSED_DIR / "scalers"


# Architecture reproduced EXACTLY as specified
class PriceLSTM(nn.Module):
    def __init__(self, n_features: int = 6, hidden: int = 128, layers: int = 2, dropout: float = 0.2, horizon: int = 7):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class ResidualLSTM(PriceLSTM):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = x[:, -1, 0:1]
        return last + super().forward(x)


_models: dict[str, ResidualLSTM] = {}
_scalers: dict[str, object] = {}
_X_test: dict[str, np.ndarray] = {}
_y_test: dict[str, np.ndarray] = {}
_test_dates: dict[str, np.ndarray] = {}
_typical_errors_by_day: dict[str, list[float]] = {}


def load_price_models():
    """
    Load all 9 residual models and their scalers and test arrays at startup.
    Refuse to start with a clear error if any checkpoint, scaler or array is missing or fails to load.
    No stub or fake forecasts anywhere.
    """
    global _models, _scalers, _X_test, _y_test, _test_dates, _typical_errors_by_day
    if len(_models) == len(SUPPORTED_COMMODITIES):
        return

    for crop in SUPPORTED_COMMODITIES:
        ckpt_path   = CHECKPOINTS_DIR / f"{crop}_lstm_residual.pth"
        scaler_path = SCALER_DIR / f"{crop}_scaler.pkl"
        x_test_path = PROCESSED_DIR / f"{crop}_X_test.npy"
        y_test_path = PROCESSED_DIR / f"{crop}_y_test.npy"
        dates_path  = PROCESSED_DIR / f"{crop}_test_dates.npy"

        for p in [ckpt_path, scaler_path, x_test_path, y_test_path, dates_path]:
            if not p.is_file():
                raise FileNotFoundError(
                    f"Required price artifact missing for crop '{crop}': {p}. "
                    "Server cannot start with missing price artifacts."
                )

        # Load scaler
        try:
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to load scaler from '{scaler_path}': {e}") from e

        # Load arrays
        try:
            X_test     = np.load(x_test_path)
            y_test     = np.load(y_test_path)
            test_dates = np.load(dates_path, allow_pickle=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load test arrays for '{crop}': {e}") from e

        # Load checkpoint and build model
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            config = ckpt.get("config", {})
            n_features = config.get("n_features", 6)
            hidden     = config.get("hidden", 128)
            layers     = config.get("layers", 2)
            dropout    = config.get("dropout", 0.2)
            horizon    = config.get("horizon", 7)

            m = ResidualLSTM(
                n_features = n_features,
                hidden     = hidden,
                layers     = layers,
                dropout    = dropout,
                horizon    = horizon
            )
            m.load_state_dict(ckpt["state_dict"], strict=True)
            m.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load residual LSTM checkpoint from '{ckpt_path}': {e}") from e

        # Precompute typical_error_pct_by_day across all 180 held-out test windows
        with torch.no_grad():
            preds_scaled = m(torch.tensor(X_test, dtype=torch.float32)).numpy()
        preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(-1, 7)
        actuals = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1, 7)
        errors_by_day = [
            round(float(np.mean(np.abs((actuals[:, h] - preds[:, h]) / actuals[:, h])) * 100), 2)
            for h in range(7)
        ]

        _models[crop]                = m
        _scalers[crop]               = scaler
        _X_test[crop]                = X_test
        _y_test[crop]                = y_test
        _test_dates[crop]            = test_dates
        _typical_errors_by_day[crop] = errors_by_day


def get_price_models_count() -> int:
    return len(_models)


def is_price_loaded() -> bool:
    return len(_models) == len(SUPPORTED_COMMODITIES)


def get_crop_data(crop: str) -> dict | None:
    crop = crop.lower().strip()
    if crop not in _models:
        return None
    return {
        "model":                    _models[crop],
        "scaler":                   _scalers[crop],
        "X_test":                   _X_test[crop],
        "y_test":                   _y_test[crop],
        "test_dates":               _test_dates[crop],
        "typical_error_pct_by_day": _typical_errors_by_day[crop],
    }
