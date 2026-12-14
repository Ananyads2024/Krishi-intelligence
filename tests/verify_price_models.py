from __future__ import annotations

import json
import pickle
import sys
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
API_BASE = "http://127.0.0.1:8000"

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

EXPECTED_MAPES = {
    'tomato':    8.18,
    'onion':     13.77,
    'potato':    12.03,
    'wheat':     1.12,
    'rice':      4.85,
    'maize':     4.80,
    'chilli':    14.58,
    'cotton':    1.79,
    'groundnut': 4.90,
}

REQUIRED_FIELDS = [
    "crop",
    "model",
    "data_as_of",
    "forecast_start_date",
    "last_observed_price_rs",
    "forecast",
    "actual_next_7_days_rs",
    "persistence_forecast_rs",
    "window_mape_model_pct",
    "window_mape_persistence_pct",
    "typical_error_pct_by_day",
    "test_mape_model_pct",
    "test_mape_persistence_pct",
    "test_mape_arima_pct",
    "test_directional_accuracy_pct",
    "arima_note",
    "disclaimer",
]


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


def verify_offline_mapes() -> bool:
    print("=" * 70)
    print("PART 1: OFFLINE EVALUATION OF HELD-OUT TEST MAPES (180 WINDOWS)")
    print("=" * 70)
    print(f"{'Crop':<12} {'Expected':<12} {'Computed':<12} {'Difference':<14} {'Status':<8}")
    print("-" * 70)

    all_passed = True

    for crop in SUPPORTED_COMMODITIES:
        ckpt_path = ROOT_DIR / "models" / "lstm" / "checkpoints" / f"{crop}_lstm_residual.pth"
        scaler_path = ROOT_DIR / "data" / "processed" / "lstm" / "scalers" / f"{crop}_scaler.pkl"
        x_path = ROOT_DIR / "data" / "processed" / "lstm" / f"{crop}_X_test.npy"
        y_path = ROOT_DIR / "data" / "processed" / "lstm" / f"{crop}_y_test.npy"

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = ResidualLSTM()
        m.load_state_dict(ckpt["state_dict"], strict=True)
        m.eval()

        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

        X_test = np.load(x_path)
        y_test = np.load(y_path)

        with torch.no_grad():
            preds_scaled = m(torch.tensor(X_test, dtype=torch.float32)).numpy()

        preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(-1, 7)
        actuals = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1, 7)

        computed_mape = float(np.mean(np.abs((actuals - preds) / actuals)) * 100)
        expected_mape = EXPECTED_MAPES[crop]
        diff = abs(computed_mape - expected_mape)

        status = "PASS" if diff <= 0.05 else "FAIL"
        if status != "PASS":
            all_passed = False

        print(f"{crop:<12} {expected_mape:<12.2f} {computed_mape:<12.4f} {diff:<14.4f} {status:<8}")

    print("-" * 70)
    return all_passed


def verify_api_endpoints() -> bool:
    print("\n" + "=" * 70)
    print("PART 2: API ENDPOINT VERIFICATION (GET /api/v1/price/forecast/{crop})")
    print("=" * 70)

    all_passed = True

    # Check 9 supported crops
    for crop in SUPPORTED_COMMODITIES:
        url = f"{API_BASE}/api/v1/price/forecast/{crop}"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    print(f"FAILED: {crop} returned HTTP {resp.status}")
                    all_passed = False
                    continue
                data = json.loads(resp.read().decode("utf-8"))

            # Check required fields
            missing = [f for f in REQUIRED_FIELDS if f not in data]
            if missing:
                print(f"FAILED: {crop} response missing fields: {missing}")
                all_passed = False
                continue

            # Check forecast structure
            forecast = data.get("forecast", [])
            if len(forecast) != 7:
                print(f"FAILED: {crop} forecast length is {len(forecast)}, expected 7")
                all_passed = False
                continue

            # Check actuals and typical error lengths
            if len(data.get("actual_next_7_days_rs", [])) != 7:
                print(f"FAILED: {crop} actual_next_7_days_rs length != 7")
                all_passed = False
                continue

            if len(data.get("typical_error_pct_by_day", [])) != 7:
                print(f"FAILED: {crop} typical_error_pct_by_day length != 7")
                all_passed = False
                continue

            if data.get("model") != "residual_lstm" or data.get("data_as_of") != "2026-04-20":
                print(f"FAILED: {crop} model or data_as_of metadata mismatch")
                all_passed = False
                continue

            print(f"PASS: {crop:<12} -> 7-day forecast valid, all {len(REQUIRED_FIELDS)} fields verified")

        except Exception as e:
            print(f"FAILED: {crop} request raised exception: {e}")
            all_passed = False

    # Check sugarcane -> HTTP 400 with exact message
    sugar_url = f"{API_BASE}/api/v1/price/forecast/sugarcane"
    try:
        req = urllib.request.Request(sugar_url, method="GET")
        urllib.request.urlopen(req, timeout=10)
        print("FAILED: sugarcane did not return HTTP 400")
        all_passed = False
    except urllib.error.HTTPError as he:
        if he.code == 400:
            body = json.loads(he.read().decode("utf-8"))
            detail = body.get("detail", "")
            if detail == "sugarcane: insufficient price history for a reliable forecast":
                print("PASS: sugarcane    -> HTTP 400 with expected error message")
            else:
                print(f"FAILED: sugarcane error message mismatch: '{detail}'")
                all_passed = False
        else:
            print(f"FAILED: sugarcane returned HTTP {he.code}, expected 400")
            all_passed = False
    except Exception as e:
        print(f"FAILED: sugarcane raised unexpected exception: {e}")
        all_passed = False

    # Check unknown crop -> HTTP 404
    unknown_url = f"{API_BASE}/api/v1/price/forecast/unknown_commodity"
    try:
        req = urllib.request.Request(unknown_url, method="GET")
        urllib.request.urlopen(req, timeout=10)
        print("FAILED: unknown crop did not return HTTP 404")
        all_passed = False
    except urllib.error.HTTPError as he:
        if he.code == 404:
            print("PASS: unknown_crop -> HTTP 404 as expected")
        else:
            print(f"FAILED: unknown crop returned HTTP {he.code}, expected 404")
            all_passed = False
    except Exception as e:
        print(f"FAILED: unknown crop raised unexpected exception: {e}")
        all_passed = False

    return all_passed


def main():
    p1_ok = verify_offline_mapes()
    p2_ok = verify_api_endpoints()

    print("=" * 70)
    if p1_ok and p2_ok:
        print("PRICE VERIFICATION COMPLETE")
        sys.exit(0)
    else:
        print("PRICE VERIFICATION FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
