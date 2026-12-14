from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import torch

from backend.models.lstm_loader import (
    SUPPORTED_COMMODITIES,
    get_crop_data,
)

router = APIRouter(prefix="/api/v1/price", tags=["price"])

# Held-out results from the Colab evaluation (constants from offline evaluation)
# crop: (model MAPE, persistence MAPE, ARIMA MAPE, directional accuracy) in percent
COLAB_EVALUATION_METRICS = {
    'tomato':    (8.18,  7.33,  7.81,  51.1),
    'onion':     (13.77, 13.32, 11.42, 42.8),
    'potato':    (12.03, 12.09, 11.50, 43.9),
    'wheat':     (1.12,  1.10,  1.19,  52.8),
    'rice':      (4.85,  4.61,  3.67,  47.2),
    'maize':     (4.80,  4.80,  4.49,  60.6),
    'chilli':    (14.58, 14.29, 15.45, 48.3),
    'cotton':    (1.79,  1.87,  1.66,  57.8),
    'groundnut': (4.90,  4.86,  3.74,  49.4),
}


class ForecastItem(BaseModel):
    day_offset:         int
    predicted_price_rs: float


class ForecastResponse(BaseModel):
    crop:                          str
    model:                         str
    data_as_of:                    str
    forecast_start_date:           str
    last_observed_price_rs:        float
    forecast:                      list[ForecastItem]
    actual_next_7_days_rs:         list[float]
    persistence_forecast_rs:       list[float]
    window_mape_model_pct:         float
    window_mape_persistence_pct:   float
    typical_error_pct_by_day:      list[float]
    test_mape_model_pct:           float
    test_mape_persistence_pct:     float
    test_mape_arima_pct:           float
    test_directional_accuracy_pct: float
    arima_note:                    str
    disclaimer:                    str


@router.get("/forecast/{crop}", response_model=ForecastResponse)
async def get_price_forecast(crop: str):
    crop_lower = crop.lower().strip()

    if crop_lower == "sugarcane":
        raise HTTPException(
            status_code=400,
            detail="sugarcane: insufficient price history for a reliable forecast"
        )

    if crop_lower not in SUPPORTED_COMMODITIES:
        raise HTTPException(
            status_code=404,
            detail=f"Crop '{crop}' not found. Supported crops: {', '.join(SUPPORTED_COMMODITIES)}"
        )

    data = get_crop_data(crop_lower)
    if data is None:
        raise HTTPException(
            status_code=500,
            detail=f"Price model for '{crop}' not loaded"
        )

    model                    = data["model"]
    scaler                   = data["scaler"]
    X_test                   = data["X_test"]
    y_test                   = data["y_test"]
    test_dates               = data["test_dates"]
    typical_error_pct_by_day = data["typical_error_pct_by_day"]

    # Last window (index -1)
    x_last    = X_test[-1]      # shape (30, 6)
    y_last    = y_test[-1]      # shape (7,)
    last_date = test_dates[-1]

    # forecast_start_date (test_dates[-1] as an ISO date string)
    forecast_start_date = pd.to_datetime(last_date).strftime('%Y-%m-%d')

    # last_observed_price_rs: inverse of X_test[-1, -1, 0]
    last_scaled_val = x_last[-1, 0]
    last_observed_price_rs = float(scaler.inverse_transform(np.array([[last_scaled_val]]))[0, 0])
    last_observed_price_rs = round(last_observed_price_rs, 2)

    # Model prediction on X_test[-1]
    with torch.no_grad():
        x_tensor = torch.tensor(x_last[np.newaxis, :, :], dtype=torch.float32)
        pred_scaled = model(x_tensor).numpy()[0]   # shape (7,)

    pred_prices   = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    actual_prices = scaler.inverse_transform(y_last.reshape(-1, 1)).flatten()

    forecast = [
        ForecastItem(
            day_offset         = h + 1,
            predicted_price_rs = round(float(pred_prices[h]), 2)
        )
        for h in range(7)
    ]

    actual_next_7_days_rs   = [round(float(p), 2) for p in actual_prices]
    persistence_forecast_rs = [last_observed_price_rs] * 7

    # MAPE for this one window against actual_next_7_days_rs
    actual_arr  = np.array(actual_prices, dtype=np.float64)
    pred_arr    = np.array(pred_prices, dtype=np.float64)
    persist_arr = np.full_like(actual_arr, last_observed_price_rs)

    window_mape_model_pct = round(
        float(np.mean(np.abs((actual_arr - pred_arr) / actual_arr)) * 100), 2
    )
    window_mape_persistence_pct = round(
        float(np.mean(np.abs((actual_arr - persist_arr) / actual_arr)) * 100), 2
    )

    # Colab evaluation constants
    m_mape, p_mape, a_mape, dir_acc = COLAB_EVALUATION_METRICS[crop_lower]

    return ForecastResponse(
        crop                          = crop_lower,
        model                         = "residual_lstm",
        data_as_of                    = "2026-04-20",
        forecast_start_date           = forecast_start_date,
        last_observed_price_rs        = last_observed_price_rs,
        forecast                      = forecast,
        actual_next_7_days_rs         = actual_next_7_days_rs,
        persistence_forecast_rs       = persistence_forecast_rs,
        window_mape_model_pct         = window_mape_model_pct,
        window_mape_persistence_pct   = window_mape_persistence_pct,
        typical_error_pct_by_day      = typical_error_pct_by_day,
        test_mape_model_pct           = m_mape,
        test_mape_persistence_pct     = p_mape,
        test_mape_arima_pct           = a_mape,
        test_directional_accuracy_pct = dir_acc,
        arima_note                    = "ARIMA was evaluated on every 7th held-out window only",
        disclaimer                    = "Indicative only. On held-out data this model does not reliably beat a simple no-change baseline, so do not use it as the only basis for selling decisions.",
    )
