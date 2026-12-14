from __future__ import annotations

import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Path definitions
ROOT_DIR = Path(__file__).resolve().parent.parent
AGMARKNET_DIR = ROOT_DIR / "data" / "raw" / "agmarknet"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "lstm"
SCALER_PATH = OUTPUT_DIR / "scalers" / "tomato_scaler.pkl"
Y_TEST_PATH = OUTPUT_DIR / "tomato_y_test.npy"
TEST_DATES_PATH = OUTPUT_DIR / "tomato_test_dates.npy"

COMMODITY_MAP = {
    'tomato': 'tomato',
    'onion': 'onion',
    'potato': 'potato',
    'wheat atta': 'wheat',
    'wheat': 'wheat',
    'rice': 'rice',
    'maize': 'maize',
    'dry chillies': 'chilli',
    'green chilli': 'chilli',
    'cotton': 'cotton',
    'sugarcane': 'sugarcane',
    'groundnut': 'groundnut'
}


def load_tomato_daily_series() -> pd.DataFrame:
    # 1. Load Agmarknet Data
    single_file = AGMARKNET_DIR / "agmarknet_raw.csv"
    if single_file.exists():
        df = pd.read_csv(single_file)
    else:
        csv_files = [f for f in AGMARKNET_DIR.glob("*.csv") if f.name != "agmarknet_raw.csv"]
        if not csv_files:
            print("No CSV files found in", AGMARKNET_DIR)
            sys.exit(1)
        df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    # Column cleaning
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if 'arrival_date' in df.columns and 'date' not in df.columns:
        df.rename(columns={'arrival_date': 'date'}, inplace=True)

    # Datetime parse
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).copy()

    # Numeric prices
    for col in ['min_price', 'max_price', 'modal_price']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['min_price', 'max_price', 'modal_price']).copy()

    # Clean commodity strings
    if 'commodity' in df.columns:
        df['commodity'] = df['commodity'].astype(str).str.lower().str.strip()

    # 2. Filter to tomato
    df['commodity_clean'] = df['commodity'].map(COMMODITY_MAP)
    df = df[df['commodity_clean'] == 'tomato'].copy()

    # Outlier filter
    median_price = df['modal_price'].median()
    lower_bound = 0.2 * median_price
    upper_bound = 5.0 * median_price
    mask = (df['modal_price'] >= lower_bound) & (df['modal_price'] <= upper_bound)
    df = df[mask].copy()

    # 3. Handle duplicates & missing prices
    df = df.drop_duplicates(subset=['commodity_clean', 'market', 'date'], keep='first').copy()
    df = df.sort_values(by='date').reset_index(drop=True)
    df['modal_price'] = df['modal_price'].ffill().bfill()

    # 4. National daily MEDIAN modal price
    daily = df.groupby('date')['modal_price'].median().reset_index()
    daily.rename(columns={'modal_price': 'avg_modal_price'}, inplace=True)
    daily = daily.sort_values('date').reset_index(drop=True)

    return daily


def check_date_alignment():
    print("=" * 70)
    print("STEP 0: DATE ALIGNMENT VERIFICATION FOR TOMATO")
    print("=" * 70)

    daily = load_tomato_daily_series()
    last_7_daily = daily.iloc[-7:].copy().reset_index(drop=True)

    # Load y_test and scaler
    y_test = np.load(Y_TEST_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # Inverse transform y_test[-1]
    y_test_last = y_test[-1]  # shape (7,)
    y_test_inv = scaler.inverse_transform(y_test_last.reshape(-1, 1)).flatten()

    # Load test_dates
    test_dates = np.load(TEST_DATES_PATH, allow_pickle=True)

    print("\nComparison of Last 7 Days (National Daily Median vs inverse_transform(y_test[-1])):")
    print("-" * 70)
    print(f"{'Index':<6} {'Date':<12} {'Raw Median (Rs)':<18} {'y_test[-1] Inv (Rs)':<22} {'Abs Diff (Rs)':<12}")
    print("-" * 70)

    max_diff = 0.0
    for idx in range(7):
        date_str = last_7_daily.loc[idx, 'date'].strftime('%Y-%m-%d')
        raw_price = float(last_7_daily.loc[idx, 'avg_modal_price'])
        inv_price = float(y_test_inv[idx])
        diff = abs(raw_price - inv_price)
        max_diff = max(max_diff, diff)
        print(f"{idx+1:<6} {date_str:<12} {raw_price:<18.2f} {inv_price:<22.2f} {diff:<12.4f}")

    print("-" * 70)
    print(f"Maximum absolute difference: {max_diff:.4f} Rs")

    print("\nLast 3 values of tomato_test_dates.npy:")
    for idx, td in enumerate(test_dates[-3:], start=len(test_dates)-2):
        td_str = pd.to_datetime(td).strftime('%Y-%m-%d')
        print(f"  Window {idx}: {td_str}")

    print("\nTarget date of last window (test_dates[-1]):", pd.to_datetime(test_dates[-1]).strftime('%Y-%m-%d'))
    print("Date of Day 1 in last 7 raw daily days:", last_7_daily.loc[0, 'date'].strftime('%Y-%m-%d'))

    if max_diff > 1.0:
        print("\n[ERROR] Prices do NOT agree within Rs 1.00! STOPPING.")
        sys.exit(1)

    # Verify that test_dates[-1] is indeed the first date of the 7-day target
    first_target_date = last_7_daily.loc[0, 'date'].strftime('%Y-%m-%d')
    test_date_last = pd.to_datetime(test_dates[-1]).strftime('%Y-%m-%d')
    if first_target_date != test_date_last:
        print(f"\n[ERROR] Date mismatch: test_dates[-1] is {test_date_last} but first target date is {first_target_date}!")
        sys.exit(1)

    print("\nSUCCESS: All 7 values agree within Rs 1, and test_dates[-1] equals Day 1 of target window.")
    print("=" * 70)


if __name__ == "__main__":
    check_date_alignment()
