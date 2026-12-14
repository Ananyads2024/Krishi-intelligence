"""
KRISHI-INTELLIGENCE -- Time-Series Data Preprocessing Pipeline
==============================================================
Prepares Agmarknet price data and IMD weather data for LSTM forecasting.
"""

import sys
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# ===========================================================================
# Configuration
# ===========================================================================

AGMARKNET_DIR = Path("data/raw/agmarknet")
IMD_FILE = Path("data/raw/imd/rainfall_district_monthly.csv")
OUTPUT_DIR = Path("data/processed/lstm")
BACKUP_DIR = Path("data/processed/lstm_v1_backup")
SCALER_DIR = OUTPUT_DIR / "scalers"

WINDOW_SIZE = 30
FORECAST_HORIZON = 7
TEST_DAYS = 180
MIN_DAYS_REQUIRED = 500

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

HARVEST_CALENDAR = {
    'tomato': [11, 12, 1, 2],
    'onion': [11, 12, 1, 2, 3],
    'potato': [1, 2, 3],
    'wheat': [3, 4, 5],
    'rice': [10, 11, 12],
    'maize': [9, 10, 11],
    'chilli': [1, 2, 3],
    'cotton': [10, 11, 12],
    'sugarcane': [11, 12, 1, 2, 3],
    'groundnut': [10, 11, 12]
}

FESTIVAL_MONTHS = [4, 9, 10, 11]

# ===========================================================================
# Helpers
# ===========================================================================

def print_header(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# ===========================================================================
# Part 1: Load and Standardize Agmarknet Data
# ===========================================================================

def load_agmarknet() -> pd.DataFrame:
    print_header("Part 1 -- Load and Standardize the Agmarknet Data")
    
    # Check if a single agmarknet_raw.csv exists. If not, combine the individual ones.
    single_file = AGMARKNET_DIR / "agmarknet_raw.csv"
    if single_file.exists():
        print(f"Loading {single_file}...")
        df = pd.read_csv(single_file)
    else:
        csv_files = [f for f in AGMARKNET_DIR.glob("*.csv") if f.name != "agmarknet_raw.csv"]
        print(f"agmarknet_raw.csv not found. Loading and combining {len(csv_files)} individual CSVs...")
        dfs = [pd.read_csv(f) for f in csv_files]
        if not dfs:
            print("No CSV files found in", AGMARKNET_DIR)
            sys.exit(1)
        df = pd.concat(dfs, ignore_index=True)
    
    orig_columns = df.columns.tolist()
    
    # Rename columns to lowercase with underscores
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    
    # Ensure 'arrival_date' is renamed to 'date' for standardisation
    if 'arrival_date' in df.columns and 'date' not in df.columns:
        df.rename(columns={'arrival_date': 'date'}, inplace=True)
        
    new_columns = df.columns.tolist()
    
    print("\nColumn Mapping:")
    for orig, new in zip(orig_columns, new_columns):
        print(f"  {orig:<25} -> {new}")
        
    # Convert date
    print(f"\nOriginal row count: {len(df):,}")
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    nat_count = df['date'].isna().sum()
    print(f"Rows with NaT dates: {nat_count:,}")
    df = df.dropna(subset=['date']).copy()
    
    # Convert prices to numeric
    for col in ['min_price', 'max_price', 'modal_price']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
    non_numeric_prices = df[['min_price', 'max_price', 'modal_price']].isna().any(axis=1).sum()
    print(f"Rows with non-numeric prices dropped: {non_numeric_prices:,}")
    df = df.dropna(subset=['min_price', 'max_price', 'modal_price']).copy()
    
    # Clean commodity strings
    if 'commodity' in df.columns:
        df['commodity'] = df['commodity'].astype(str).str.lower().str.strip()
    
    print(f"Final row count after Part 1 cleaning: {len(df):,}")
    return df


# ===========================================================================
# Part 2: Filter to Target Commodities
# ===========================================================================

def filter_commodities(df: pd.DataFrame) -> pd.DataFrame:
    print_header("Part 2 -- Filter to Target Commodities")
    
    df['commodity_clean'] = df['commodity'].map(COMMODITY_MAP)
    invalid_count = df['commodity_clean'].isna().sum()
    
    df = df.dropna(subset=['commodity_clean']).copy()
    print(f"Dropped {invalid_count:,} rows outside our target commodity list.")
    
    print("\nRow count per target commodity:")
    counts = df['commodity_clean'].value_counts()
    for c, n in counts.items():
        print(f"  {c:<12}: {n:>8,} rows")
        
    return df


# ===========================================================================
# Outlier Filter (Row-Level Price Filtering)
# ===========================================================================

def filter_outliers(df: pd.DataFrame) -> pd.DataFrame:
    print_header("Outlier Filter -- Row-Level Price Filtering")
    filtered_dfs = []
    
    for comm in sorted(df['commodity_clean'].unique()):
        comm_df = df[df['commodity_clean'] == comm]
        rows_before = len(comm_df)
        median_price = comm_df['modal_price'].median()
        lower_bound = 0.2 * median_price
        upper_bound = 5.0 * median_price
        max_before = comm_df['modal_price'].max()
        
        mask = (comm_df['modal_price'] >= lower_bound) & (comm_df['modal_price'] <= upper_bound)
        comm_filtered = comm_df[mask].copy()
        
        rows_after = len(comm_filtered)
        rows_removed = rows_before - rows_after
        pct_removed = (rows_removed / rows_before) * 100 if rows_before > 0 else 0.0
        max_after = comm_filtered['modal_price'].max() if rows_after > 0 else 0.0
        
        print(f"\nCOMMODITY: {comm}")
        print(f"  Rows before:                      {rows_before:,}")
        print(f"  Rows removed:                     {rows_removed:,}")
        print(f"  Percent removed:                  {pct_removed:.2f}%")
        print(f"  Max modal_price before filtering: {max_before:.2f} Rs")
        print(f"  Max modal_price after filtering:  {max_after:.2f} Rs")
        
        if pct_removed > 3.0:
            print(f"  WARNING: {comm} lost {pct_removed:.2f}% of rows (> 3%).")
            
        filtered_dfs.append(comm_filtered)
        
    res_df = pd.concat(filtered_dfs, ignore_index=True)
    return res_df


# ===========================================================================
# Part 3: Handle Missing Prices and Duplicates
# ===========================================================================

def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    print_header("Part 3 -- Handle Missing Prices and Duplicates")
    
    # Drop duplicates
    before_dedup = len(df)
    df = df.drop_duplicates(subset=['commodity_clean', 'market', 'date'], keep='first')
    dups_removed = before_dedup - len(df)
    print(f"Duplicate rows removed: {dups_removed:,}")
    
    # Fill missing prices per commodity using ffill then bfill
    filled_dfs = []
    for comm in df['commodity_clean'].unique():
        comm_df = df[df['commodity_clean'] == comm].copy()
        comm_df = comm_df.sort_values(by='date')
        comm_df['modal_price'] = comm_df['modal_price'].ffill().bfill()
        filled_dfs.append(comm_df)
        
    df = pd.concat(filled_dfs, ignore_index=True)
    
    missing_pct = df.groupby('commodity_clean')['modal_price'].apply(lambda x: x.isna().mean() * 100)
    print("\nMissing modal_price percentage after filling:")
    for c, pct in missing_pct.items():
        print(f"  {c:<12}: {pct:.1f}%")
        
    return df


# ===========================================================================
# Part 4: Compute National Daily Average Price
# ===========================================================================

def compute_national_daily_avg(df: pd.DataFrame) -> pd.DataFrame:
    print_header("Part 4 -- Compute National Daily Average Price Per Commodity")
    
    grouped = df.groupby(['commodity_clean', 'date'])['modal_price'].median().reset_index()
    grouped.rename(columns={'commodity_clean': 'commodity', 'modal_price': 'avg_modal_price'}, inplace=True)
    
    grouped = grouped.sort_values(by=['commodity', 'date']).reset_index(drop=True)
    
    print("National daily median aggregated (output column: avg_modal_price).")
    print("\nDate ranges per commodity:")
    for comm in sorted(grouped['commodity'].unique()):
        c_df = grouped[grouped['commodity'] == comm]
        d_min = c_df['date'].min().strftime('%Y-%m-%d')
        d_max = c_df['date'].max().strftime('%Y-%m-%d')
        print(f"  {comm:<12}: {d_min} to {d_max} ({len(c_df):,} days)")
        
    return grouped


# ===========================================================================
# Part 5: Load and Merge IMD Weather Features
# ===========================================================================

def load_and_merge_weather(price_df: pd.DataFrame) -> pd.DataFrame:
    print_header("Part 5 -- Load and Merge IMD Weather Features")
    
    print(f"Loading {IMD_FILE}...")
    imd = pd.read_csv(IMD_FILE)
    imd.columns = [str(c).strip().lower().replace(" ", "_") for c in imd.columns]
    
    # IMD data is monthly, we construct a date corresponding to the 1st of each month
    imd['date'] = pd.to_datetime(imd[['year', 'month']].assign(day=1))
    
    # Compute national average rainfall per month
    nat_rain = imd.groupby('date')['actual_rainfall_mm'].mean().reset_index()
    nat_rain.rename(columns={'actual_rainfall_mm': 'rainfall'}, inplace=True)
    nat_rain['year_month'] = nat_rain['date'].dt.to_period('M')
    
    # Merge rainfall to daily dates
    price_df['year_month'] = price_df['date'].dt.to_period('M')
    merged = pd.merge(price_df, nat_rain[['year_month', 'rainfall']], on='year_month', how='left')
    merged = merged.drop(columns=['year_month'])
    
    missing_before = merged['rainfall'].isna().sum()
    # Fill remaining missing rainfall (e.g. out of bound months) with ffill then bfill
    merged['rainfall'] = merged['rainfall'].ffill().bfill()
    missing_after = merged['rainfall'].isna().sum()
    
    print(f"Days with missing rainfall before filling: {missing_before:,}")
    print(f"Days with missing rainfall after filling:  {missing_after:,}")
    
    return merged


# ===========================================================================
# Part 6: Engineer Time-Based Features
# ===========================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print_header("Part 6 -- Engineer Time-Based Features")
    
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    
    # Harvest season
    def is_harvest(row):
        return 1 if row['month'] in HARVEST_CALENDAR.get(row['commodity'], []) else 0
    
    df['is_harvest_season'] = df.apply(is_harvest, axis=1)
    
    # Festival season
    df['is_festival_season'] = df['month'].apply(lambda m: 1 if m in FESTIVAL_MONTHS else 0)
    
    # Rainfall z-score (using entire series per instructions)
    r_mean = df['rainfall'].mean()
    r_std = df['rainfall'].std()
    # Avoid division by zero
    if r_std == 0:
        r_std = 1.0
    df['rainfall_zscore'] = (df['rainfall'] - r_mean) / r_std
    
    print("Engineered features added. Sample of 5 rows:")
    cols_to_show = ['date', 'commodity', 'avg_modal_price', 'day_of_week', 'month', 'is_harvest_season', 'is_festival_season', 'rainfall_zscore']
    print(df[cols_to_show].head().to_string(index=False))
    
    return df


# ===========================================================================
# Part 7 & 8: Sliding Windows and Final Summary
# ===========================================================================

def create_sequences_and_verify(df: pd.DataFrame):
    print_header("Part 7 & 8 -- Create Sliding Window Sequences and Verification")
    
    # CHANGE 3: Backup existing output folder before writing any output
    if OUTPUT_DIR.exists():
        if BACKUP_DIR.exists():
            print(f"\n[BACKUP CHECK] '{BACKUP_DIR}' already exists.")
            try:
                resp = input(f"Overwrite existing backup folder '{BACKUP_DIR}'? [y/N]: ").strip().lower()
            except (EOFError, Exception):
                resp = 'y'
            if resp == 'y':
                shutil.rmtree(BACKUP_DIR)
                shutil.move(str(OUTPUT_DIR), str(BACKUP_DIR))
                print(f"Renamed existing '{OUTPUT_DIR}' to '{BACKUP_DIR}'.")
            else:
                print(f"Backup overwrite skipped. Proceeding with existing '{OUTPUT_DIR}'.")
        else:
            shutil.move(str(OUTPUT_DIR), str(BACKUP_DIR))
            print(f"Renamed existing '{OUTPUT_DIR}' to '{BACKUP_DIR}'.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCALER_DIR.mkdir(parents=True, exist_ok=True)
    
    total_train = 0
    total_test = 0
    processed_count = 0
    
    commodities = sorted(df['commodity'].unique())
    feature_cols = [
        'price_scaled', 
        'rain_scaled', 
        'is_harvest_season', 
        'is_festival_season', 
        'day_of_week', 
        'month'
    ]
    
    for comm in tqdm(commodities, desc="Processing commodities"):
        c_df = df[df['commodity'] == comm].copy()
        c_df = c_df.sort_values('date').reset_index(drop=True)
        
        if len(c_df) < MIN_DAYS_REQUIRED:
            print(f"\n[WARNING] Commodity '{comm}' only has {len(c_df)} days of data (<{MIN_DAYS_REQUIRED}). Skipping.")
            continue
            
        # Time-based split for scaler fitting (everything before last TEST_DAYS)
        train_df = c_df.iloc[:-TEST_DAYS]
        
        # Fit scalers on train data only
        price_scaler = MinMaxScaler()
        price_scaler.fit(train_df[['avg_modal_price']])
        
        rain_scaler = StandardScaler()
        rain_scaler.fit(train_df[['rainfall_zscore']])
        
        # Save scaler
        scaler_path = SCALER_DIR / f"{comm}_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(price_scaler, f)
            
        # Scale full dataset
        c_df['price_scaled'] = price_scaler.transform(c_df[['avg_modal_price']])
        c_df['rain_scaled'] = rain_scaler.transform(c_df[['rainfall_zscore']])
        
        # Prepare features array
        features = c_df[feature_cols].values
        targets = c_df['price_scaled'].values
        dates = c_df['date'].values
        
        X, y, target_dates = [], [], []
        
        # Create sliding windows
        for i in range(len(features) - WINDOW_SIZE - FORECAST_HORIZON + 1):
            X.append(features[i : i + WINDOW_SIZE])
            y.append(targets[i + WINDOW_SIZE : i + WINDOW_SIZE + FORECAST_HORIZON])
            target_dates.append(dates[i + WINDOW_SIZE])
            
        X = np.array(X)
        y = np.array(y)
        target_dates = np.array(target_dates)
        
        # Test set is the last TEST_DAYS sequences
        X_train = X[:-TEST_DAYS]
        y_train = y[:-TEST_DAYS]
        
        X_test = X[-TEST_DAYS:]
        y_test = y[-TEST_DAYS:]
        test_dates = target_dates[-TEST_DAYS:]
        
        # Save arrays
        np.save(OUTPUT_DIR / f"{comm}_X_train.npy", X_train)
        np.save(OUTPUT_DIR / f"{comm}_X_test.npy", X_test)
        np.save(OUTPUT_DIR / f"{comm}_y_train.npy", y_train)
        np.save(OUTPUT_DIR / f"{comm}_y_test.npy", y_test)
        np.save(OUTPUT_DIR / f"{comm}_test_dates.npy", test_dates)
        
        total_train += len(X_train)
        total_test += len(X_test)
        processed_count += 1
        
        # Verification Summary
        train_price_col = X_train[:, :, 0]
        print(f"\nCOMMODITY: {comm}")
        print(f"  Training sequences: {len(X_train):,}")
        print(f"  Test sequences:     {len(X_test):,}")
        print(f"  X shape (train):    {X_train.shape}")
        print(f"  y shape (train):    {y_train.shape}")
        print(f"  X shape (test):     {X_test.shape}")
        print(f"  y shape (test):     {y_test.shape}")
        print(f"  Price range (raw):  {c_df['avg_modal_price'].min():.2f} to {c_df['avg_modal_price'].max():.2f} Rs/quintal")
        print(f"  Price range (scaled): {c_df['price_scaled'].min():.1f} to {c_df['price_scaled'].max():.1f}")
        print(f"  Scaler data_min_:   {price_scaler.data_min_[0]:.2f} Rs")
        print(f"  Scaler data_max_:   {price_scaler.data_max_[0]:.2f} Rs")
        print(f"  Scaled train price: mean={train_price_col.mean():.4f}, std={train_price_col.std():.4f}")
        print(f"  Scaler saved:       {scaler_path}")
        
    print_header("LSTM PREPROCESSING COMPLETE")
    print(f"Commodities processed: {processed_count}/10")
    print(f"Total training sequences across all commodities: {total_train:,}")
    print(f"Total test sequences across all commodities: {total_test:,}")
    print(f"Window size: {WINDOW_SIZE} days")
    print(f"Forecast horizon: {FORECAST_HORIZON} days")
    print(f"Features per timestep: {len(feature_cols)}")
    print(f"All files saved to data/processed/lstm/")


# ===========================================================================
# Entry point
# ===========================================================================

def main():
    print("\n[KRISHI-INTELLIGENCE] Starting time-series data preprocessing pipeline ...")
    df = load_agmarknet()
    df = filter_commodities(df)
    df = filter_outliers(df)
    df = handle_missing_and_duplicates(df)
    df = compute_national_daily_avg(df)
    df = load_and_merge_weather(df)
    df = engineer_features(df)
    create_sequences_and_verify(df)

if __name__ == "__main__":
    main()
