
import pandas as pd

print('=== 1. Agmarknet CSV (Tomato) ===')
try:
    df_ag = pd.read_csv('data/raw/agmarknet/tomato_2019_2026.csv', nrows=5)
    print('Columns:', df_ag.columns.tolist())
    print('\nHead:\n', df_ag.head())
except Exception as e:
    print('Error:', e)

print('\n=== 2. IMD CSV (rainfall_district_monthly.csv) ===')
try:
    df_imd = pd.read_csv('data/raw/imd/rainfall_district_monthly.csv', nrows=5)
    print('Columns:', df_imd.columns.tolist())
    print('\nHead:\n', df_imd.head())
except Exception as e:
    print('Error:', e)

