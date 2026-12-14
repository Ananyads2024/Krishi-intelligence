
import pandas as pd

print('=== 1. Agmarknet CSV ===')
try:
    df_ag = pd.read_csv('data/raw/agmarknet/agmarknet_raw.csv', nrows=5)
    print('Columns:', df_ag.columns.tolist())
    print('\nHead:\n', df_ag.head())
except Exception as e:
    print('Error:', e)

print('\n=== 2. IMD CSV ===')
try:
    df_imd = pd.read_csv('data/raw/imd/imd_rainfall.csv', nrows=5)
    print('Columns:', df_imd.columns.tolist())
    print('\nHead:\n', df_imd.head())
except Exception as e:
    print('Error:', e)

print('\n=== 3. Unique Commodities ===')
try:
    df_ag_full = pd.read_csv('data/raw/agmarknet/agmarknet_raw.csv')
    comm_cols = [c for c in df_ag_full.columns if 'commodity' in c.lower()]
    if comm_cols:
        comm_col = comm_cols[0]
        unique_comms = df_ag_full[comm_col].dropna().astype(str).str.lower().unique()
        print(f'Unique commodities found (using column {comm_col}):')
        print(unique_comms)
        
        print('\nTarget Commodities Match Check:')
        targets = ['tomato', 'onion', 'potato', 'wheat', 'rice', 'maize', 'chilli', 'cotton', 'sugarcane', 'groundnut']
        for t in targets:
            matches = [c for c in unique_comms if t in c]
            if matches:
                print(f'  [FOUND] {t}: {matches}')
            else:
                print(f'  [MISSING] {t}')
    else:
        print('Could not find a column with commodity in its name.')
except Exception as e:
    print('Error:', e)

