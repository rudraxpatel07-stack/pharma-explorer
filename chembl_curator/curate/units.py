"""
Unit Standardization for ChEMBL Bioactivities
Converts all potency values to unified nanomolar (nM) and pIC50/pKi/pEC50.
"""
import re
import numpy as np
import pandas as pd

# Conversion factors to nM
UNIT_TO_NM = {
    'nM': 1.0,
    'nm': 1.0,
    'μM': 1000.0,
    'uM': 1000.0,
    'µM': 1000.0,
    'mM': 1_000_000.0,
    'M': 1_000_000_000.0,
    'pM': 0.001,
    'fM': 1e-6,
    'µg/mL': None,
    'ug/mL': None,
    'mg/mL': None,
    'ng/mL': None,
    'μg/mL': None,
    'µg.mL-1': None,
    'ug.mL-1': None,
    '%': None,
    's-1': None,
    '/M/s': None,
    '/uM/s': None,
    '/min': None,
    'hr': None,
}

def px_to_nM(px: float) -> float:
    if pd.isna(px) or px <= 0:
        return np.nan
    molar = 10 ** (-px)
    return molar * 1e9

def nm_to_px(nm: float) -> float:
    if pd.isna(nm) or nm <= 0:
        return np.nan
    molar = nm * 1e-9
    return -np.log10(molar)

def standardize_units(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['value_nM'] = np.nan
    df['pX'] = np.nan
    df['unit_original'] = df.get('standard_units', df.get('units', '')).astype(str)
    df['standardization_note'] = ''

    for idx, row in df.iterrows():
        unit = str(row.get('standard_units', row.get('units', ''))).strip()
        value = row.get('standard_value', row.get('value', np.nan))
        std_type = str(row.get('standard_type', row.get('type', ''))).upper()

        if pd.isna(value) or unit == '' or unit.lower() == 'nan':
            df.at[idx, 'standardization_note'] = 'Missing value or unit'
            continue

        if unit in ('pIC50', 'pKi', 'pEC50', 'pXC50', 'pKd', 'pA2'):
            try:
                px = float(value)
                df.at[idx, 'pX'] = px
                df.at[idx, 'value_nM'] = 10 ** (-px) * 1e9
                df.at[idx, 'standardization_note'] = f'Direct pX: {unit}'
                continue
            except (ValueError, TypeError):
                df.at[idx, 'standardization_note'] = f'Invalid pX value: {value}'
                continue

        try:
            val = float(value)
        except (ValueError, TypeError):
            df.at[idx, 'standardization_note'] = f'Non-numeric value: {value}'
            continue

        unit_key = unit.replace(' ', '').replace('.', '').replace('-', '').replace('μ', 'u').replace('µ', 'u')

        if unit_key in ('nM', 'nm'):
            df.at[idx, 'value_nM'] = val
            df.at[idx, 'pX'] = -np.log10(val * 1e-9)
            df.at[idx, 'standardization_note'] = 'Direct nM'
        elif unit_key in ('uM', 'um', 'µM', 'micromolar'):
            df.at[idx, 'value_nM'] = val * 1000
            df.at[idx, 'pX'] = -np.log10(val * 1e-6)
            df.at[idx, 'standardization_note'] = 'µM to nM'
        elif unit_key in ('mM', 'mm', 'millimolar'):
            df.at[idx, 'value_nM'] = val * 1_000_000
            df.at[idx, 'pX'] = -np.log10(val * 1e-3)
            df.at[idx, 'standardization_note'] = 'mM to nM'
        elif unit_key in ('M', 'molar'):
            df.at[idx, 'value_nM'] = val * 1_000_000_000
            df.at[idx, 'pX'] = -np.log10(val)
            df.at[idx, 'standardization_note'] = 'M to nM'
        elif unit_key in ('pM', 'pm', 'picomolar'):
            df.at[idx, 'value_nM'] = val * 0.001
            df.at[idx, 'pX'] = -np.log10(val * 1e-12)
            df.at[idx, 'standardization_note'] = 'pM to nM'
        elif unit_key in ('fM', 'fm', 'femtomolar'):
            df.at[idx, 'value_nM'] = val * 1e-6
            df.at[idx, 'pX'] = -np.log10(val * 1e-15)
            df.at[idx, 'standardization_note'] = 'fM to nM'
        elif unit_key in ('ugmL', 'ugmL-1', 'µgmL', 'µgmL-1', 'mgmL', 'mgmL-1', 'ngmL', 'ngmL-1'):
            df.at[idx, 'standardization_note'] = f'Concentration unit {unit} requires MW (skipped)'
        elif unit_key in ('percent', '%', 's-1', 'min-1', 'hr', 'M-1s-1', 'uM-1s-1'):
            df.at[idx, 'standardization_note'] = f'Non-convertible unit: {unit}'
        else:
            df.at[idx, 'standardization_note'] = f'Unknown unit: {unit}'

    return df

def get_unit_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby('standardization_note').agg(
        count=('value_nM', 'size'),
        converted=('value_nM', lambda x: x.notna().sum()),
        failed=('value_nM', lambda x: x.isna().sum())
    ).reset_index()
    stats['success_rate'] = (stats['converted'] / stats['count'] * 100).round(1)
    return stats
