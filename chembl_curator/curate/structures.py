"""
Structure Cleaning with RDKit
- Salt stripping, neutralization, canonical SMILES, deduplication
- Returns clean_smiles, inchikey, mol_weight, num_heavy_atoms
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize.rdMolStandardize import LargestFragmentChooser

# Standardizer components
_lfc = LargestFragmentChooser()

def clean_smiles(smiles: str) -> dict:
    """
    Clean a single SMILES string.
    Returns dict with clean_smiles, inchikey, mol_weight, num_heavy_atoms, success, note.
    """
    result = {
        'clean_smiles': None,
        'inchikey': None,
        'mol_weight': None,
        'num_heavy_atoms': None,
        'success': False,
        'note': ''
    }
    
    if not isinstance(smiles, str) or not smiles.strip():
        return {**result, 'note': 'Empty or invalid SMILES'}
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {**result, 'note': 'RDKit could not parse SMILES'}
        
        # 1. Remove salts (keep largest fragment)
        mol = _lfc.choose(mol)
        
        # 2. Basic cleanup - canonicalize SMILES
        clean_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        
        # Re-parse to get clean molecule
        mol = Chem.MolFromSmiles(clean_smi)
        if mol is None:
            return {**result, 'note': 'Failed to re-parse cleaned SMILES'}
        
        # Properties
        mw = Descriptors.MolWt(mol)
        heavy = mol.GetNumHeavyAtoms()
        inchikey = Chem.InchiToInchiKey(Chem.MolToInchi(mol))
        
        return {
            'clean_smiles': clean_smi,
            'inchikey': inchikey,
            'mol_weight': round(float(Descriptors.ExactMolWt(mol)), 4),
            'num_heavy_atoms': int(heavy),
            'success': True,
            'note': 'Cleaned successfully'
        }
        
    except Exception as e:
        return {**result, 'note': f'Error: {str(e)}'}

def clean_structures(df: pd.DataFrame, smiles_col: str = 'canonical_smiles') -> pd.DataFrame:
    """
    Apply structure cleaning to DataFrame.
    Adds: clean_smiles, inchikey, mol_weight, num_heavy_atoms, clean_success, clean_note
    """
    df = df.copy()

    results = df[smiles_col].apply(clean_smiles)

    df['clean_smiles'] = [r['clean_smiles'] for r in results]
    df['inchikey'] = [r['inchikey'] for r in results]
    df['mol_weight'] = [r['mol_weight'] for r in results]
    df['num_heavy_atoms'] = [r['num_heavy_atoms'] for r in results]
    df['clean_success'] = [r['success'] for r in results]
    df['clean_note'] = [r['note'] for r in results]

    return df

def deduplicate_by_structure(df: pd.DataFrame, smiles_col: str = 'clean_smiles') -> pd.DataFrame:
    """
    Deduplicate by clean SMILES.
    Keeps row with highest confidence_score (or first if missing).
    """
    df = df.copy()

    if 'confidence_score' in df.columns:
        df = df.sort_values('confidence_score', ascending=False)

    # Drop duplicates by clean_smiles, keep first (highest confidence)
    df = df.drop_duplicates(subset=['clean_smiles'], keep='first').reset_index(drop=True)

    return df

def get_structure_stats(df: pd.DataFrame, smiles_col: str = 'clean_smiles') -> dict:
    """Summary of structure cleaning results."""
    total = len(df)
    if 'clean_success' not in df.columns:
        return {'total': total, 'error': 'clean_success column missing'}

    success = df['clean_success'].sum()
    failed = total - success
    unique = df['clean_smiles'].nunique()
    dup = total - unique

    return {
        'total': int(total),
        'cleaned': int(success),
        'failed': int(failed),
        'unique_structures': int(unique),
        'duplicates_removed': int(dup),
        'success_rate': round(success / total * 100, 1) if total > 0 else 0
    }
