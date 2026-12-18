"""
Developability Risk Flags using RDKit
- PAINS alerts, Brenk reactive groups, Lipinski/Rule of 5
- Solubility, permeability, aggregator flags
- Chirality, synthetic complexity
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

# Pre-load filter catalogs
_PAINS_PARAMS = FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
_PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
_PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
_PAINS_CATALOG = FilterCatalog(_PAINS_PARAMS)

_BRENK_CATALOG = FilterCatalog(FilterCatalogParams.FilterCatalogs.BRENK)

# ZINC_AGGREGATES may not be available in all RDKit versions
try:
    _ZINC_AGG_CATALOG = FilterCatalog(FilterCatalogParams.FilterCatalogs.ZINC_AGGREGATES)
except AttributeError:
    _ZINC_AGG_CATALOG = None

def check_pains(mol: Chem.Mol) -> bool:
    """Return True if molecule matches PAINS filters."""
    return _PAINS_CATALOG.HasMatch(mol)

def check_brenk(mol: Chem.Mol) -> bool:
    """Return True if molecule matches Brenk reactive groups."""
    return _BRENK_CATALOG.HasMatch(mol)

def check_aggregator(mol: Chem.Mol) -> bool:
    """Return True if molecule is a known aggregator (ZINC)."""
    if _ZINC_AGG_CATALOG is None:
        return False
    return _ZINC_AGG_CATALOG.HasMatch(mol)

def check_lipinski(mol: Chem.Mol) -> dict:
    """Rule of 5 violations."""
    mw = Descriptors.MolWt(mol)
    logp = Chem.Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)

    violations = 0
    if mw > 500: violations += 1
    if logp > 5: violations += 1
    if hbd > 5: violations += 1
    if hba > 10: violations += 1

    return {
        'mw': round(mw, 2),
        'logp': round(logp, 2),
        'hbd': hbd,
        'hba': hba,
        'ro5_violations': violations,
        'ro5_pass': violations <= 1
    }

def check_veber(mol: Chem.Mol) -> dict:
    """Veber rules (oral bioavailability)."""
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)

    return {
        'tpsa': round(tpsa, 2),
        'rotatable_bonds': rotb,
        'veber_pass': (tpsa <= 140 and rotb <= 10)
    }

def check_solubility(mol: Chem.Mol) -> dict:
    """ESOL-style solubility prediction (logS)."""
    # Simplified ESOL: logS = 0.16 - 0.63*logP - 0.0062*MW + 0.066*RB - 0.74*AP
    logp = Chem.Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    # Use fraction of aromatic atoms as proxy for aromatic proportion
    aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    total_atoms = mol.GetNumAtoms()
    ap = aromatic_atoms / total_atoms if total_atoms > 0 else 0
    
    logS = 0.16 - 0.63*logp - 0.0062*mw + 0.066*rb - 0.74*ap
    
    return {
        'logS_ESOL': round(logS, 2),
        'solubility_risk': logS < -6  # < 1 µM
    }

def check_permeability(mol: Chem.Mol) -> dict:
    """Permeability risk (Caco-2 / BBB proxies)."""
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    logp = Chem.Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    hbd = Lipinski.NumHDonors(mol)

    # CNS MPO-like scoring (simplified)
    cns_score = 0
    if mw < 360: cns_score += 1
    if logp < 3.5: cns_score += 1
    if tpsa < 90: cns_score += 1
    if hbd < 3: cns_score += 1

    return {
        'tpsa': round(rdMolDescriptors.CalcTPSA(mol), 2),
        'cns_mpo_score': cns_score,
        'permeability_risk': tpsa > 140 or logp > 5 or mw > 500,
        'bbb_risk': tpsa > 90 or logp > 4
    }

def check_chirality(mol: Chem.Mol) -> dict:
    """Chirality and stereochemistry flags."""
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    defined_chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
    # Count double bond stereo centers (E/Z isomerism)
    double_bond_stereo = 0
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            stereo = bond.GetStereo()
            if stereo in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                double_bond_stereo += 1
    
    return {
        'chiral_centers_total': len(chiral_centers),
        'chiral_centers_defined': len(defined_chiral),
        'chiral_undefined': len(chiral_centers) - len(defined_chiral),
        'double_bond_stereo': double_bond_stereo,
        'chirality_risk': len(chiral_centers) > 0 and len(defined_chiral) < len(chiral_centers)
    }

def flag_developability(smiles: str) -> dict:
    """
    Run all developability checks on a SMILES string.
    Returns dict with all flags and properties.
    """
    result = {
        'pains_alert': False,
        'reactive_group': False,
        'aggregator': False,
        'ro5_violations': 0,
        'ro5_pass': True,
        'veber_pass': True,
        'solubility_risk': False,
        'permeability_risk': False,
        'bbb_risk': False,
        'chirality_risk': False,
        'mw': None,
        'logp': None,
        'tpsa': None,
        'logS_ESOL': None,
        'chiral_centers': 0,
        'chirality_undefined': 0,
        'note': ''
    }

    if not isinstance(smiles, str) or not smiles.strip():
        result['note'] = 'Empty SMILES'
        return result

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        result['note'] = 'Invalid SMILES'
        return result

    try:
        # Structural alerts
        result['pains_alert'] = check_pains(mol)
        result['reactive_group'] = check_brenk(mol)
        result['aggregator'] = check_aggregator(mol)

        # Lipinski
        lip = check_lipinski(mol)
        result['mw'] = lip['mw']
        result['logp'] = lip['logp']
        result['ro5_violations'] = lip['ro5_violations']
        result['ro5_pass'] = lip['ro5_pass']

        # Veber
        veb = check_veber(mol)
        result['tpsa'] = veb['tpsa']
        result['veber_pass'] = veb['veber_pass']

        # Solubility
        sol = check_solubility(mol)
        result['logS_ESOL'] = sol['logS_ESOL']
        result['solubility_risk'] = sol['solubility_risk']

        # Permeability
        perm = check_permeability(mol)
        result['permeability_risk'] = perm['permeability_risk']
        result['bbb_risk'] = perm['bbb_risk']

        # Chirality
        chir = check_chirality(mol)
        result['chiral_centers'] = chir['chiral_centers_total']
        result['chirality_undefined'] = chir['chiral_undefined']
        result['chirality_risk'] = chir['chirality_risk']

        result['note'] = 'OK'

    except Exception as e:
        result['note'] = f'Error: {str(e)}'

    return result

def flag_developability_batch(df: pd.DataFrame, smiles_col: str = 'clean_smiles') -> pd.DataFrame:
    """Apply developability flags to DataFrame."""
    df = df.copy()

    results = df[smiles_col].apply(flag_developability)

    flag_cols = [
        'pains_alert', 'reactive_group', 'aggregator',
        'ro5_violations', 'ro5_pass', 'veber_pass',
        'solubility_risk', 'permeability_risk', 'bbb_risk',
        'chirality_risk', 'mw', 'logp', 'tpsa', 'logS_ESOL',
        'chiral_centers', 'chirality_undefined', 'note'
    ]

    for col in flag_cols:
        df[col] = [r.get(col) for r in results]

    return df

def get_developability_stats(df: pd.DataFrame) -> dict:
    """Summary of developability flags."""
    if 'pains_alert' not in df.columns:
        return {'error': 'Developability flags not computed'}

    return {
        'total': len(df),
        'pains_alerts': int(df['pains_alert'].sum()),
        'reactive_groups': int(df['reactive_group'].sum()),
        'aggregators': int(df['aggregator'].sum()),
        'ro5_pass_rate': round(df['ro5_pass'].mean() * 100, 1),
        'veber_pass_rate': round(df['veber_pass'].mean() * 100, 1),
        'solubility_risk_rate': round(df['solubility_risk'].mean() * 100, 1),
        'permeability_risk_rate': round(df['permeability_risk'].mean() * 100, 1),
        'bbb_risk_rate': round(df['bbb_risk'].mean() * 100, 1),
        'chirality_risk_rate': round(df['chirality_risk'].mean() * 100, 1),
    }
