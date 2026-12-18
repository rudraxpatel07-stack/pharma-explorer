"""
Export Schemas - Column selections for different use cases.
"""
from typing import Dict, List

EXPORT_SCHEMAS: Dict[str, List[str]] = {
    # Full curated dataset (all columns)
    'full': None,  # None = all columns
    
    # For medicinal chemists - key SAR columns
    'chemist': [
        'molecule_chembl_id', 'clean_smiles', 'inchikey', 'mol_weight',
        'standard_type', 'standard_relation', 'value_nM', 'pX',
        'assay_chembl_id', 'assay_format', 'bao_format_label',
        'cell_line', 'cellosaurus_id', 'readout_methods_str',
        'pains_alert', 'ro5_pass', 'solubility_risk', 'permeability_risk',
        'confidence_score', 'target_chembl_id', 'target_pref_name'
    ],
    
    # For ML training - features + target
    'ml': [
        'molecule_chembl_id', 'clean_smiles', 'inchikey',
        'mol_weight', 'num_heavy_atoms', 'num_rotatable_bonds',
        'num_hbd', 'num_hba', 'tpsa', 'logp',
        'standard_type', 'value_nM', 'pX',
        'assay_format', 'bao_format_id', 'cellosaurus_id',
        'pains_alert', 'ro5_pass', 'ro5_violations',
        'solubility_risk', 'permeability_risk', 'bbb_risk', 'chirality_risk'
    ],
    
    # For molecular modeling - SDF-ready
    'modeling': [
        'molecule_chembl_id', 'clean_smiles', 'inchikey',
        'standard_type', 'standard_relation', 'value_nM', 'pX',
        'assay_chembl_id', 'assay_format', 'cell_line'
    ],
    
    # Minimal - just identifiers and potency
    'minimal': [
        'molecule_chembl_id', 'clean_smiles', 'standard_type',
        'value_nM', 'pX', 'assay_chembl_id'
    ]
}