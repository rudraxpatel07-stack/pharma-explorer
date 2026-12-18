"""
Unit tests for Curation Engine
Run: pytest tests/test_curate.py -v
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from chembl_curator.curate.units import standardize_units, px_to_nM, nm_to_px
from chembl_curator.curate.structures import clean_smiles, clean_structures, deduplicate_by_structure
from chembl_curator.curate.assays import parse_assays, extract_cell_line, classify_assay_format
from chembl_curator.curate.developability import flag_developability, check_lipinski, check_pains
from chembl_curator.curate.assay_ontology import map_bao_format, map_cell_line, extract_readout_methods, enrich_with_ontology, get_ontology_stats
from chembl_curator.export import export_curated, export_multiple, EXPORT_SCHEMAS


# ---- Test Data Fixtures ----

@pytest.fixture
def sample_raw_df():
    """Sample raw ChEMBL-like DataFrame."""
    return pd.DataFrame({
        'activity_id': [1, 2, 3, 4, 5],
        'standard_value': [100, 0.1, 5000, 6.5, 0.05],
        'standard_units': ['nM', 'uM', 'nM', 'pIC50', 'uM'],
        'standard_type': ['IC50', 'IC50', 'IC50', 'IC50', 'EC50'],
        'standard_relation': ['=', '=', '=', '=', '='],
        'pchembl_value': [7.0, 7.0, 5.3, 6.5, 7.3],
        'molecule_chembl_id': ['CHEMBL1', 'CHEMBL2', 'CHEMBL3', 'CHEMBL4', 'CHEMBL5'],
        'canonical_smiles': ['CCO', 'CC(=O)O', 'c1ccccc1', 'CC(=O)Nc1ccc(O)cc1', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'],
        'assay_chembl_id': ['CHEMBL100', 'CHEMBL101', 'CHEMBL102', 'CHEMBL103', 'CHEMBL104'],
        'assay_description': [
            'EGFR kinase assay',
            'HEK293 cell proliferation',
            'Binding assay',
            'CYP3A4 inhibition',
            'Solubility assay'
        ],
        'assay_type': ['B', 'F', 'B', 'B', 'A'],
        'assay_organism': ['Homo sapiens', 'Homo sapiens', 'Homo sapiens', 'Homo sapiens', 'Homo sapiens'],
        'confidence_score': [9, 9, 8, 9, 7],
    })


# ---- Unit Tests ----

class TestUnits:
    """Tests for unit standardization."""

    def test_px_to_nM(self):
        assert abs(px_to_nM(6.0) - 1000.0) < 1.0
        assert abs(px_to_nM(9.0) - 1.0) < 0.1
        assert np.isnan(px_to_nM(np.nan))
        assert np.isnan(px_to_nM(0))

    def test_nm_to_px(self):
        assert abs(nm_to_px(1000.0) - 6.0) < 0.1
        assert abs(nm_to_px(1.0) - 9.0) < 0.1
        assert np.isnan(nm_to_px(np.nan))
        assert np.isnan(nm_to_px(0))

    def test_standardize_units_nM(self):
        df = pd.DataFrame({'standard_value': [100, 50], 'standard_units': ['nM', 'nM']})
        result = standardize_units(df)
        assert result['value_nM'].tolist() == [100.0, 50.0]
        assert result['pX'].tolist() == [7.0, 7.301029995663981]

    def test_standardize_units_uM(self):
        df = pd.DataFrame({'standard_value': [1, 0.5], 'standard_units': ['uM', 'µM']})
        result = standardize_units(df)
        assert result['value_nM'].tolist() == [1000.0, 500.0]

    def test_standardize_units_pIC50(self):
        df = pd.DataFrame({'standard_value': [6, 7], 'standard_units': ['pIC50', 'pIC50']})
        result = standardize_units(df)
        assert abs(result['value_nM'].iloc[0] - 1000.0) < 1.0
        assert abs(result['value_nM'].iloc[1] - 100.0) < 1.0

    def test_standardize_units_mM(self):
        df = pd.DataFrame({'standard_value': [0.001], 'standard_units': ['mM']})
        result = standardize_units(df)
        # 0.001 mM = 1 uM = 1000 nM
        assert result['value_nM'].iloc[0] == 1000.0

    def test_standardize_units_unknown(self):
        df = pd.DataFrame({'standard_value': [10], 'standard_units': ['xyz']})
        result = standardize_units(df)
        assert np.isnan(result['value_nM'].iloc[0])
        assert 'Unknown unit' in result['standardization_note'].iloc[0]


class TestStructures:
    """Tests for structure cleaning."""

    def test_clean_smiles_valid(self):
        result = clean_smiles('CCO')
        assert result['success'] is True
        assert result['clean_smiles'] == 'CCO'
        assert result['inchikey'] is not None
        assert result['mol_weight'] > 0

    def test_clean_smiles_invalid(self):
        result = clean_smiles('INVALID')
        assert result['success'] is False
        assert result['clean_smiles'] is None

    def test_clean_smiles_salt_removal(self):
        # Sodium salt of aspirin
        result = clean_smiles('CC(=O)OC1=CC=CC=C1C(=O)O.[Na+]')
        assert result['success'] is True
        assert '[Na+]' not in result['clean_smiles']

    def test_clean_structures_dataframe(self):
        df = pd.DataFrame({
            'canonical_smiles': ['CCO', 'CC(=O)O', 'INVALID', 'c1ccccc1']
        })
        result = clean_structures(df)
        assert 'clean_smiles' in result.columns
        assert 'clean_success' in result.columns
        assert result['clean_success'].sum() == 3  # 3 valid, 1 invalid

    def test_deduplicate_by_structure(self):
        df = pd.DataFrame({
            'clean_smiles': ['CCO', 'CCO', 'CC(=O)O'],
            'confidence_score': [9, 7, 8]
        })
        result = deduplicate_by_structure(df)
        assert len(result) == 2
        # Should keep higher confidence
        assert result[result['clean_smiles'] == 'CCO']['confidence_score'].iloc[0] == 9


class TestAssays:
    """Tests for assay parsing."""

    def test_extract_cell_line(self):
        assert extract_cell_line('HEK293 cell assay') == 'HEK293'
        assert extract_cell_line('MCF-7 cells') == 'MCF-7'
        assert extract_cell_line('A549 proliferation') == 'A549'
        assert extract_cell_line('No cell line here') is None

    def test_classify_assay_format_biochemical(self):
        assert classify_assay_format('EGFR kinase assay') == 'biochemical'
        assert classify_assay_format('Binding assay') == 'biochemical'
        assert classify_assay_format('Enzyme inhibition') == 'biochemical'

    def test_classify_assay_format_cell_based(self):
        assert classify_assay_format('HEK293 cell proliferation') == 'cell-based'
        assert classify_assay_format('Cell viability assay') == 'cell-based'
        assert classify_assay_format('Cytotoxicity assay') == 'cell-based'

    def test_classify_assay_format_ADME(self):
        assert classify_assay_format('CYP3A4 metabolism') == 'ADME'
        assert classify_assay_format('Microsomal stability') == 'ADME'

    def test_parse_assays(self):
        df = pd.DataFrame({
            'assay_description': ['EGFR kinase assay', 'HEK293 cell proliferation', 'CYP3A4 inhibition'],
            'assay_type': ['B', 'F', 'B'],
            'assay_organism': ['Homo sapiens'] * 3,
        })
        result = parse_assays(df)
        assert 'cell_line' in result.columns
        assert 'readout' in result.columns
        assert 'assay_format' in result.columns
        assert 'bao_format' in result.columns
        assert 'assay_class' in result.columns


class TestDevelopability:
    """Tests for developability flags."""

    def test_flag_developability_aspirin(self):
        # Aspirin
        result = flag_developability('CC(=O)OC1=CC=CC=C1C(=O)O')
        assert result['note'] == 'OK'
        assert result['mw'] is not None
        assert result['logp'] is not None

    def test_flag_developability_invalid(self):
        result = flag_developability('INVALID')
        assert result['note'] == 'Invalid SMILES'

    def test_flag_developability_empty(self):
        result = flag_developability('')
        assert result['note'] == 'Empty SMILES'

    def test_check_lipinski(self):
        from rdkit import Chem
        mol = Chem.MolFromSmiles('CCO')  # ethanol
        result = check_lipinski(mol)
        assert result['ro5_pass'] is True
        assert result['ro5_violations'] == 0

    def test_check_pains(self):
        from rdkit import Chem
        mol = Chem.MolFromSmiles('CCO')
        result = check_pains(mol)
        assert result is False  # ethanol not PAINS


class TestOntology:
    """Tests for assay ontology enrichment."""

    def test_map_bao_format(self):
        result = map_bao_format('biochemical')
        assert result['bao_format_id'] == 'BAO_0000188'
        assert result['bao_format_label'] == 'biochemical assay'
        
        result = map_bao_format('cell-based')
        assert result['bao_format_id'] == 'BAO_0000189'
        
        result = map_bao_format('ADME')
        assert result['bao_format_id'] == 'BAO_0000191'
        
        # Unknown format defaults to generic assay
        result = map_bao_format('unknown')
        assert result['bao_format_id'] == 'BAO_0000185'

    def test_map_cell_line(self):
        assert map_cell_line('HEK293') == 'CVCL_0045'
        assert map_cell_line('HEK-293') == 'CVCL_0045'
        assert map_cell_line('MCF-7') == 'CVCL_0031'
        assert map_cell_line('A549') == 'CVCL_0023'
        assert map_cell_line('UnknownCellLine') is None
        assert map_cell_line('') is None
        assert map_cell_line(None) is None

    def test_extract_readout_methods(self):
        methods = extract_readout_methods('EGFR kinase assay using fluorescence readout')
        assert 'fluorescence' in methods
        
        methods = extract_readout_methods('HEK293 cell proliferation measured by luminescence')
        assert 'luminescence' in methods
        
        methods = extract_readout_methods('Binding assay with HTRF detection')
        assert 'htrf' in methods
        
        methods = extract_readout_methods('SPR binding kinetics')
        assert 'spr' in methods
        
        methods = extract_readout_methods('No recognized detection technique here')
        assert len(methods) == 0
        
        assert extract_readout_methods('') == []
        assert extract_readout_methods(None) == []

    def test_enrich_with_ontology(self):
        df = pd.DataFrame({
            'assay_format': ['biochemical', 'cell-based', 'ADME'],
            'cell_line': ['HEK293', 'MCF-7', ''],
            'assay_description': [
                'EGFR kinase assay fluorescence',
                'HEK293 cell proliferation luminescence',
                'CYP3A4 inhibition HTRF'
            ]
        })
        result = enrich_with_ontology(df)
        
        assert 'bao_format_id' in result.columns
        assert 'bao_format_label' in result.columns
        assert 'cellosaurus_id' in result.columns
        assert 'readout_methods' in result.columns
        assert 'readout_methods_str' in result.columns
        
        # Check BAO mapping
        assert result['bao_format_id'].iloc[0] == 'BAO_0000188'
        assert result['bao_format_id'].iloc[1] == 'BAO_0000189'
        assert result['bao_format_id'].iloc[2] == 'BAO_0000191'
        
        # Check Cellosaurus mapping
        assert result['cellosaurus_id'].iloc[0] == 'CVCL_0045'
        assert result['cellosaurus_id'].iloc[1] == 'CVCL_0031'
        assert pd.isna(result['cellosaurus_id'].iloc[2])
        
        # Check readout extraction
        assert 'fluorescence' in result['readout_methods'].iloc[0]
        assert 'luminescence' in result['readout_methods'].iloc[1]
        assert 'htrf' in result['readout_methods'].iloc[2]

    def test_get_ontology_stats(self):
        df = pd.DataFrame({
            'bao_format_id': ['BAO_0000188', 'BAO_0000189', 'BAO_0000188'],
            'cellosaurus_id': ['CVCL_0045', 'CVCL_0031', None],
            'readout_methods': [['fluorescence'], ['luminescence'], ['htrf', 'fluorescence']]
        })
        stats = get_ontology_stats(df)
        
        assert stats['total'] == 3
        assert stats['bao_coverage'] == 100.0
        assert stats['cellosaurus_mapped'] == 2
        assert stats['cellosaurus_coverage'] == 66.7
        assert stats['readout_coverage'] == 100.0
        assert 'fluorescence' in stats['readout_methods']
        assert stats['readout_methods']['fluorescence'] == 2


# ---- Integration Test ----

class TestPipeline:
    """Integration test for full pipeline."""

    def test_pipeline_runs(self, sample_raw_df):
        """Test that pipeline runs without error on sample data."""
        from chembl_curator.curate.pipeline import run_curation
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, 'raw.parquet')
            output_path = os.path.join(tmpdir, 'curated.parquet')
            
            sample_raw_df.to_parquet(input_path, index=False)
            
            df = run_curation(input_path, output_path)
            
            assert os.path.exists(output_path)
            assert len(df) > 0
            assert 'value_nM' in df.columns
            assert 'clean_smiles' in df.columns
            assert 'assay_format' in df.columns
            assert 'pains_alert' in df.columns
            # Ontology columns (Week 3)
            assert 'bao_format_id' in df.columns
            assert 'cellosaurus_id' in df.columns
            assert 'readout_methods' in df.columns


class TestExport:
    """Tests for export module."""

    def test_export_schemas_exist(self):
        assert 'chemist' in EXPORT_SCHEMAS
        assert 'ml' in EXPORT_SCHEMAS
        assert 'modeling' in EXPORT_SCHEMAS
        assert 'minimal' in EXPORT_SCHEMAS
        assert 'full' in EXPORT_SCHEMAS

    def test_export_csv(self, sample_raw_df):
        import tempfile
        import os
        from chembl_curator.curate.pipeline import run_curation
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, 'raw.parquet')
            output_path = os.path.join(tmpdir, 'curated.parquet')
            csv_path = os.path.join(tmpdir, 'export.csv')
            
            sample_raw_df.to_parquet(input_path, index=False)
            df = run_curation(input_path, output_path)
            
            export_curated(df, csv_path, format='csv', schema='chemist')
            
            assert os.path.exists(csv_path)
            df_csv = pd.read_csv(csv_path)
            assert len(df_csv) == len(df)
            assert 'molecule_chembl_id' in df_csv.columns
            assert 'value_nM' in df_csv.columns

    def test_export_json(self, sample_raw_df):
        import tempfile
        import os
        from chembl_curator.curate.pipeline import run_curation
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, 'raw.parquet')
            output_path = os.path.join(tmpdir, 'curated.parquet')
            json_path = os.path.join(tmpdir, 'export.json')
            
            sample_raw_df.to_parquet(input_path, index=False)
            df = run_curation(input_path, output_path)
            
            export_curated(df, json_path, format='json', schema='ml')
            
            assert os.path.exists(json_path)
            import json
            with open(json_path) as f:
                data = json.load(f)
            assert len(data) == len(df)
            assert 'clean_smiles' in data[0]

    def test_export_multiple(self, sample_raw_df):
        import tempfile
        import os
        from chembl_curator.curate.pipeline import run_curation
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, 'raw.parquet')
            output_path = os.path.join(tmpdir, 'curated.parquet')
            export_dir = os.path.join(tmpdir, 'exports')
            
            sample_raw_df.to_parquet(input_path, index=False)
            df = run_curation(input_path, output_path)
            
            results = export_multiple(df, export_dir, formats=['csv', 'json'], 
                                      schemas={'csv': 'chemist', 'json': 'ml'})
            
            assert 'csv' in results
            assert 'json' in results
            assert os.path.exists(results['csv'])
            assert os.path.exists(results['json'])


# ---- Run Tests ----

if __name__ == '__main__':
    pytest.main([__file__, '-v'])