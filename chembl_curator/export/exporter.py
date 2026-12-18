"""
Exporters for multiple output formats.
"""
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any
from rdkit import Chem
from rdkit.Chem import AllChem
import json

from .schema import EXPORT_SCHEMAS


def _apply_schema(df: pd.DataFrame, schema: str) -> pd.DataFrame:
    """Apply column schema if specified."""
    if schema is None or schema not in EXPORT_SCHEMAS:
        return df
    cols = EXPORT_SCHEMAS[schema]
    if cols is None:
        return df
    # Only keep columns that exist
    available = [c for c in cols if c in df.columns]
    missing = set(cols) - set(available)
    if missing:
        print(f"Warning: Schema '{schema}' missing columns: {missing}")
    return df[available]


def _prepare_for_sdf(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare dataframe for SDF export - ensure required columns."""
    required = ['molecule_chembl_id', 'clean_smiles']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"SDF export requires '{col}' column")
    return df.dropna(subset=['clean_smiles']).copy()


def export_csv(df: pd.DataFrame, output_path: str, schema: str = 'chemist', **kwargs) -> None:
    """Export to CSV."""
    df = _apply_schema(df, schema)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, **kwargs)
    print(f"Exported {len(df)} rows to CSV: {output_path}")


def export_excel(df: pd.DataFrame, output_path: str, schema: str = 'chemist', **kwargs) -> None:
    """Export to Excel with multiple sheets."""
    df = _apply_schema(df, schema)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Curated_Data', index=False)
        
        # Summary sheet
        summary = pd.DataFrame({
            'Metric': ['Total Records', 'Unique Compounds', 'Unique Assays', 
                       'BAO Formats', 'Cell Lines Mapped', 'PAINS Alerts'],
            'Value': [
                len(df),
                df['molecule_chembl_id'].nunique() if 'molecule_chembl_id' in df.columns else 0,
                df['assay_chembl_id'].nunique() if 'assay_chembl_id' in df.columns else 0,
                df['bao_format_id'].nunique() if 'bao_format_id' in df.columns else 0,
                df['cellosaurus_id'].notna().sum() if 'cellosaurus_id' in df.columns else 0,
                int(df['pains_alert'].sum()) if 'pains_alert' in df.columns else 0
            ]
        })
        summary.to_excel(writer, sheet_name='Summary', index=False)
    print(f"Exported to Excel: {output_path}")


def export_sdf(df: pd.DataFrame, output_path: str, schema: str = 'modeling', **kwargs) -> None:
    """Export to SDF for molecular modeling."""
    df = _apply_schema(df, schema)
    df = _prepare_for_sdf(df)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    writer = Chem.SDWriter(output_path)
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row['clean_smiles'])
        if mol is None:
            continue
        # Add properties
        for col in df.columns:
            if col != 'clean_smiles':
                val = row[col]
                if pd.notna(val):
                    mol.SetProp(str(col), str(val))
        writer.write(mol)
    writer.close()
    print(f"Exported {len(df)} molecules to SDF: {output_path}")


def export_json(df: pd.DataFrame, output_path: str, schema: str = 'ml', **kwargs) -> None:
    """Export to JSON (records orient)."""
    df = _apply_schema(df, schema)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to native Python
    records = df.to_dict(orient='records')
    for rec in records:
        for k, v in rec.items():
            if pd.isna(v):
                rec[k] = None
            elif hasattr(v, 'item'):  # numpy scalar
                rec[k] = v.item()
    
    with open(output_path, 'w') as f:
        json.dump(records, f, indent=2, **kwargs)
    print(f"Exported {len(df)} records to JSON: {output_path}")


def export_tsv(df: pd.DataFrame, output_path: str, schema: str = 'minimal', **kwargs) -> None:
    """Export to TSV for pipeline compatibility."""
    df = _apply_schema(df, schema)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, sep='\t', index=False, **kwargs)
    print(f"Exported {len(df)} rows to TSV: {output_path}")


# Exporter registry
EXPORTERS = {
    'csv': export_csv,
    'excel': export_excel,
    'xlsx': export_excel,
    'sdf': export_sdf,
    'json': export_json,
    'tsv': export_tsv,
}


def get_exporter(format_name: str):
    """Get exporter function by format name."""
    format_name = format_name.lower()
    if format_name not in EXPORTERS:
        raise ValueError(f"Unknown format: {format_name}. Available: {list(EXPORTERS.keys())}")
    return EXPORTERS[format_name]


def export_curated(
    df: pd.DataFrame,
    output_path: str,
    format: str = 'csv',
    schema: str = 'chemist',
    **kwargs
) -> None:
    """
    Main export function.
    
    Args:
        df: Curated DataFrame
        output_path: Output file path (extension determines format if not specified)
        format: One of 'csv', 'excel', 'xlsx', 'sdf', 'json', 'tsv'
        schema: Column schema ('full', 'chemist', 'ml', 'modeling', 'minimal')
    """
    # Infer format from extension if not specified
    if format is None:
        ext = Path(output_path).suffix.lower().lstrip('.')
        format = ext if ext in EXPORTERS else 'csv'
    
    exporter = get_exporter(format)
    exporter(df, output_path, schema=schema, **kwargs)


def export_multiple(
    df: pd.DataFrame,
    output_dir: str,
    formats: List[str] = None,
    schemas: Dict[str, str] = None,
    **kwargs
) -> Dict[str, str]:
    """
    Export to multiple formats at once.
    
    Returns dict of format -> output_path
    """
    if formats is None:
        formats = ['csv', 'excel', 'json']
    if schemas is None:
        schemas = {f: 'chemist' for f in formats}
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    for fmt in formats:
        schema = schemas.get(fmt, 'chemist')
        ext = 'xlsx' if fmt == 'excel' else fmt
        output_path = output_dir / f"curated.{ext}"
        export_curated(df, str(output_path), format=fmt, schema=schema, **kwargs)
        results[fmt] = str(output_path)
    
    return results