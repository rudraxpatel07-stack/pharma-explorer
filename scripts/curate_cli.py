#!/usr/bin/env python3
"""
CLI for Curation Pipeline
Usage: python -m scripts.curate_cli --input data/raw/CHEMBL203_bioactivities.parquet --output data/curated/CHEMBL203_curated.parquet
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from chembl_curator.curate.pipeline import run_curation

def main():
    parser = argparse.ArgumentParser(description="Run curation pipeline on raw ChEMBL data")
    parser.add_argument("--input", required=True, help="Input raw Parquet file")
    parser.add_argument("--output", required=True, help="Output curated Parquet file")
    parser.add_argument("--config", help="Optional config YAML file")
    parser.add_argument("--export-formats", nargs='+', 
                        choices=['csv', 'excel', 'xlsx', 'sdf', 'json', 'tsv'],
                        help="Additional export formats")
    parser.add_argument("--export-dir", help="Directory for exported files (default: same as output)")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = {}
    if args.config:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)

    export_dir = Path(args.export_dir) if args.export_dir else output_path.parent

    print(f"Running curation pipeline...")
    print(f"  Input:  {input_path}")
    print(f"  Output: {output_path}")
    if args.export_formats:
        print(f"  Export formats: {args.export_formats}")
        print(f"  Export dir: {export_dir}")

    try:
        df = run_curation(
            str(input_path), 
            str(output_path), 
            config=config,
            export_formats=args.export_formats,
            export_dir=str(export_dir)
        )
        print(f"\n✅ Curation complete!")
        print(f"  Records: {len(df)}")
        print(f"  Columns: {len(df.columns)}")
        print(f"  Saved to: {output_path}")
        if args.export_formats:
            print(f"  Exported to: {export_dir}")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
