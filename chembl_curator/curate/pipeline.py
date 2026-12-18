"""
Curation Pipeline Orchestrator
Runs all curation steps in sequence with logging and stats.
"""
import logging
from pathlib import Path
import pandas as pd

from .units import standardize_units, get_unit_stats
from .structures import clean_structures, deduplicate_by_structure, get_structure_stats
from .assays import parse_assays, get_assay_stats
from .developability import flag_developability_batch, get_developability_stats
from .assay_ontology import enrich_with_ontology, get_ontology_stats
from ..export import export_curated

logger = logging.getLogger(__name__)

class CurationPipeline:
    """Orchestrates the full curation workflow."""

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.stats = {}

    def run(self, input_path: str, output_path: str = None, export_formats: list = None, export_dir: str = None) -> pd.DataFrame:
        """
        Run full curation pipeline.
        Args:
            input_path: Path to raw Parquet file
            output_path: Optional path to save curated Parquet
            export_formats: List of export formats (e.g., ['csv', 'excel', 'json'])
            export_dir: Directory for exported files
        Returns:
            Curated DataFrame
        """
        logger.info(f"Loading raw data from {input_path}")
        df = pd.read_parquet(input_path)
        logger.info(f"Loaded {len(df)} raw records")

        # Step 1: Unit Standardization
        logger.info("Step 1: Unit standardization...")
        df = standardize_units(df)
        self.stats['units'] = get_unit_stats(df)
        logger.info(f"Unit stats: {self.stats['units'].to_dict('records')}")

        # Step 2: Structure Cleaning
        logger.info("Step 2: Structure cleaning...")
        df = clean_structures(df, smiles_col='canonical_smiles')
        df = deduplicate_by_structure(df, smiles_col='clean_smiles')
        self.stats['structures'] = get_structure_stats(df)
        logger.info(f"Structure stats: {self.stats['structures']}")

        # Step 3: Assay Parsing
        logger.info("Step 3: Assay parsing...")
        df = parse_assays(df)
        self.stats['assays'] = get_assay_stats(df)
        logger.info(f"Assay stats: {self.stats['assays']}")

        # Step 4: Developability Flags
        logger.info("Step 4: Developability flags...")
        df = flag_developability_batch(df, smiles_col='clean_smiles')
        self.stats['developability'] = get_developability_stats(df)
        logger.info(f"Developability stats: {self.stats['developability']}")

        # Step 5: Ontology Enrichment (NEW - Week 3)
        logger.info("Step 5: Enriching with ontology (BAO, Cellosaurus, readouts)...")
        df = enrich_with_ontology(df)
        self.stats['ontology'] = get_ontology_stats(df)
        logger.info(f"Ontology stats: {self.stats['ontology']}")

        # Final cleanup
        df = df.reset_index(drop=True)

        # Save curated parquet if output path provided
        if output_path:
            from pathlib import Path
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(output_path, index=False)
            logger.info(f"Saved curated data to {output_path}")

        # Export to additional formats if requested
        if export_formats and export_dir:
            logger.info(f"Exporting to formats: {export_formats}")
            from ..export import export_multiple
            export_multiple(df, export_dir, formats=export_formats)
            logger.info(f"Exported to {export_dir}")

        logger.info("Curation pipeline complete")
        return df

def run_curation(input_path: str, output_path: str = None, config: dict = None, export_formats: list = None, export_dir: str = None) -> pd.DataFrame:
    """Convenience function for CLI/script usage."""
    pipeline = CurationPipeline(config)
    return pipeline.run(input_path, output_path, export_formats, export_dir)
