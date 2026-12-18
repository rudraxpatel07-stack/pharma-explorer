# ChEMBL Curation Pipeline

**Production-grade bioactivity data curation pipeline** — transforms raw ChEMBL data into ML-ready, ontology-tagged, developability-flagged datasets with an interactive Streamlit dashboard.

![Dashboard](docs/dashboard-preview.gif)

---

## 🎯 What It Does

| Input | Output |
|-------|--------|
| Target name (e.g., `EGFR`) | Curated Parquet (84 columns) + CSV/Excel/JSON/SDF/TSV exports |
| ChEMBL bioactivities (58K+ records) | Standardized units (nM/pX), clean structures, assay metadata, developability flags, ontology tags |

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[ChEMBL API] --> B[Ingestion Engine]
    B --> C[Raw Parquet]
    C --> D[Curation Pipeline]
    D --> E[Units (nM/pX)]
    D --> F[Structures (RDKit clean/dedup)]
    D --> G[Assays (cell line, readout, BAO)]
    D --> H[Developability (PAINS, Ro5, solubility...)]
    D --> I[Ontology (BAO, Cellosaurus, readouts)]
    E & F & G & H & I --> J[Curated Parquet]
    J --> K[Export Module]
    K --> L[CSV/Excel/JSON/SDF/TSV]
    J --> M[Streamlit Dashboard]
```

---

## 🚀 Quick Start

### Prerequisites
- Windows/Linux/macOS
- Miniconda/Anaconda

### Install
```bash
# Clone
git clone https://github.com/YOUR_USERNAME/pharma-explorer.git
cd pharma-explorer

# Environment
conda create -n pharma-explorer python=3.11 -y
conda activate pharma-explorer
conda install -c conda-forge -y rdkit pandas pyarrow openpyxl jupyterlab streamlit plotly
pip install chembl_webresource_client pytest

# Run pipeline (example: EGFR)
python -m scripts.ingest_cli --target EGFR --max-records 1000 --output data/raw/EGFR_raw.parquet
python -m scripts.curate_cli --input data/raw/EGFR_raw.parquet \
  --output data/curated/EGFR_curated.parquet \
  --export-formats csv excel json sdf \
  --export-dir data/exports
```

### Launch Dashboard
```bash
streamlit run dashboard/app.py
# Opens http://localhost:8501
```

---

## 📊 Dashboard Features

| Tab | Highlights |
|-----|------------|
| **📊 Overview** | Potency histogram, assay format pie, cell lines, activity type violin plot |
| **📈 SAR Explorer** | Interactive scatter (X/Y/color/size), potency vs developability, top compounds |
| **🔬 Assay Analytics** | Potency by format (box), BAO coverage, format×cell line heatmap, readout methods |
| **🧪 Developability** | **Per-compound radar chart**, structure + properties, dataset developability scatter |
| **📋 Compound Table** | Paginated, column selector, structure images, **export buttons (CSV/Excel/JSON/TSV/SDF)** |

---

## 🧪 Tests

```bash
pytest tests/test_curate.py -v
# 32 tests passing
```

---

## 📦 Output Columns (84 total)

| Category | Columns |
|----------|---------|
| **Potency** | `value_nM`, `pX`, `standard_type`, `standard_relation` |
| **Compound** | `molecule_chembl_id`, `clean_smiles`, `inchikey`, `mol_weight`, `logp`, `tpsa`, `num_hbd`, `num_hba`, `num_rotatable_bonds` |
| **Assay** | `assay_chembl_id`, `assay_format`, `bao_format_id`, `bao_format_label`, `cell_line`, `cellosaurus_id`, `readout_methods_str`, `standard_type` |
| **Developability** | `pains_alert`, `ro5_pass`, `ro5_violations`, `solubility_risk`, `permeability_risk`, `bbb_risk`, `chirality_risk` |
| **Target** | `target_chembl_id`, `target_pref_name`, `target_organism` |

---

## 🎓 MSc Portfolio Value

- **Domain expertise**: ChEMBL, BAO, Cellosaurus, developability assessment
- **Engineering**: Modular pipeline, CLI, tests, checkpoint/resume, schema-driven exports
- **Visualization**: Interactive dashboard with structure rendering, radar charts, SAR plots
- **Reproducibility**: Versioned, tested, documented, deployable

---

## 🔗 Live Demo

> **⚠️ Demo Notice:** This deployment uses sample data for **EGFR only** (60 records) to demonstrate the dashboard functionality. 
> Run the full pipeline locally for any target (BRAF, CDK2, PARP1, etc.) and generate your own curated datasets.

👉 **[Streamlit Dashboard](https://pharma-explorer-h3maj6rtewqg5dsvg8mzp5.streamlit.app)**

---

## 📄 License

MIT — free for academic and commercial use.

---

## 🙏 Acknowledgments

- [ChEMBL](https://www.chembl.org/) — EMBL-EBI
- [RDKit](https://www.rdkit.org/) — Open-source cheminformatics
- [BioAssay Ontology (BAO)](https://github.com/bioassayontology/bao)
- [Cellosaurus](https://web.expasy.org/cellosaurus/)
