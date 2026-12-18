"""
Assay Metadata Parsing
Extracts structured info from ChEMBL assay fields:
- assay_type, assay_description, assay_organism
- BAO format classification
- Cell line identification
- Confidence scoring
"""
import re
import pandas as pd

# Common cell lines (extendable)
COMMON_CELL_LINES = {
    'HEK293', 'HEK-293', 'HEK 293', 'CHO', 'CHO-K1', 'HELA', 'HELA-S3',
    'A549', 'MCF7', 'MCF-7', 'PC3', 'PC-3', 'HCT116', 'HCT-116',
    'U2OS', 'U-2 OS', 'SH-SY5Y', 'SHSY5Y', 'JURKAT', 'K562',
    'HT29', 'HT-29', 'DU145', 'LNCAP', 'LNCaP', 'VCAP', 'VCaP',
    'SKBR3', 'SKBR-3', 'MDA-MB-231', 'MDA-MB-468', 'BT474', 'BT-474',
    'T47D', 'ZR75', 'ZR-75', 'H1975', 'H1975', 'HCC827', 'PC9',
    'A375', 'SKMEL', 'SK-MEL', 'MELJUSO', 'COLO205', 'SW620',
    'RKO', 'LS174T', 'HT1080', 'U87', 'U87MG', 'LN229', 'SF268',
    'NB4', 'HL60', 'HL-60', 'THP1', 'THP-1', 'U937', 'KG1',
    'HEPG2', 'HEP-G2', 'HUH7', 'HUH-7', 'PLC', 'PLC/PRF/5',
    'SKHEP1', 'SK-HEP-1', 'HEP3B', 'HEP3B2', 'HUH6',
}

# Readout keywords
READOUT_KEYWORDS = {
    'fluorescence': ['fluorescence', 'fluorometric', 'fluorimeter', 'FLUOR'],
    'luminescence': ['luminescence', 'luminescent', 'luciferase', 'LUMI'],
    'absorbance': ['absorbance', 'absorbance', 'colorimetric', 'ABS', 'OD'],
    'htrf': ['htrf', 'time-resolved', 'TR-FRET', 'FRET'],
    'alphascreen': ['alphascreen', 'ALPHASCREEN', 'AlphaScreen'],
    'radioactive': ['radioactive', 'radiometric', 'scintillation', 'CPM'],
    'electrochemical': ['electrochemical', 'impedance'],
    'mass_spec': ['mass spec', 'LC-MS', 'LC/MS', 'MALDI'],
}

# Assay format patterns
ASSAY_FORMAT_PATTERNS = {
    'biochemical': [
        r'\bbiochemical\b', r'\benzyme\b', r'\bbinding\b', r'\bkinase\b',
        r'\bin vitro\b', r'\brecombinant\b', r'\bpurified\b', r'\bprotein\b'
    ],
    'cell-based': [
        r'\bcell.?based\b', r'\bcell\b', r'\bproliferation\b', r'\bcytotox',
        r'\bviability\b', r'\bapoptosis\b', r'\breporter\b', r'\btransfect\b',
        r'\bexpress\b', r'\bphenotype\b', r'\bfunctional\b', r'\bcytotox\b'
    ],
    'ADME': [
        r'\bADME\b', r'\bmetabol', r'\bCYP\b', r'\bpermeab\b', r'\bsolubil\b',
        r'\bprotein bind\b', r'\bclearance\b', r'\bmicrosom', r'\bhepatocyte\b'
    ],
    'binding': [
        r'\bbinding\b', r'\bKd\b', r'\bKi\b', r'\bdisplacement\b', r'\bcompetition\b'
    ],
}

# BAO format mapping (simplified)
BAO_MAP = {
    'biochemical': 'BAO_0000188',
    'cell-based': 'BAO_0000189',
    'binding': 'BAO_0000190',
    'ADME': 'BAO_0000191',
    'functional': 'BAO_0000192',
}

def extract_cell_line(description: str) -> str:
    """Extract cell line from assay description."""
    if not isinstance(description, str):
        return None
    desc_upper = description.upper()
    for cl in COMMON_CELL_LINES:
        if cl.upper() in desc_upper:
            return cl
    # Try pattern: "in [CELL LINE] cells"
    match = re.search(r'in\s+([A-Z0-9\-]+)\s+cells?', description, re.IGNORECASE)
    if match:
        return match.group(1)
    return None

def extract_readout(description: str) -> str:
    """Extract readout method from description."""
    if not isinstance(description, str):
        return None
    desc_lower = description.lower()
    for readout, keywords in READOUT_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in desc_lower:
                return readout
    return None

def classify_assay_format(description: str, assay_type: str = '') -> str:
    """Classify assay format from description and type."""
    text = f"{description} {assay_type}".lower()

    scores = {}
    for fmt, patterns in ASSAY_FORMAT_PATTERNS.items():
        score = sum(1 for p in patterns if re.search(p, text))
        if score > 0:
            scores[fmt] = score

    if not scores:
        return 'unknown'

    return max(scores, key=scores.get)

def get_bao_format(assay_format: str) -> str:
    """Map assay format to BAO ID."""
    return BAO_MAP.get(assay_format, 'BAO_0000185')  # default: assay

def parse_assays(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse assay metadata.
    Adds: cell_line, readout, assay_format, bao_format, assay_class
    """
    df = df.copy()

    # Ensure required columns exist
    for col in ['assay_description', 'assay_type', 'assay_organism']:
        if col not in df.columns:
            df[col] = ''

    # Extract structured fields
    df['cell_line'] = df['assay_description'].apply(extract_cell_line)
    df['readout'] = df['assay_description'].apply(extract_readout)
    df['assay_format'] = df.apply(
        lambda r: classify_assay_format(r.get('assay_description', ''), r.get('assay_type', '')), axis=1
    )
    df['bao_format'] = df['assay_format'].apply(get_bao_format)

    # High-level class
    def get_class(row):
        fmt = row['assay_format']
        if fmt == 'biochemical':
            return 'biochemical'
        elif fmt == 'cell-based':
            return 'cellular'
        elif fmt == 'ADME':
            return 'ADME'
        elif fmt == 'binding':
            return 'binding'
        return 'other'

    df['assay_class'] = df.apply(get_class, axis=1)

    return df

def get_assay_stats(df: pd.DataFrame) -> dict:
    """Summary of assay parsing."""
    return {
        'total': len(df),
        'with_cell_line': int(df['cell_line'].notna().sum()) if 'cell_line' in df.columns else 0,
        'with_readout': int(df['readout'].notna().sum()) if 'readout' in df.columns else 0,
        'assay_format_counts': df['assay_format'].value_counts().to_dict() if 'assay_format' in df.columns else {},
        'assay_class_counts': df['assay_class'].value_counts().to_dict() if 'assay_class' in df.columns else {},
    }
