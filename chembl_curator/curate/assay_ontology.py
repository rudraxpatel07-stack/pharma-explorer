"""
Assay Ontology Tagger (BAO + Cellosaurus)
Maps free-text assay descriptions to structured ontology terms.
"""
import re
import pandas as pd
from typing import Dict, Optional, List

# BAO (BioAssay Ontology) format mapping
BAO_FORMATS = {
    'biochemical': {
        'bao_id': 'BAO_0000188',
        'label': 'biochemical assay',
        'keywords': ['biochemical', 'enzyme', 'binding', 'kinase', 'in vitro', 'recombinant', 'purified', 'protein']
    },
    'cell-based': {
        'bao_id': 'BAO_0000189',
        'label': 'cell-based assay',
        'keywords': ['cell-based', 'cell', 'proliferation', 'cytotox', 'viability', 'apoptosis', 'reporter', 'transfect', 'express', 'phenotype', 'functional', 'cytotox']
    },
    'ADME': {
        'bao_id': 'BAO_0000191',
        'label': 'ADME assay',
        'keywords': ['ADME', 'metabol', 'CYP', 'permeab', 'solubil', 'protein bind', 'clearance', 'microsom', 'hepatocyte']
    },
    'binding': {
        'bao_id': 'BAO_0000190',
        'label': 'binding assay',
        'keywords': ['binding', 'Kd', 'Ki', 'displacement', 'competition']
    },
    'functional': {
        'bao_id': 'BAO_0000192',
        'label': 'functional assay',
        'keywords': ['functional', 'signaling', 'calcium', 'GTP', 'second messenger']
    }
}

# Common cell lines → Cellosaurus CVCL IDs
CELLOSAURUS_MAP = {
    'HEK293': 'CVCL_0045',
    'HEK-293': 'CVCL_0045',
    'HEK 293': 'CVCL_0045',
    'HEK293T': 'CVCL_0063',
    'CHO': 'CVCL_0218',
    'CHO-K1': 'CVCL_0219',
    'HELA': 'CVCL_0030',
    'HELA-S3': 'CVCL_1922',
    'A549': 'CVCL_0023',
    'MCF7': 'CVCL_0031',
    'MCF-7': 'CVCL_0031',
    'PC3': 'CVCL_0035',
    'PC-3': 'CVCL_0035',
    'HCT116': 'CVCL_0291',
    'HCT-116': 'CVCL_0291',
    'U2OS': 'CVCL_0042',
    'U-2 OS': 'CVCL_0042',
    'SH-SY5Y': 'CVCL_0019',
    'SHSY5Y': 'CVCL_0019',
    'JURKAT': 'CVCL_0367',
    'K562': 'CVCL_0004',
    'HT29': 'CVCL_0320',
    'HT-29': 'CVCL_0320',
    'DU145': 'CVCL_0105',
    'LNCAP': 'CVCL_0398',
    'LNCaP': 'CVCL_0398',
    'VCAP': 'CVCL_0302',
    'VCaP': 'CVCL_0302',
    'SKBR3': 'CVCL_0033',
    'SKBR-3': 'CVCL_0033',
    'MDA-MB-231': 'CVCL_0062',
    'MDA-MB-468': 'CVCL_0419',
    'BT474': 'CVCL_0179',
    'BT-474': 'CVCL_0179',
    'T47D': 'CVCL_0553',
    'ZR75': 'CVCL_1378',
    'ZR-75': 'CVCL_1378',
    'H1975': 'CVCL_1511',
    'HCC827': 'CVCL_1080',
    'PC9': 'CVCL_1236',
    'A375': 'CVCL_0132',
    'SKMEL': 'CVCL_0526',
    'SK-MEL': 'CVCL_0526',
    'MELJUSO': 'CVCL_1380',
    'COLO205': 'CVCL_0188',
    'SW620': 'CVCL_0547',
    'RKO': 'CVCL_0504',
    'LS174T': 'CVCL_0392',
    'HT1080': 'CVCL_0317',
    'U87': 'CVCL_0022',
    'U87MG': 'CVCL_0022',
    'LN229': 'CVCL_0399',
    'SF268': 'CVCL_1633',
    'NB4': 'CVCL_1904',
    'HL60': 'CVCL_0002',
    'HL-60': 'CVCL_0002',
    'THP1': 'CVCL_0006',
    'THP-1': 'CVCL_0006',
    'U937': 'CVCL_0007',
    'KG1': 'CVCL_0374',
    'HEPG2': 'CVCL_0027',
    'HEP-G2': 'CVCL_0027',
    'HUH7': 'CVCL_0336',
    'HUH-7': 'CVCL_0336',
    'PLC': 'CVCL_1889',
    'PLC/PRF/5': 'CVCL_1889',
    'SKHEP1': 'CVCL_0525',
    'SK-HEP-1': 'CVCL_0525',
    'HEP3B': 'CVCL_0182',
    'HEP3B2': 'CVCL_0182',
    'HUH6': 'CVCL_0336',
    'PC12': 'CVCL_0389',
    'NIH3T3': 'CVCL_0594',
    'COS7': 'CVCL_0224',
    'COS-7': 'CVCL_0224',
    'MDCK': 'CVCL_0423',
    'MDCKII': 'CVCL_0424',
    'VERO': 'CVCL_0059',
    'VERO-E6': 'CVCL_0574',
    'BEAS-2B': 'CVCL_0168',
    'NHBE': 'CVCL_2269',
    'SAEC': 'CVCL_2270',
    'HUVEC': 'CVCL_0037',
    'HUVEC-TERT2': 'CVCL_5580',
    'HMVE': 'CVCL_3754',
    'RPMI8226': 'CVCL_1684',
    'NCI-H929': 'CVCL_1329',
    'OPM2': 'CVCL_1458',
    'MM1S': 'CVCL_1410',
    'U266': 'CVCL_1779',
    'OCI-LY1': 'CVCL_1799',
    'OCI-LY3': 'CVCL_1801',
    'OCI-LY7': 'CVCL_1803',
    'OCI-LY10': 'CVCL_1804',
    'RAJI': 'CVCL_0511',
    'NAMALWA': 'CVCL_1723',
    'DAUDI': 'CVCL_0009',
    'JOKO1': 'CVCL_1811',
    'SU-DHL-4': 'CVCL_0537',
    'SU-DHL-6': 'CVCL_1332',
    'LY1': 'CVCL_1333',
    'LY3': 'CVCL_1334',
    'LY7': 'CVCL_1336',
    'LY10': 'CVCL_1337',
}

# Readout method mapping
READOUT_MAP = {
    'fluorescence': ['fluorescence', 'fluorometric', 'fluorimeter', 'FLUOR', 'GFP', 'RFP', 'YFP', 'CFP'],
    'luminescence': ['luminescence', 'luminescent', 'luciferase', 'LUMI', 'ATP'],
    'absorbance': ['absorbance', 'absorbance', 'colorimetric', 'ABS', 'OD', 'OD595', 'OD450', 'OD600'],
    'htrf': ['htrf', 'time-resolved', 'TR-FRET', 'FRET', 'Cisbio'],
    'alphascreen': ['alphascreen', 'ALPHASCREEN', 'AlphaScreen', 'AlphaLISA'],
    'radioactive': ['radioactive', 'radiometric', 'scintillation', 'CPM', 'tritium', '3H', '14C'],
    'electrochemical': ['electrochemical', 'impedance', 'patch clamp'],
    'mass_spec': ['mass spec', 'LC-MS', 'LC/MS', 'MALDI', 'GC-MS'],
    'radioactivity': ['radioactive', 'radiometric', 'scintillation', 'CPM'],
    'fluorescence_polarization': ['fluorescence polarization', 'FP', 'FPOL'],
    'bret': ['BRET', 'bioluminescence resonance'],
    'fret': ['FRET', 'fluorescence resonance'],
    'spr': ['SPR', 'surface plasmon resonance', 'Biacore'],
    'itc': ['ITC', 'isothermal titration calorimetry'],
    'pcr': ['PCR', 'qPCR', 'RT-PCR', 'real-time PCR'],
    'elisa': ['ELISA', 'enzyme-linked immunosorbent'],
    'western': ['western blot', 'immunoblot', 'western'],
    'flow_cytometry': ['flow cytometry', 'FACS', 'fluorescence activated'],
    'microscopy': ['microscopy', 'imaging', 'high content', 'confocal'],
}

def map_bao_format(assay_format: str) -> dict:
    """Map internal assay format to BAO ID."""
    if assay_format in BAO_FORMATS:
        return {
            'bao_format_id': BAO_FORMATS[assay_format]['bao_id'],
            'bao_format_label': BAO_FORMATS[assay_format]['label']
        }
    return {'bao_format_id': 'BAO_0000185', 'bao_format_label': 'assay'}

def map_cell_line(cell_line: str) -> Optional[str]:
    """Map cell line name to Cellosaurus CVCL ID."""
    if not isinstance(cell_line, str):
        return None
    return CELLOSAURUS_MAP.get(cell_line.strip())

def extract_readout_methods(description: str) -> List[str]:
    """Extract all readout methods from assay description."""
    if not isinstance(description, str):
        return []
    
    desc_lower = description.lower()
    found = []
    for method, keywords in READOUT_MAP.items():
        for kw in keywords:
            if kw.lower() in desc_lower:
                found.append(method)
                break
    return found

def parse_assay_ontology(description: str, assay_type: str = '', assay_format: str = '') -> dict:
    """
    Parse assay description and return structured ontology tags.
    """
    result = {
        'bao_format_id': None,
        'bao_format_label': None,
        'cellosaurus_id': None,
        'readout_methods': [],
        'assay_format_confidence': 0
    }
    
    # BAO format
    if assay_format:
        bao = map_bao_format(assay_format)
        result['bao_format_id'] = bao['bao_format_id']
        result['bao_format_label'] = bao['bao_format_label']
    
    # Cell line (would need to be passed separately or extracted)
    # This is a placeholder - actual extraction happens in assays.py
    
    # Readout methods
    if description:
        result['readout_methods'] = extract_readout_methods(description)
    
    return result

def enrich_with_ontology(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich DataFrame with BAO, Cellosaurus, and readout tags.
    Expects columns: assay_format, cell_line, assay_description
    """
    df = df.copy()
    
    # BAO format
    bao_results = df['assay_format'].apply(map_bao_format)
    df['bao_format_id'] = [r['bao_format_id'] for r in bao_results]
    df['bao_format_label'] = [r['bao_format_label'] for r in bao_results]
    
    # Cellosaurus ID
    if 'cell_line' in df.columns:
        df['cellosaurus_id'] = df['cell_line'].apply(map_cell_line)
    
    # Readout methods
    if 'assay_description' in df.columns:
        df['readout_methods'] = df['assay_description'].apply(extract_readout_methods)
        df['readout_methods_str'] = df['readout_methods'].apply(lambda x: '; '.join(x) if x else '')
    
    return df

def get_ontology_stats(df: pd.DataFrame) -> dict:
    """Summary of ontology enrichment."""
    stats = {'total': len(df)}
    
    if 'bao_format_id' in df.columns:
        stats['bao_formats'] = df['bao_format_id'].value_counts().to_dict()
        stats['bao_coverage'] = round(df['bao_format_id'].notna().mean() * 100, 1)
    
    if 'cellosaurus_id' in df.columns:
        stats['cellosaurus_mapped'] = int(df['cellosaurus_id'].notna().sum())
        stats['cellosaurus_coverage'] = round(df['cellosaurus_id'].notna().mean() * 100, 1)
    
    if 'readout_methods' in df.columns:
        all_methods = []
        for methods in df['readout_methods']:
            all_methods.extend(methods)
        stats['readout_methods'] = pd.Series(all_methods).value_counts().to_dict()
        stats['readout_coverage'] = round((df['readout_methods'].apply(len) > 0).mean() * 100, 1)
    
    return stats