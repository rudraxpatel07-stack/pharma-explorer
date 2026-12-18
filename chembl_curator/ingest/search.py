import pandas as pd
from .client import ChEMBLClient

def search_targets(query: str, client: ChEMBLClient = None) -> pd.DataFrame:
    """
    Search ChEMBL targets by keyword.
    Returns DataFrame prioritized: human SINGLE PROTEIN > exact name match > others.
    """
    if client is None:
        client = ChEMBLClient()

    results = client.get("target/search", params={"q": query})

    # Normalize response to list of target dicts
    if isinstance(results, dict):
        targets_list = results.get('targets', results.get('target', []))
    elif isinstance(results, list):
        targets_list = results
    else:
        targets_list = []

    if not targets_list:
        return pd.DataFrame(columns=['target_chembl_id', 'pref_name', 'organism', 'target_type'])

    df = pd.DataFrame(targets_list)
    cols = ['target_chembl_id', 'pref_name', 'organism', 'target_type']
    available = [c for c in cols if c in df.columns]
    df = df[available].copy()

    # Prioritization logic
    if not df.empty:
        df['_priority'] = 0

        # 1. Human proteins first
        if 'organism' in df.columns:
            df.loc[df['organism'].str.contains('Homo sapiens', case=False, na=False), '_priority'] += 100

        # 2. Single proteins (not complexes/fragments)
        if 'target_type' in df.columns:
            df.loc[df['target_type'] == 'SINGLE PROTEIN', '_priority'] += 50

        # 3. Exact name match
        if 'pref_name' in df.columns:
            df.loc[df['pref_name'].str.upper() == query.upper(), '_priority'] += 200

        # 4. Prefer main isoform (shortest ID usually)
        if 'target_chembl_id' in df.columns:
            df['_id_len'] = df['target_chembl_id'].str.len()
            df = df.sort_values(['_priority', '_id_len'], ascending=[False, True])
        else:
            df = df.sort_values('_priority', ascending=False)

        df = df.drop(columns=['_priority', '_id_len']).reset_index(drop=True)

    return df[cols] if available else pd.DataFrame(columns=cols)

def get_target_by_id(target_id: str, client: ChEMBLClient = None) -> dict:
    if client is None:
        client = ChEMBLClient()
    return client.get(f"target/{target_id}")
