import pandas as pd
import time
from .client import ChEMBLClient

BIOACTIVITY_FIELDS = [
    'activity_id', 'standard_value', 'standard_units', 'standard_type',
    'standard_relation', 'pchembl_value', 'molecule_chembl_id',
    'canonical_smiles', 'assay_chembl_id', 'assay_description',
    'assay_type', 'assay_organism', 'confidence_score'
]

def fetch_bioactivities(
    target_id: str,
    client: ChEMBLClient = None,
    limit: int = 1000,
    max_records: int = None
) -> pd.DataFrame:
    """Fetch ALL bioactivities for a target with pagination."""
    if client is None:
        client = ChEMBLClient()

    all_records = []
    offset = 0
    fetched = 0

    while True:
        params = {
            'target_chembl_id': target_id,
            'limit': limit,
            'offset': offset,
            'fields': ','.join(BIOACTIVITY_FIELDS)
        }

        data = client.get("activity", params=params)
        activities = data.get('activities', [])

        if not activities:
            break

        all_records.extend(activities)
        fetched += len(activities)
        print(f"Fetched {fetched} records...", end='\r')

        if max_records and fetched >= max_records:
            all_records = all_records[:max_records]
            break

        page_meta = data.get('page_meta', {})
        if not page_meta.get('next'):
            break

        offset += limit
        time.sleep(0.1)

    print(f"\nFetched {len(all_records)} total records for {target_id}")
    return pd.DataFrame(all_records)
