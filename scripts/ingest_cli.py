#!/usr/bin/env python3
import argparse
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from chembl_curator.ingest.client import ChEMBLClient
from chembl_curator.ingest.search import search_targets
from chembl_curator.ingest.fetch import fetch_bioactivities, BIOACTIVITY_FIELDS
from chembl_curator.ingest.checkpoint import CheckpointManager

def main():
    parser = argparse.ArgumentParser(description="Fetch ChEMBL bioactivities for a target")
    parser.add_argument("--target", required=True, help="Target keyword (e.g., EGFR) or ChEMBL ID (e.g., CHEMBL203)")
    parser.add_argument("--out-dir", default="data/raw", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--max-records", type=int, help="Limit records for testing")
    args = parser.parse_args()

    client = ChEMBLClient()
    if args.target.startswith("CHEMBL"):
        target_id = args.target
    else:
        print(f"Searching for target: {args.target}")
        results = search_targets(args.target, client)
        if results.empty:
            print(f"No targets found for '{args.target}'")
            return
        target_id = results.iloc[0]['target_chembl_id']
        print(f"Using {target_id} ({results.iloc[0]['pref_name']})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CheckpointManager()

    print(f"Fetching bioactivities for {target_id}...")
    if args.resume:
        records, offset = checkpoint.load(target_id)
    else:
        records, offset = [], 0
        checkpoint.clear(target_id)

    limit = 1000
    fetched = len(records)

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

        records.extend(activities)
        fetched += len(activities)
        print(f"Fetched {fetched} records...", end='\r')

        if args.max_records and fetched >= args.max_records:
            records = records[:args.max_records]
            break

        page_meta = data.get('page_meta', {})
        if not page_meta.get('next'):
            break

        offset += limit
        checkpoint.save(target_id, records, offset)
        import time
        time.sleep(0.1)

    df = pd.DataFrame(records)
    out_path = out_dir / f"{target_id}_bioactivities.parquet"
    df.to_parquet(out_path, index=False)
    checkpoint.clear(target_id)
    print(f"\n✅ Saved {len(df)} records to {out_path}")

if __name__ == "__main__":
    main()
