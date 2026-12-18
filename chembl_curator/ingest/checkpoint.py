import pickle
from pathlib import Path
import pandas as pd

class CheckpointManager:
    """Save/resume fetch progress."""

    def __init__(self, checkpoint_dir: str = "data/checkpoints"):
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, target_id: str, records: list, offset: int):
        path = self.dir / f"{target_id}_checkpoint.pkl"
        with open(path, 'wb') as f:
            pickle.dump({'records': records, 'offset': offset}, f)
        print(f"Checkpoint saved: {len(records)} records at offset {offset}")

    def load(self, target_id: str):
        path = self.dir / f"{target_id}_checkpoint.pkl"
        if path.exists():
            with open(path, 'rb') as f:
                data = pickle.load(f)
            print(f"Resumed from checkpoint: {len(data['records'])} records at offset {data['offset']}")
            return data['records'], data['offset']
        return [], 0

    def clear(self, target_id: str):
        path = self.dir / f"{target_id}_checkpoint.pkl"
        if path.exists():
            path.unlink()
            print("Checkpoint cleared")
