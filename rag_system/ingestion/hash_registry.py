# rag_system/ingestion/hash_registry.py

import json
import os
from pathlib import Path


class FileHashRegistry:

    def __init__(self, path="./storage/file_hashes.json"):
        self.path = path
        self.hashes = self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, "r") as f:
                return json.load(f)
        return {}

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.hashes, f, indent=2)

    def has_changed(self, file_path: Path, current_hash: str) -> bool:
        old_hash = self.hashes.get(str(file_path))
        return old_hash != current_hash

    def update(self, file_path: Path, current_hash: str):
        self.hashes[str(file_path)] = current_hash