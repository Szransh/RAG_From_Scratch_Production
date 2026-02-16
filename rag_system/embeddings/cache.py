# rag_system/embeddings/cache.py

import shelve
import hashlib
from typing import List


class EmbeddingCache:

    def __init__(self, path: str = "./storage/embedding_cache"):
        self.path = path

    def _hash(self, text: str) -> str:
 
        if not isinstance(text, str):
            text = str(text)

        # Replace invalid characters safely
        safe_text = text.encode("utf-8", errors="replace")

        return hashlib.sha256(safe_text).hexdigest()

    def get(self, text: str):
        with shelve.open(self.path) as db:
            return db.get(self._hash(text))

    def set(self, text: str, embedding: List[float]):
        with shelve.open(self.path) as db:
            db[self._hash(text)] = embedding