# rag_system/ingestion/hashing.py

import hashlib
from pathlib import Path


def hash_file(file_path: Path) -> str:
    """
    Generate SHA256 hash of file.
    """
    hasher = hashlib.sha256()

    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)

    return hasher.hexdigest()


# rag_system/ingestion/hashing.py

import hashlib


def hash_text(text: str) -> str:
    """
    Hash text safely even if it contains invalid surrogate characters.
    """

    if not isinstance(text, str):
        text = str(text)

    # Replace invalid unicode surrogates safely
    safe_text = text.encode("utf-8", errors="replace")

    return hashlib.sha256(safe_text).hexdigest()