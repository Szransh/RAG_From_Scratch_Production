# rag_system/ingestion/cleaner.py

import re


def clean_text(text: str) -> str:
    """
    Industrial-grade text cleaning.
    """

    if not text:
        return ""

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Strip edges
    text = text.strip()

    return text


def is_valid_document(text: str, min_length: int = 30) -> bool:
    """
    Filter out empty or junk documents.
    """
    if not text:
        return False
    return len(text.strip()) >= min_length