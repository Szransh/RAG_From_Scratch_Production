# rag_system/chunking/chunk_metadata.py

import uuid
from langchain_core.documents import Document
from rag_system.ingestion.hashing import hash_text


def enrich_chunk_metadata(doc: Document, chunk_text: str, chunk_index: int) -> Document:
    """
    Attach chunk-level metadata.
    """

    chunk_hash = hash_text(chunk_text)

    doc.metadata.update({
        "chunk_id": str(uuid.uuid4()),
        "chunk_index": chunk_index,
        "chunk_hash": chunk_hash,
        "chunk_length": len(chunk_text),
    })

    return doc