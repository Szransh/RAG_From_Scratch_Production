# rag_system/ingestion/metadata.py

import uuid
from datetime import datetime
from pathlib import Path
from langchain_core.documents import Document


def enrich_metadata(doc: Document, file_path: Path, file_hash: str) -> Document:
    """
    Attach standardized metadata.
    """

    doc.metadata.update({
        "doc_id": str(uuid.uuid4()),
        "source_path": str(file_path),
        "file_name": file_path.name,
        "file_type": file_path.suffix.lower(),
        "file_hash": file_hash,
        "ingested_at": datetime.utcnow().isoformat()
    })

    return doc