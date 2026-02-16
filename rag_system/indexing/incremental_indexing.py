# rag_system/indexing/incremental_indexing.py

from typing import List
from langchain_core.documents import Document


def filter_new_chunks(existing_docs: List[Document], new_chunks: List[Document]):

    existing_hashes = {
        doc.metadata["chunk_hash"] for doc in existing_docs
    }

    filtered = [
        chunk for chunk in new_chunks
        if chunk.metadata["chunk_hash"] not in existing_hashes
    ]

    return filtered