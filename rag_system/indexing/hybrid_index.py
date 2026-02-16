# rag_system/indexing/hybrid_index.py

from typing import List, Tuple
from collections import defaultdict
from langchain_core.documents import Document
from rag_system.config.settings import settings


def reciprocal_rank_fusion(
    dense_results: List[Tuple[Document, float]],
    sparse_results: List[Tuple[Document, float]],
    k: int = None
):

    if k is None:
        k = settings.rrf_k

    scores = defaultdict(float)
    doc_map = {}

    for rank, (doc, _) in enumerate(dense_results):
        scores[doc.metadata["chunk_id"]] += 1 / (k + rank)
        doc_map[doc.metadata["chunk_id"]] = doc

    for rank, (doc, _) in enumerate(sparse_results):
        scores[doc.metadata["chunk_id"]] += 1 / (k + rank)
        doc_map[doc.metadata["chunk_id"]] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    fused_results = [doc_map[doc_id] for doc_id, _ in ranked]

    return fused_results