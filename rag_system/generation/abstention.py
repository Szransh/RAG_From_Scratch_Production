# rag_system/generation/abstention.py

from typing import List
from langchain_core.documents import Document
from rag_system.config.settings import settings


def should_abstain(docs: List[Document]) -> bool:

    if not docs:
        return True

    # If top document similarity too low
    # (Assumes reranked list where strongest match is first)
    top_score = docs[0].metadata.get("rerank_score")

    if top_score is None:
        return False

    return top_score < settings.similarity_threshold