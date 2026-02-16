# rag_system/reranking/cross_encoder.py

from typing import List
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from rag_system.config.settings import settings


class CrossEncoderReranker:

    def __init__(self):
        self.model = CrossEncoder(settings.cross_encoder_model)
    def rerank(self, query: str, docs):

        if not docs:
            return docs

        # Ensure query is clean string
        if not isinstance(query, str):
            query = str(query)

        query = query.encode("utf-8", errors="replace").decode("utf-8")

        pairs = []

        for doc in docs:
            text = doc.page_content

            if not isinstance(text, str):
                text = str(text) if text is not None else ""

            text = text.encode("utf-8", errors="replace").decode("utf-8")

            pairs.append((query, text))

        scores = self.model.predict(pairs)

        for doc, score in zip(docs, scores):
            doc.metadata["rerank_score"] = float(score)

        # Sort descending
        docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)

        return docs