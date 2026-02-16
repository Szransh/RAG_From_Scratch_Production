# rag_system/embeddings/local_embedder.py

from typing import List
from sentence_transformers import SentenceTransformer
from rag_system.embeddings.base import BaseEmbedder
from rag_system.config.settings import settings


class LocalEmbedder(BaseEmbedder):

    def __init__(self):
        self.model = SentenceTransformer(settings.local_embedding_model)

    def embed_texts(self, texts):

        cleaned_texts = []

        for t in texts:
            if not isinstance(t, str):
                t = str(t) if t is not None else ""

            # Remove invalid surrogate characters safely
            t = t.encode("utf-8", errors="replace").decode("utf-8")

            cleaned_texts.append(t)

        return self.model.encode(
            cleaned_texts,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )