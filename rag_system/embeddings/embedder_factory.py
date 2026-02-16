# rag_system/embeddings/embedder_factory.py

from rag_system.config.settings import settings
from rag_system.embeddings.local_embedder import LocalEmbedder
from rag_system.embeddings.api_embedder import APIEmbedder


def get_embedder():

    if settings.embedding_provider == "local":
        return LocalEmbedder()

    elif settings.embedding_provider == "api":
        return APIEmbedder()

    else:
        raise ValueError("Invalid embedding provider")