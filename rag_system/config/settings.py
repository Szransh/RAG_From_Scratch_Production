# rag_system/config/settings.py

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):

    # -----------------------------
    # Environment Configuration
    # -----------------------------
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",   # Ignore unknown env variables safely
    )

    # -----------------------------
    # API Keys
    # -----------------------------
    groq_api_key: Optional[str] = Field(default=None)
    openai_api_key: Optional[str] = Field(default=None)

    # -----------------------------
    # LLM Provider
    # -----------------------------
    llm_provider: str = "groq"  # groq | openai | local

    groq_model: str = "llama-3.1-8b-instant"
    groq_temperature: float = 0.0
    groq_max_tokens: int = 1024

    openai_model: str = "gpt-4o-mini"
    local_model: str = "mistral"

    # -----------------------------
    # Embeddings
    # -----------------------------
    embedding_provider: str = "local"  # local | api
    embedding_batch_size: int = 64

    local_embedding_model: str = "all-MiniLM-L6-v2"
    api_embedding_model: str = "text-embedding-3-small"

    # -----------------------------
    # Chunking
    # -----------------------------
    chunk_size: int = 800
    chunk_overlap: int = 150

    # -----------------------------
    # Retrieval
    # -----------------------------
    dense_top_k: int = 20
    sparse_top_k: int = 20
    final_top_k: int = 5
    rrf_k: int = 60

    # -----------------------------
    # Reranking
    # -----------------------------
    use_cross_encoder: bool = True
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # -----------------------------
    # Index Paths
    # -----------------------------
    vector_store_path: str = "./storage/vector_store"
    bm25_store_path: str = "./storage/bm25_store"

    # -----------------------------
    # Safety
    # -----------------------------
    similarity_threshold: float = 0.2


# Instantiate settings
settings = Settings()