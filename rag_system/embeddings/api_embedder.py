# rag_system/embeddings/api_embedder.py

from typing import List
from langchain_openai import OpenAIEmbeddings
from rag_system.embeddings.base import BaseEmbedder
from rag_system.config.settings import settings


class APIEmbedder(BaseEmbedder):

    def __init__(self):
        self.model = OpenAIEmbeddings(model=settings.api_embedding_model)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.model.embed_documents(texts)