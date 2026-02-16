import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np
from langchain_core.documents import Document

from rag_system.config.settings import settings


class DenseFAISSIndex:

    def __init__(self, dim: int):
        self.dim = dim

        # Storage paths
        self.store_path = settings.vector_store_path
        self.index_path = os.path.join(self.store_path, "faiss.index")
        self.meta_path = os.path.join(self.store_path, "documents.pkl")

        # Initialize empty index
        self.index = faiss.IndexFlatIP(dim)
        self.documents: List[Document] = []

    # --------------------------------------------------
    # Add vectors
    # --------------------------------------------------
    def add(self, embeddings: List[List[float]], docs: List[Document]):

        if not embeddings:
            return

        vectors = np.array(embeddings).astype("float32")
        faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.documents.extend(docs)

    # --------------------------------------------------
    # Search
    # --------------------------------------------------
    def search(self, query_vector: List[float], top_k: int) -> List[Tuple[Document, float]]:

        if self.index.ntotal == 0:
            return []

        query = np.array([query_vector]).astype("float32")
        faiss.normalize_L2(query)

        scores, indices = self.index.search(query, top_k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            if idx >= len(self.documents):
                raise IndexError(
                    f"FAISS index out-of-sync: idx={idx}, documents={len(self.documents)}"
                )

            results.append((self.documents[idx], float(score)))

        return results

    # --------------------------------------------------
    # Save
    # --------------------------------------------------
    def save(self):
        os.makedirs(self.store_path, exist_ok=True)

        faiss.write_index(self.index, self.index_path)

        with open(self.meta_path, "wb") as f:
            pickle.dump(self.documents, f)

    # --------------------------------------------------
    # Load
    # --------------------------------------------------
    def load(self):

        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}")

        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(f"Document metadata not found at {self.meta_path}")

        self.index = faiss.read_index(self.index_path)

        with open(self.meta_path, "rb") as f:
            self.documents = pickle.load(f)

        # Integrity check
        if self.index.ntotal != len(self.documents):
            raise ValueError(
                f"Index/document mismatch: "
                f"{self.index.ntotal} vectors vs {len(self.documents)} documents"
            )