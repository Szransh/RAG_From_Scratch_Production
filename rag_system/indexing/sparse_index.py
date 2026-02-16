# rag_system/indexing/sparse_index.py

from rank_bm25 import BM25Okapi
from typing import List
from langchain_core.documents import Document
import pickle
import os


class BM25Index:

    def __init__(self, index_path: str = "./storage/bm25.pkl"):
        self.index_path = index_path
        self.documents: List[Document] = []
        self.bm25 = None

    def _tokenize(self, text: str):
        return text.lower().split()

    def build(self, docs: List[Document]):
        self.documents = docs
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int):

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        return [(self.documents[i], float(score)) for i, score in ranked]

    def save(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

        with open(self.index_path, "wb") as f:
            pickle.dump((self.documents, self.bm25), f)

    def load(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, "rb") as f:
                self.documents, self.bm25 = pickle.load(f)