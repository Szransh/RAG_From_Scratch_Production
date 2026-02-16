# rag_system/chunking/semantic_splitter.py

import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


class SemanticSplitter:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.75):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold

    def split(self, doc: Document) -> List[str]:
        """
        Split document into semantically coherent sections.
        """

        paragraphs = [p.strip() for p in doc.page_content.split("\n") if p.strip()]

        if len(paragraphs) <= 1:
            return [doc.page_content]

        embeddings = self.model.encode(paragraphs)

        sections = []
        current_section = [paragraphs[0]]

        for i in range(1, len(paragraphs)):
            sim = np.dot(embeddings[i-1], embeddings[i]) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )

            if sim < self.threshold:
                sections.append(" ".join(current_section))
                current_section = [paragraphs[i]]
            else:
                current_section.append(paragraphs[i])

        sections.append(" ".join(current_section))

        return sections