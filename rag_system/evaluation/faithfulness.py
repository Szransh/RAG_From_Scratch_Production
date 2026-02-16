# rag_system/evaluation/faithfulness.py

from sentence_transformers import SentenceTransformer
import numpy as np


class FaithfulnessScorer:

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def score(self, answer: str, context: str):

        answer_vec = self.model.encode(answer)
        context_vec = self.model.encode(context)

        similarity = np.dot(answer_vec, context_vec) / (
            np.linalg.norm(answer_vec) * np.linalg.norm(context_vec)
        )

        return float(similarity)