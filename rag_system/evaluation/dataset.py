# rag_system/evaluation/dataset.py

from dataclasses import dataclass
from typing import List


@dataclass
class EvaluationSample:
    query: str
    relevant_chunk_ids: List[str]
    expected_answer: str