# rag_system/evaluation/metrics.py

import math


def precision_at_k(retrieved_ids, relevant_ids, k):
    retrieved_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant_set)
    return hits / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    retrieved_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant_set)
    return hits / len(relevant_set)


def mean_reciprocal_rank(retrieved_ids, relevant_ids):
    relevant_set = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            return 1 / (rank + 1)
    return 0


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    retrieved_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    dcg = 0
    for i, doc_id in enumerate(retrieved_k):
        if doc_id in relevant_set:
            dcg += 1 / math.log2(i + 2)

    ideal_dcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant_set), k)))

    return dcg / ideal_dcg if ideal_dcg > 0 else 0