# rag_system/evaluation/hallucination.py

def compute_hallucination_risk(
    retrieval_score: float,
    faithfulness_score: float,
    verified: bool
) -> float:
    """
    Higher value = higher hallucination risk.
    """

    base_risk = 1 - faithfulness_score

    if not verified:
        base_risk += 0.2

    if retrieval_score < 0.3:
        base_risk += 0.2

    return max(0.0, min(1.0, base_risk))