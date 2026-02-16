# rag_system/evaluation/confidence.py

def compute_confidence(
    retrieval_score: float,
    faithfulness_score: float,
    verified: bool
) -> float:
    """
    Compute overall confidence score between 0 and 1.
    """

    verification_bonus = 0.1 if verified else -0.2

    score = (
        0.5 * retrieval_score +
        0.4 * faithfulness_score +
        verification_bonus
    )

    return max(0.0, min(1.0, score))