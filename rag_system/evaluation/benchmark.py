# rag_system/evaluation/benchmark.py

from rag_system.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
)
from rag_system.evaluation.faithfulness import FaithfulnessScorer


class ResearchBenchmark:

    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator
        self.faithfulness = FaithfulnessScorer()

    def run(self, dataset):

        results = []

        for sample in dataset:

            docs = self.retriever.retrieve(sample.query)
            retrieved_ids = [doc.metadata["chunk_id"] for doc in docs]

            p5 = precision_at_k(retrieved_ids, sample.relevant_chunk_ids, 5)
            r5 = recall_at_k(retrieved_ids, sample.relevant_chunk_ids, 5)
            mrr = mean_reciprocal_rank(retrieved_ids, sample.relevant_chunk_ids)
            ndcg = ndcg_at_k(retrieved_ids, sample.relevant_chunk_ids, 5)

            response = self.generator.answer(sample.query, structured=True)

            faithfulness_score = self.faithfulness.score(
                response["answer"],
                "\n".join([doc.page_content for doc in docs])
            )

            results.append({
                "query": sample.query,
                "precision@5": p5,
                "recall@5": r5,
                "MRR": mrr,
                "nDCG@5": ndcg,
                "faithfulness": faithfulness_score,
                "confidence": response["confidence"],
                "hallucination_risk": response["hallucination_risk"]
            })

        return results