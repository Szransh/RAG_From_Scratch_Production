# rag_system/generation/generator.py

from rag_system.generation.llm_factory import get_llm
from rag_system.generation.prompt_builder import build_prompt
from rag_system.generation.citation_formatter import format_context
from rag_system.generation.abstention import should_abstain

from rag_system.evaluation.answer_verifier import AnswerVerifier
from rag_system.evaluation.faithfulness import FaithfulnessScorer
from rag_system.evaluation.confidence import compute_confidence
from rag_system.evaluation.hallucination import compute_hallucination_risk

import re


class RAGGenerator:

    def __init__(self, retriever):
        self.retriever = retriever
        self.llm = get_llm()
        self.verifier = AnswerVerifier()
        self.faithfulness = FaithfulnessScorer()

    # ---------------------------------------------------
    # Utility: Extract citations like [DOC_1]
    # ---------------------------------------------------
    def _extract_citations(self, answer: str):
        return list(set(re.findall(r"\[DOC_\d+\]", answer)))

    # ---------------------------------------------------
    # Standard Answer Mode
    # ---------------------------------------------------
    # def answer(self, query: str, structured: bool = False):

    #     docs = self.retriever.retrieve(query)

    #     # -------------------------
    #     # Abstention Check
    #     # -------------------------
    #     if should_abstain(docs):
    #         response = {
    #             "answer": "I do not have sufficient information in the provided documents.",
    #             "citations": [],
    #             "confidence": 0.0,
    #             "hallucination_risk": 1.0,
    #             "verified": False
    #         }
    #         return response if structured else response["answer"]

    #     # -------------------------
    #     # Build Prompt
    #     # -------------------------
    #     context = format_context(docs)
    #     prompt = build_prompt(query, context)

    #     # -------------------------
    #     # Generate Answer
    #     # -------------------------
    #     answer = self.llm.generate(prompt)

    #     # -------------------------
    #     # Verification
    #     # -------------------------
    #     verified = self.verifier.verify(query, answer, context)

    #     # -------------------------
    #     # Faithfulness Scoring
    #     # -------------------------
    #     faithfulness_score = self.faithfulness.score(answer, context)

    #     # -------------------------
    #     # Retrieval Score
    #     # -------------------------
    #     retrieval_score = docs[0].metadata.get("rerank_score", 0.5)
    #     retrieval_score = max(0.0, min(1.0, retrieval_score))

    #     # -------------------------
    #     # Confidence + Risk
    #     # -------------------------
    #     confidence = compute_confidence(
    #         retrieval_score,
    #         faithfulness_score,
    #         verified
    #     )

    #     hallucination_risk = compute_hallucination_risk(
    #         retrieval_score,
    #         faithfulness_score,
    #         verified
    #     )

    #     citations = self._extract_citations(answer)

    #     result = {
    #         "answer": answer,
    #         "citations": citations,
    #         "confidence": round(confidence, 3),
    #         "hallucination_risk": round(hallucination_risk, 3),
    #         "verified": verified
    #     }

    #     return result if structured else answer
    def answer(self, query: str, structured: bool = False):

        docs = self.retriever.retrieve(query)

        # -------------------------
        # Empty Retrieval Guard
        # -------------------------
        if not docs:
            response = {
                "answer": "No relevant documents found.",
                "citations": [],
                "confidence": 0.0,
                "hallucination_risk": 1.0,
                "verified": False
            }
            return response if structured else response["answer"]

        # -------------------------
        # Abstention Check
        # -------------------------
        if should_abstain(docs):
            response = {
                "answer": "I do not have sufficient information in the provided documents.",
                "citations": [],
                "confidence": 0.0,
                "hallucination_risk": 1.0,
                "verified": False
            }
            return response if structured else response["answer"]

        # -------------------------
        # Build Prompt
        # -------------------------
        context = format_context(docs)
        prompt = build_prompt(query, context)

        # -------------------------
        # Generate Answer
        # -------------------------
        answer = self.llm.generate(prompt)

        # -------------------------
        # Verification
        # -------------------------
        verified = self.verifier.verify(query, answer, context)

        # -------------------------
        # Faithfulness Scoring
        # -------------------------
        faithfulness_score = self.faithfulness.score(answer, context)

        # -------------------------
        # Retrieval Score (Improved)
        # -------------------------
        scores = []
        for doc in docs:
            score = doc.metadata.get("rerank_score") or \
                    doc.metadata.get("retrieval_score") or 0.5
            scores.append(score)

        retrieval_score = sum(scores) / len(scores)
        retrieval_score = max(0.0, min(1.0, retrieval_score))

        # -------------------------
        # Confidence + Risk
        # -------------------------
        confidence = compute_confidence(
            retrieval_score,
            faithfulness_score,
            verified
        )

        hallucination_risk = compute_hallucination_risk(
            retrieval_score,
            faithfulness_score,
            verified
        )

        citations = self._extract_citations(answer)

        result = {
            "answer": answer,
            "citations": citations,
            "confidence": round(confidence, 3),
            "hallucination_risk": round(hallucination_risk, 3),
            "verified": verified
        }

        return result if structured else answer

    # ---------------------------------------------------
    # Streaming Mode
    # ---------------------------------------------------
    def answer_stream(self, query: str):

        docs = self.retriever.retrieve(query)

        if should_abstain(docs):
            yield "I do not have sufficient information in the provided documents."
            return

        context = format_context(docs)
        prompt = build_prompt(query, context)

        for token in self.llm.generate_stream(prompt):
            yield token