# rag_system/retrieval/hybrid_retriever.py

from typing import List
from langchain_core.documents import Document

from rag_system.indexing.hybrid_index import reciprocal_rank_fusion
from rag_system.reranking.cross_encoder import CrossEncoderReranker
from rag_system.retrieval.query_expander import MultiQueryExpander
from rag_system.config.settings import settings


class HybridRetriever:

    def __init__(self, dense_index, sparse_index, embedder):
        self.dense_index = dense_index
        self.sparse_index = sparse_index
        self.embedder = embedder

        self.expander = MultiQueryExpander()
        self.reranker = (
            CrossEncoderReranker()
            if settings.use_cross_encoder
            else None
        )

    def retrieve(self, query: str) -> List[Document]:
        """
        Full hybrid retrieval pipeline:

        1. Multi-query expansion
        2. Dense retrieval
        3. Sparse retrieval
        4. Reciprocal Rank Fusion
        5. Cross-encoder reranking
        6. Return top-k documents
        """

        # --------------------------------
        # Step 1 — Multi-Query Expansion
        # --------------------------------
        expanded_queries = self.expander.expand(query)

        dense_results = []
        sparse_results = []

        # --------------------------------
        # Step 2 — Dense + Sparse Retrieval
        # --------------------------------
        for q in expanded_queries:

            # Dense
            query_vector = self.embedder.embed_texts([q])[0]
            dense_hits = self.dense_index.search(
                query_vector,
                settings.dense_top_k
            )
            dense_results.extend(dense_hits)

            # Sparse
            sparse_hits = self.sparse_index.search(
                q,
                settings.sparse_top_k
            )
            sparse_results.extend(sparse_hits)

        # --------------------------------
        # Step 3 — Deduplicate by chunk_id
        # --------------------------------
        def deduplicate(results):
            seen = set()
            unique = []
            for doc, score in results:
                chunk_id = doc.metadata.get("chunk_id")
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    unique.append((doc, score))
            return unique

        dense_results = deduplicate(dense_results)
        sparse_results = deduplicate(sparse_results)

        # --------------------------------
        # Step 4 — Reciprocal Rank Fusion
        # --------------------------------
        fused_docs = reciprocal_rank_fusion(
            dense_results,
            sparse_results
        )

        # Limit candidate pool before reranking
        fused_docs = fused_docs[: settings.dense_top_k]

        # --------------------------------
        # Step 5 — Cross-Encoder Reranking
        # --------------------------------
        if self.reranker and fused_docs:
            fused_docs = self.reranker.rerank(query, fused_docs)

        # --------------------------------
        # Step 6 — Final Top-K
        # --------------------------------
        final_docs = fused_docs[: settings.final_top_k]

        return final_docs