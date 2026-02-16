import logging
import os

from rag_system.config.logging_config import setup_logging
from rag_system.config.settings import settings

from rag_system.ingestion.loader import load_documents
from rag_system.chunking.splitter import HybridChunker
from rag_system.embeddings.embedder_factory import get_embedder
from rag_system.embeddings.cache import EmbeddingCache

from rag_system.indexing.dense_index import DenseFAISSIndex
from rag_system.indexing.sparse_index import BM25Index

from rag_system.retrieval.hybrid_retriever import HybridRetriever
from rag_system.generation.generator import RAGGenerator

from rag_system.evaluation.telemetry import Telemetry


logger = logging.getLogger(__name__)


# ----------------------------------------------------------
# Build or Load Indexes (Safe + Incremental)
# ----------------------------------------------------------
def build_indexes(data_dir: str):

    logger.info("Loading documents...")
    docs = load_documents(data_dir)

    embedder = get_embedder()

    dense_index = DenseFAISSIndex(dim=384)
    sparse_index = BM25Index()

    index_exists = os.path.exists(dense_index.index_path)

    # ----------------------------
    # Case 1: Load existing index
    # ----------------------------
    if index_exists and not docs:
        logger.info("No new documents detected. Loading existing indexes.")
        dense_index.load()
        sparse_index.load()
        return dense_index, sparse_index, embedder

    # ----------------------------
    # Case 2: Rebuild index
    # ----------------------------
    logger.info("Building index from documents...")

    # If incremental loader skipped everything but index missing,
    # reload all documents manually
    if not docs:
        logger.info("Index missing. Reloading all documents.")
        docs = load_documents(data_dir, force_reload=True)

    chunker = HybridChunker()
    chunks = chunker.chunk_documents(docs)

    if not chunks:
        raise ValueError("No chunks created. Cannot build index.")

    cache = EmbeddingCache()

    embeddings = []
    final_chunks = []

    for chunk in chunks:
        cached = cache.get(chunk.page_content)

        if cached is not None:
            embeddings.append(cached)
        else:
            vector = embedder.embed_texts([chunk.page_content])[0]
            cache.set(chunk.page_content, vector)
            embeddings.append(vector)

        final_chunks.append(chunk)

    dense_index = DenseFAISSIndex(dim=len(embeddings[0]))
    dense_index.add(embeddings, final_chunks)
    dense_index.save()

    sparse_index = BM25Index()
    sparse_index.build(final_chunks)
    sparse_index.save()

    return dense_index, sparse_index, embedder


# ----------------------------------------------------------
# Run RAG
# ----------------------------------------------------------
def run_rag(data_dir: str):

    setup_logging()

    dense_index, sparse_index, embedder = build_indexes(data_dir)

    retriever = HybridRetriever(
        dense_index=dense_index,
        sparse_index=sparse_index,
        embedder=embedder,
    )

    generator = RAGGenerator(retriever)
    telemetry = Telemetry()

    print("\nIndustrial RAG System Ready.\n")

    while True:
        query = input("Ask a question (or 'exit'): ")

        if query.lower() == "exit":
            break

        telemetry.start_timer("total_pipeline")

        # Streaming response
        response = generator.answer(query, structured=True)

        print("\nAnswer:\n")
        print(response["answer"])

        print("\n📊 Evaluation Metrics:")
        print(f"Confidence: {response['confidence']:.3f}")
        print(f"Hallucination Risk: {response['hallucination_risk']:.3f}")
        print(f"Verified: {response['verified']}")

        telemetry.stop_timer("total_pipeline")

        print("\n")
        print(f"⏱ Total time: {telemetry.get('total_pipeline'):.2f}s\n")


if __name__ == "__main__":
    run_rag("data")