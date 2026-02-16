# rag_system/chunking/splitter.py

import logging
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from rag_system.chunking.semantic_splitter import SemanticSplitter
from rag_system.chunking.chunk_metadata import enrich_chunk_metadata
from rag_system.config.settings import settings

logger = logging.getLogger(__name__)


class HybridChunker:
    def __init__(self):
        self.semantic_splitter = SemanticSplitter()
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def chunk_document(self, doc: Document) -> List[Document]:
        """
        Perform hybrid chunking:
        1. Semantic segmentation
        2. Recursive splitting for size control
        """

        semantic_sections = self.semantic_splitter.split(doc)

        all_chunks = []
        chunk_counter = 0

        for section in semantic_sections:
            if len(section) <= settings.chunk_size:
                chunk_doc = Document(
                    page_content=section,
                    metadata=doc.metadata.copy()
                )
                chunk_doc = enrich_chunk_metadata(chunk_doc, section, chunk_counter)
                all_chunks.append(chunk_doc)
                chunk_counter += 1
            else:
                split_docs = self.recursive_splitter.create_documents(
                    [section],
                    metadatas=[doc.metadata.copy()]
                )

                for split_doc in split_docs:
                    split_doc = enrich_chunk_metadata(
                        split_doc,
                        split_doc.page_content,
                        chunk_counter
                    )
                    all_chunks.append(split_doc)
                    chunk_counter += 1

        logger.info(f"Created {len(all_chunks)} chunks from document {doc.metadata.get('file_name')}")
        return all_chunks

    def chunk_documents(self, docs: List[Document]) -> List[Document]:
        """
        Chunk entire corpus.
        """

        all_chunks = []

        for doc in docs:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(f"Total chunks created: {len(all_chunks)}")
        return all_chunks