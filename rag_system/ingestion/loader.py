# rag_system/ingestion/loader.py

import logging
from pathlib import Path
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
    JSONLoader,
)
from langchain_community.document_loaders.excel import UnstructuredExcelLoader

from rag_system.ingestion.cleaner import clean_text, is_valid_document
from rag_system.ingestion.metadata import enrich_metadata
from rag_system.ingestion.hashing import hash_file

logger = logging.getLogger(__name__)
from rag_system.ingestion.hash_registry import FileHashRegistry
SUPPORTED_LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".csv": CSVLoader,
    ".docx": Docx2txtLoader,
    ".xlsx": UnstructuredExcelLoader,
}


def load_json(file_path: Path) -> List[Document]:
    try:
        loader = JSONLoader(
            file_path=str(file_path),
            jq_schema=".",
            text_content=False,
        )
        return loader.load()
    except Exception as e:
        logger.error(f"JSON load failed: {file_path} | {e}")
        return []


def load_single_file(
    file_path: Path,
    registry: FileHashRegistry,
    force_reload: bool = False
) -> List[Document]:

    try:
        file_hash = hash_file(file_path)

        # ✅ Incremental Check
        if not force_reload and not registry.has_changed(file_path, file_hash):
            logger.info(f"Skipping unchanged file: {file_path}")
            return []

        suffix = file_path.suffix.lower()

        if suffix == ".json":
            docs = load_json(file_path)
        elif suffix in SUPPORTED_LOADERS:
            loader_class = SUPPORTED_LOADERS[suffix]
            loader = loader_class(str(file_path))
            docs = loader.load()
        else:
            logger.warning(f"Unsupported file skipped: {file_path}")
            return []

        processed_docs = []

        for doc in docs:
            doc.page_content = clean_text(doc.page_content)

            if not is_valid_document(doc.page_content):
                continue

            enriched_doc = enrich_metadata(doc, file_path, file_hash)
            processed_docs.append(enriched_doc)

        # ✅ Update registry only if processed
        registry.update(file_path, file_hash)

        logger.info(f"Processed {len(processed_docs)} docs from {file_path}")
        return processed_docs

    except Exception as e:
        logger.error(f"Failed to process {file_path} | {e}")
        return []


# ----------------------------
# Parallel Ingestion Pipeline
# ----------------------------

def load_documents(data_dir: str, max_workers: int = 6, force_reload: bool = False) -> List[Document]:
    """
    Parallelized ingestion pipeline with incremental hashing.
    """

    data_path = Path(data_dir).resolve()

    if not data_path.exists():
        raise FileNotFoundError(f"Directory not found: {data_path}")

    files = [f for f in data_path.glob("**/*") if f.is_file()]
    logger.info(f"Discovered {len(files)} files")

    registry = FileHashRegistry()

    all_docs = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(load_single_file, f, registry,force_reload): f
            for f in files
        }

        for future in as_completed(futures):
            docs = future.result()
            all_docs.extend(docs)

    # Save registry once after processing
    registry.save()

    logger.info(f"Total new/updated documents loaded: {len(all_docs)}")
    return all_docs