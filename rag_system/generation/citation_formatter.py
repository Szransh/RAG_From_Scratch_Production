# rag_system/generation/citation_formatter.py

from typing import List
from langchain_core.documents import Document


def format_context(docs: List[Document]) -> str:

    formatted = []

    for i, doc in enumerate(docs):
        formatted.append(
            f"[DOC_{i+1} | source={doc.metadata.get('file_name')}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(formatted)