# rag_system/generation/prompt_builder.py

def build_prompt(query: str, context: str) -> str:

    return f"""
You are a retrieval-augmented assistant.

Use ONLY the provided documents to answer the question.
Cite sources using [DOC_X] notation.
If the answer is not contained in the documents, say:
"I do not have sufficient information in the provided documents."

Documents:
{context}

Question:
{query}

Answer:
"""