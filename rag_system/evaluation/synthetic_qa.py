# rag_system/evaluation/synthetic_qa.py

from rag_system.generation.llm_factory import get_llm


def generate_synthetic_dataset(chunks, num_samples=10):

    llm = get_llm()
    dataset = []

    for chunk in chunks[:num_samples]:

        prompt = f"""
Generate one factual question answerable from:

{chunk.page_content}

Return format:
Q:
A:
"""

        response = llm.generate(prompt)

        dataset.append({
            "query": response.split("A:")[0].replace("Q:", "").strip(),
            "expected_answer": response.split("A:")[-1].strip(),
            "relevant_chunk_ids": [chunk.metadata["chunk_id"]]
        })

    return dataset