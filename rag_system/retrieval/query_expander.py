from rag_system.generation.llm_factory import get_llm


class MultiQueryExpander:

    def __init__(self):
        self.llm = get_llm()

    def expand(self, query: str):

        prompt = f"""
Generate 3 alternative search queries 
that mean the same as:

{query}

Return each on a new line.
"""

        response = self.llm.generate(prompt)

        queries = [q.strip("- ").strip() for q in response.split("\n") if q.strip()]

        return list(set([query] + queries))