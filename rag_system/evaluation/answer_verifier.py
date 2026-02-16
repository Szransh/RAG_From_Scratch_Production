from rag_system.generation.llm_factory import get_llm


class AnswerVerifier:

    def __init__(self):
        self.llm = get_llm()

    def verify(self, question: str, answer: str, context: str):

        prompt = f"""
Question:
{question}

Answer:
{answer}

Context:
{context}

Is the answer fully supported by the context?
Reply only YES or NO.
"""

        response = self.llm.generate(prompt)

        return "YES" in response.upper()