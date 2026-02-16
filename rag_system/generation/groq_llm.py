from langchain_groq import ChatGroq
from rag_system.config.settings import settings


class GroqLLM:

    def __init__(self):
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")

        self.llm = ChatGroq(
            model=settings.groq_model,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens,
            api_key=settings.groq_api_key,  # 🔥 IMPORTANT
            streaming=True,
        )

    def generate(self, prompt: str):
        response = self.llm.invoke(prompt)
        return response.content

    def generate_stream(self, prompt: str):
        for chunk in self.llm.stream(prompt):
            if chunk.content:
                yield chunk.content