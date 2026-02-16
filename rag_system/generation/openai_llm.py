# rag_system/generation/openai_llm.py

from langchain_openai import ChatOpenAI
from rag_system.config.settings import settings


class OpenAILLM:

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0,
        )

    def generate(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        return response.content