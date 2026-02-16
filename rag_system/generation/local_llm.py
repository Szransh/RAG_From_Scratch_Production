# rag_system/generation/local_llm.py

from langchain_community.chat_models import ChatOllama
from rag_system.config.settings import settings


class LocalLLM:

    def __init__(self):
        self.llm = ChatOllama(model=settings.local_model)

    def generate(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        return response.content