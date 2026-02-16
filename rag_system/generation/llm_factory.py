# rag_system/generation/llm_factory.py

from rag_system.config.settings import settings
from rag_system.generation.groq_llm import GroqLLM
from rag_system.generation.openai_llm import OpenAILLM
from rag_system.generation.local_llm import LocalLLM


def get_llm():

    if settings.llm_provider == "groq":
        return GroqLLM()

    elif settings.llm_provider == "openai":
        return OpenAILLM()

    elif settings.llm_provider == "local":
        return LocalLLM()

    else:
        raise ValueError("Invalid LLM provider")