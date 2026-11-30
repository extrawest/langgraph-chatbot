from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph_chatbot.config import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        max_retries=1,
    )
