import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8033/v1")


def get_llm(provider: str = "anthropic"):
    match provider:
        case "openai":
            return init_chat_model(
                model="gpt-4o-mini", model_provider="openai", temperature=0
            )
        case "anthropic":
            return init_chat_model(
                model="claude-haiku-4-5-20251001",
                model_provider="anthropic",
                temperature=0.2,
            )
        case "local":
            return init_chat_model(
                model="local",
                model_provider="openai",
                base_url=LLAMA_SERVER_URL,
                api_key="not-needed",
                temperature=0,
            )
        case _:
            raise ValueError(
                f"Unknown provider '{provider}'. Choose: openai, anthropic, local"
            )


def get_embeddings(provider: str = "local"):
    match provider:
        case "local":
            return HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        case "openai":
            from langchain_openai.embeddings import OpenAIEmbeddings

            return OpenAIEmbeddings(model="text-embedding-3-small")
        case _:
            raise ValueError(
                f"Unknown embeddings provider '{provider}'. Choose: local, openai"
            )


llm = get_llm(sys.argv[1] if len(sys.argv) > 1 else "anthropic")
embeddings_model = get_embeddings()
