import os
import sys
from importlib.metadata import version as pkg_version

import anthropic
import openai
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core import __version__ as core_version
from langchain_openai import ChatOpenAI
from loguru import logger

load_dotenv()
lg_version = pkg_version("langgraph")

logger.info(f"lc core version: {core_version}")
logger.info(f"lg version: {lg_version}")

LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8033/v1")


def get_llm(provider: str = "anthropic"):
    match provider:
        case "openai":
            return ChatOpenAI(model="gpt-4o-mini", temperature=0)
        case "anthropic":
            return ChatAnthropic(model_name="claude-haiku-4-5-20251001", temperature=0)
        case "local":
            return ChatOpenAI(
                model="local",
                base_url=LLAMA_SERVER_URL,
                api_key="not-needed",
                temperature=0,
            )
        case _:
            raise ValueError(
                f"Unknown provider '{provider}'. Choose: openai, anthropic, local"
            )


def main():
    provider = sys.argv[1] if len(sys.argv) > 1 else "anthropic"
    llm = get_llm(provider)
    logger.info(f"Using provider: {provider}")
    try:
        response = llm.invoke("Who won the football world cup in 1982?")
        logger.info(f"Response: {response.content}")
    except openai.RateLimitError as e:
        logger.error(f"OpenAI quota exceeded: {e}")
    except anthropic.RateLimitError as e:
        logger.error(f"Anthropic quota exceeded: {e}")


if __name__ == "__main__":
    main()
