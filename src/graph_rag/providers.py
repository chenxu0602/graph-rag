from openai import api_key
import os, sys
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.openai import OpenAIModel
import openai
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv
from loguru import logger
from pathlib import Path
from functools import lru_cache

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'

load_dotenv(ROOT_DIR / '.env')

logger.remove()

logger.add(
    sink=sys.stdout,
    format='<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | '
           '<level>{level}</level> | '
           '<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | '
           '<level>{message}</level>',
    level='INFO',
)


def get_llm_model(
    model_choice: str | None = None,
) -> OpenAIModel:

    llm_choice = model_choice or os.environ.get('LLM_CHOICE', 'llama3.1')
    base_url = os.environ.get('LLM_BASE_URL', 'http://localhost:11434/v1')
    api_key = os.environ.get('LLM_API_KEY', None)

    logger.info(f'LLM Choice: {llm_choice}')
    logger.info(f'LLM Base URL: {base_url}')
    logger.info(f'LLM API Key: {api_key}')

    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    return OpenAIModel(llm_choice, provider=provider)


def get_embedding_client() -> openai.AsyncOpenAI:

    base_url = os.environ.get('EMBEDDING_BASE_URL', 'http://localhost:11434/v1')
    api_key = os.environ.get('EMBEDDING_API_KEY', 'abc')

    logger.info(f'Embedding Base URL: {base_url}')
    logger.info(f'Embedding API Key: {api_key}')

    return AsyncOpenAI(base_url=base_url, api_key=api_key)


@lru_cache(None)
def get_embedding_model() -> str:

    return os.environ.get('EMBEDDING_MODEL', 'mxbai-embed-large')


@lru_cache(None)
def get_ingestion_model() -> OpenAIModel:

    ingestion_choice = os.environ.get('INGESTION_CHOICE', 'llama3.1')

    if not ingestion_choice:
        return get_llm_model()

    return get_llm_model(model_choice=ingestion_choice)