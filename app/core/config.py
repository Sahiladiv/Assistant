from pydantic_settings import BaseSettings
from functools import lru_cache
from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file

DATABASE_URL="postgresql+asyncpg://postgres:root@localhost:5433/research_rag"

class Settings(BaseSettings):
    # Database
    
    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "local_key")
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = 1536
    VISION_MODEL: str = "gpt-4o-mini"

    # Chunking
    CHUNK_SIZE: int = 600  # target tokens per chunk (500-800 range)
    CHUNK_OVERLAP_PERCENT: int = 15  # 10-20% overlap
    MIN_CHUNK_SIZE: int = 100

    # Upload
    MAX_UPLOAD_SIZE_MB: int = 50
    UPLOAD_DIR: str = "./uploads"

    # Retrieval pipeline
    RERANK_MODEL: str = "gpt-4o-mini"
    QUERY_EXPANSION_MODEL: str = "gpt-4o-mini"
    CONTEXT_MAX_TOKENS: int = 6000

    # Answer generation & evaluation
    ANSWER_MODEL: str = "gpt-4o-mini"
    EVAL_MODEL: str = "gpt-4o-mini"

    # Fallback models for answer generation
    ANSWER_FALLBACK_MODEL: str = "gpt-4.1-mini"
    
    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
