"""
Embedding Service
─────────────────
Handles text embedding via OpenAI's API.
Supports batching to stay within rate limits.
"""

import logging
from typing import Optional

from openai import AsyncOpenAI

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

client = AsyncOpenAI(
    api_key=settings.OPENAI_API_KEY
    )

BATCH_SIZE = 100  # OpenAI supports up to 2048 inputs, but we batch for safety


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts, returning vectors in the same order."""
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        try:
            response = await client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch,
                dimensions=settings.EMBEDDING_DIMENSIONS,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        except Exception as e:
            logger.error(f"Embedding API error on batch {i}: {e}")
            # Return zero vectors as fallback so we don't lose chunks
            all_embeddings.extend(
                [[0.0] * settings.EMBEDDING_DIMENSIONS] * len(batch)
            )

    return all_embeddings


async def embed_single(text: str) -> list[float]:
    """Embed a single text string."""
    result = await embed_texts([text])
    return result[0]
