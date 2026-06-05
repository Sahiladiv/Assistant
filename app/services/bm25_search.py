"""
BM25 / Lexical Search Service
──────────────────────────────
Implements keyword-based search using PostgreSQL's built-in full-text search
(tsvector / tsquery) with BM25-style ranking via ts_rank_cd.

This is the lexical half of the hybrid search system, complementing
the semantic (cosine similarity) search.

Setup:
  Requires a GIN index on a tsvector column, created via migration or init_db.
  We use a generated column approach: compute tsvector at query time to avoid
  schema changes, but with a functional GIN index for performance.
"""

import re
import logging
from uuid import UUID
from dataclasses import dataclass

from sqlalchemy import select, func, text, literal_column, cast, String
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.postgresql import TSVECTOR

from app.models.models import Chunk, ImageChunk

logger = logging.getLogger(__name__)


@dataclass
class BM25Result:
    """A single BM25 search result."""
    chunk_id: UUID
    content: str
    page_number: int
    page_number_end: int | None
    section_header: str | None
    chunk_index: int
    token_count: int
    bm25_score: float  # ts_rank_cd score (BM25-approximation)


@dataclass
class BM25ImageResult:
    """A single BM25 search result for images."""
    image_id: UUID
    page_number: int
    image_index: int
    caption: str | None
    section_header: str | None
    description: str | None
    bm25_score: float


def _build_tsquery(query: str) -> str:
    """
    Convert a natural language query into a PostgreSQL tsquery string.

    Strategy:
      - Split into words, remove stopwords / very short tokens
      - Connect with '&' (AND) for precision, but also generate
        an OR variant for recall
      - Use prefix matching (:*) on the last term for partial matches
    """
    # Clean: keep only alphanumeric and spaces
    cleaned = re.sub(r"[^\w\s]", " ", query.lower())
    words = [w.strip() for w in cleaned.split() if len(w.strip()) >= 2]

    if not words:
        return ""

    # Remove common stopwords that PostgreSQL might not handle
    stopwords = {
        "the", "is", "at", "in", "on", "of", "to", "and", "or", "for",
        "it", "an", "as", "by", "be", "do", "no", "so", "if", "we",
        "my", "up", "he", "she", "me", "us", "am", "are", "was", "were",
        "this", "that", "with", "from", "they", "them", "what", "which",
        "how", "does", "did", "has", "have", "had", "not", "but", "can",
    }
    words = [w for w in words if w not in stopwords]

    if not words:
        return ""

    # Strategy: AND query for precision + prefix on last word
    # e.g., "transformer attention mechanism" → "transformer & attention & mechanism:*"
    and_terms = []
    for i, word in enumerate(words):
        if i == len(words) - 1:
            and_terms.append(f"{word}:*")  # prefix match on last word
        else:
            and_terms.append(word)

    return " & ".join(and_terms)


async def bm25_search_chunks(
    query: str,
    db: AsyncSession,
    paper_id: UUID | None = None,
    top_k: int = 20,
) -> list[BM25Result]:
    """
    Full-text search on chunk content using PostgreSQL ts_rank_cd (BM25 approximation).

    ts_rank_cd uses cover density ranking which approximates BM25 behavior:
    it considers proximity of matching terms, term frequency, and document length.
    """
    tsquery_str = _build_tsquery(query)
    if not tsquery_str:
        return []

    # Build separate SQL for with/without paper_id to avoid asyncpg cast issues
    base_sql = """
        SELECT
            id,
            content,
            page_number,
            page_number_end,
            section_header,
            chunk_index,
            token_count,
            ts_rank_cd(
                to_tsvector('english', content),
                plainto_tsquery('english', :raw_query),
                1
            ) AS bm25_score
        FROM chunks
        WHERE
            to_tsvector('english', content) @@ plainto_tsquery('english', :raw_query)
    """

    params: dict = {"raw_query": query, "top_k": top_k}

    if paper_id:
        base_sql += " AND paper_id = :paper_id"
        params["paper_id"] = str(paper_id)

    base_sql += " ORDER BY bm25_score DESC LIMIT :top_k"

    result = await db.execute(text(base_sql), params)
    rows = result.fetchall()

    return [
        BM25Result(
            chunk_id=row.id,
            content=row.content,
            page_number=row.page_number,
            page_number_end=row.page_number_end,
            section_header=row.section_header,
            chunk_index=row.chunk_index,
            token_count=row.token_count,
            bm25_score=float(row.bm25_score),
        )
        for row in rows
    ]


async def bm25_search_images(
    query: str,
    db: AsyncSession,
    paper_id: UUID | None = None,
    top_k: int = 5,
) -> list[BM25ImageResult]:
    """Full-text search on image descriptions + captions."""
    tsquery_str = _build_tsquery(query)
    if not tsquery_str:
        return []

    base_sql = """
        SELECT
            id,
            page_number,
            image_index,
            caption,
            section_header,
            description,
            ts_rank_cd(
                to_tsvector('english', COALESCE(description, '') || ' ' || COALESCE(caption, '')),
                plainto_tsquery('english', :raw_query),
                1
            ) AS bm25_score
        FROM image_chunks
        WHERE
            to_tsvector('english', COALESCE(description, '') || ' ' || COALESCE(caption, ''))
            @@ plainto_tsquery('english', :raw_query)
    """

    params: dict = {"raw_query": query, "top_k": top_k}

    if paper_id:
        base_sql += " AND paper_id = :paper_id"
        params["paper_id"] = str(paper_id)

    base_sql += " ORDER BY bm25_score DESC LIMIT :top_k"

    result = await db.execute(text(base_sql), params)
    rows = result.fetchall()

    return [
        BM25ImageResult(
            image_id=row.id,
            page_number=row.page_number,
            image_index=row.image_index,
            caption=row.caption,
            section_header=row.section_header,
            description=row.description,
            bm25_score=float(row.bm25_score),
        )
        for row in rows
    ]


# ── SQL for GIN index creation (run during init_db) ──

CREATE_FTS_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS ix_chunks_content_fts
ON chunks USING GIN (to_tsvector('english', content));

CREATE INDEX IF NOT EXISTS ix_image_chunks_description_fts
ON image_chunks USING GIN (
    to_tsvector('english', COALESCE(description, '') || ' ' || COALESCE(caption, ''))
);
"""