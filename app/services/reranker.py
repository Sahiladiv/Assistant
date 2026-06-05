"""
Reranking Service
─────────────────
Two-stage reranking pipeline:

1. Reciprocal Rank Fusion (RRF) — merges results from semantic and BM25
   retrieval into a single ranked list without needing score normalization.

2. LLM-based Cross-Encoder Reranking — uses a lightweight LLM call to
   score each candidate chunk's relevance to the query on a 0-10 scale.
   This is optional and only used for top candidates to control cost.

The combination of RRF + cross-encoder reranking gives much better
precision than either retrieval method alone.
"""

import logging
import asyncio
from uuid import UUID
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from app.core.config import get_settings
from app.schemas.schemas import ChunkOut, ImageChunkOut

logger = logging.getLogger(__name__)
settings = get_settings()

_llm_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


@dataclass
class RankedChunk:
    """A chunk with its final composite score after reranking."""
    chunk: ChunkOut
    rrf_score: float = 0.0
    rerank_score: float | None = None  # 0-10 from cross-encoder
    final_score: float = 0.0
    source: str = ""  # "semantic", "bm25", or "both"


@dataclass
class RankedImageChunk:
    """An image chunk with its composite score."""
    image: ImageChunkOut
    rrf_score: float = 0.0
    final_score: float = 0.0
    source: str = ""


# ── Reciprocal Rank Fusion ──

RRF_K = 60  # standard RRF constant (controls how fast ranks decay)


def reciprocal_rank_fusion(
    semantic_results: list[ChunkOut],
    bm25_results: list[dict],  # dicts with at least 'id' and 'content' etc.
    k: int = RRF_K,
) -> list[RankedChunk]:
    """
    Merge semantic and BM25 results using Reciprocal Rank Fusion.

    RRF score for a document d = Σ 1/(k + rank_i(d))
    where rank_i is the rank of d in result list i.

    This elegantly handles the different score scales of cosine similarity
    and BM25 without normalization.
    """
    # Build a map of chunk_id → RankedChunk
    chunk_map: dict[UUID, RankedChunk] = {}

    # Process semantic results
    for rank, chunk in enumerate(semantic_results):
        rrf_contribution = 1.0 / (k + rank + 1)  # rank is 0-indexed
        if chunk.id not in chunk_map:
            chunk_map[chunk.id] = RankedChunk(
                chunk=chunk,
                rrf_score=rrf_contribution,
                source="semantic",
            )
        else:
            chunk_map[chunk.id].rrf_score += rrf_contribution
            chunk_map[chunk.id].source = "both"

    # Process BM25 results
    for rank, bm25_item in enumerate(bm25_results):
        bm25_id = bm25_item["id"]
        rrf_contribution = 1.0 / (k + rank + 1)

        if bm25_id not in chunk_map:
            # Create ChunkOut from BM25 result
            chunk_out = ChunkOut(
                id=bm25_id,
                content=bm25_item["content"],
                page_number=bm25_item["page_number"],
                page_number_end=bm25_item.get("page_number_end"),
                section_header=bm25_item.get("section_header"),
                chunk_index=bm25_item.get("chunk_index", 0),
                token_count=bm25_item.get("token_count", 0),
                similarity=None,  # no cosine similarity for BM25-only results
            )
            chunk_map[bm25_id] = RankedChunk(
                chunk=chunk_out,
                rrf_score=rrf_contribution,
                source="bm25",
            )
        else:
            chunk_map[bm25_id].rrf_score += rrf_contribution
            chunk_map[bm25_id].source = "both"

    # Sort by RRF score descending
    ranked = sorted(chunk_map.values(), key=lambda x: x.rrf_score, reverse=True)

    # Set initial final_score = rrf_score
    for item in ranked:
        item.final_score = item.rrf_score

    return ranked


def reciprocal_rank_fusion_images(
    semantic_results: list[ImageChunkOut],
    bm25_results: list[dict],
    k: int = RRF_K,
) -> list[RankedImageChunk]:
    """RRF for image results."""
    image_map: dict[UUID, RankedImageChunk] = {}

    for rank, img in enumerate(semantic_results):
        rrf = 1.0 / (k + rank + 1)
        if img.id not in image_map:
            image_map[img.id] = RankedImageChunk(
                image=img, rrf_score=rrf, source="semantic"
            )
        else:
            image_map[img.id].rrf_score += rrf
            image_map[img.id].source = "both"

    for rank, bm25_item in enumerate(bm25_results):
        bm25_id = bm25_item["id"]
        rrf = 1.0 / (k + rank + 1)
        if bm25_id not in image_map:
            img_out = ImageChunkOut(
                id=bm25_id,
                page_number=bm25_item["page_number"],
                image_index=bm25_item.get("image_index", 0),
                caption=bm25_item.get("caption"),
                section_header=bm25_item.get("section_header"),
                description=bm25_item.get("description"),
                similarity=None,
            )
            image_map[bm25_id] = RankedImageChunk(
                image=img_out, rrf_score=rrf, source="bm25"
            )
        else:
            image_map[bm25_id].rrf_score += rrf
            image_map[bm25_id].source = "both"

    ranked = sorted(image_map.values(), key=lambda x: x.rrf_score, reverse=True)
    for item in ranked:
        item.final_score = item.rrf_score
    return ranked


# ── LLM Cross-Encoder Reranking ──

_RERANK_SYSTEM_PROMPT = """You are a relevance scorer for a research paper Q&A system.
Given a user query and a text passage from a research paper, rate the passage's 
relevance to answering the query on a scale of 0-10.

Scoring guide:
- 0-1: Completely irrelevant, no connection to the query
- 2-3: Tangentially related but doesn't help answer the query  
- 4-5: Somewhat relevant, contains related concepts but not a direct answer
- 6-7: Relevant, contains useful information for answering the query
- 8-9: Highly relevant, directly addresses the query with specific information
- 10: Perfect match, contains exactly the information needed

Respond with ONLY a single integer (0-10). Nothing else."""


async def _score_single_chunk(query: str, content: str) -> float:
    """Score a single chunk's relevance using the LLM."""
    try:
        response = await _llm_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _RERANK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Query: {query}\n\nPassage: {content[:1500]}",
                },
            ],
            max_tokens=5,
            temperature=0.0,
        )
        score_text = response.choices[0].message.content.strip()
        # Parse the score — handle possible non-numeric responses
        score = float(score_text.split()[0].rstrip("."))
        return max(0.0, min(10.0, score))
    except Exception as e:
        logger.warning(f"Reranking score failed: {e}")
        return 5.0  # neutral fallback


async def llm_rerank(
    query: str,
    ranked_chunks: list[RankedChunk],
    top_n: int = 15,
) -> list[RankedChunk]:
    """
    Apply LLM-based cross-encoder reranking to the top N candidates.

    Only reranks the top candidates to control API costs.
    Combines the RRF score with the LLM relevance score:
      final_score = 0.4 * normalized_rrf + 0.6 * (rerank_score / 10)
    """
    if not ranked_chunks:
        return ranked_chunks

    candidates = ranked_chunks[:top_n]
    remainder = ranked_chunks[top_n:]

    # Score candidates in parallel (batched)
    tasks = [
        _score_single_chunk(query, c.chunk.content) for c in candidates
    ]
    scores = await asyncio.gather(*tasks)

    # Normalize RRF scores to 0-1 range for combining
    max_rrf = max(c.rrf_score for c in candidates) if candidates else 1.0
    min_rrf = min(c.rrf_score for c in candidates) if candidates else 0.0
    rrf_range = max_rrf - min_rrf if max_rrf != min_rrf else 1.0

    for candidate, score in zip(candidates, scores):
        candidate.rerank_score = score
        normalized_rrf = (candidate.rrf_score - min_rrf) / rrf_range
        normalized_rerank = score / 10.0
        # Weighted combination: favor the cross-encoder score
        candidate.final_score = 0.4 * normalized_rrf + 0.6 * normalized_rerank

    # Re-sort candidates by final score
    candidates.sort(key=lambda x: x.final_score, reverse=True)

    # Append remainder (not reranked) at the end
    return candidates + remainder