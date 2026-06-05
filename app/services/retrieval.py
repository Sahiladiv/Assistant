"""
Retrieval Service (v2)
──────────────────────
Full retrieval pipeline orchestrator:

  Query → Guardrails → Hybrid Search (Semantic + BM25) → RRF Fusion
        → LLM Reranking → Dynamic Context Assembly → Response

This replaces the original semantic-only retrieval with the complete
hybrid + reranked + context-assembled pipeline.
"""

import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.models import Chunk, ImageChunk, Paper

from app.services.embedding_service import embed_single, embed_texts
from app.services.query_guardrails import (
    run_guardrails, GuardrailResult, GuardrailVerdict, QueryType,
)
from app.services.bm25_search import (
    bm25_search_chunks, bm25_search_images, BM25Result, BM25ImageResult,
)
from app.services.reranker import (
    reciprocal_rank_fusion, reciprocal_rank_fusion_images,
    llm_rerank, RankedChunk, RankedImageChunk,
)
from app.services.context_assembly import (
    assemble_context, AssembledContext, AssemblyConfig,
)
from app.schemas.schemas import ChunkOut, ImageChunkOut

logger = logging.getLogger(__name__)


# ── Pipeline configuration ──

SEMANTIC_OVERRETRIEVE_FACTOR = 2.5   # retrieve more than top_k, then rerank down
BM25_OVERRETRIEVE_FACTOR = 2.5
RERANK_TOP_N = 15                     # only LLM-rerank the top N candidates


# ── Result container ──

class SearchPipelineResult:
    """Complete result from the search pipeline."""

    def __init__(
        self,
        text_chunks: list[ChunkOut],
        image_chunks: list[ImageChunkOut],
        assembled_context: AssembledContext | None = None,
        guardrail_result: GuardrailResult | None = None,
        pipeline_metadata: dict | None = None,
        blocked: bool = False,
        block_reason: str | None = None,
    ):
        self.text_chunks = text_chunks
        self.image_chunks = image_chunks
        self.assembled_context = assembled_context
        self.guardrail_result = guardrail_result
        self.pipeline_metadata = pipeline_metadata or {}
        self.blocked = blocked
        self.block_reason = block_reason

    @classmethod
    def make_blocked(cls, query: str, guardrail: GuardrailResult) -> "SearchPipelineResult":
        return cls(
            text_chunks=[],
            image_chunks=[],
            blocked=True,
            block_reason=guardrail.block_reason,
            guardrail_result=guardrail,
            pipeline_metadata={"blocked": True, "reason": guardrail.block_reason},
        )


# ── Main search entrypoint ──

async def search_chunks(
    query: str,
    db: AsyncSession,
    paper_id: UUID | None = None,
    top_k: int = 10,
    include_images: bool = True,
    enable_reranking: bool = True,
    enable_guardrails: bool = True,
    context_max_tokens: int = 6000,
) -> SearchPipelineResult:
    """
    Full hybrid retrieval pipeline.

    Returns a SearchPipelineResult with:
      - text_chunks / image_chunks (the reranked, deduplicated results)
      - assembled_context (formatted context string for LLM)
      - guardrail_info (query classification, warnings, etc.)
      - pipeline_metadata (timing, scores, etc.)
    """

    # ── 1. Query Guardrails ──
    if enable_guardrails:
        guardrail = await run_guardrails(query)
        if guardrail.verdict == GuardrailVerdict.BLOCK:
            return SearchPipelineResult.make_blocked(query, guardrail)
        search_query = guardrail.processed_query
        search_queries = guardrail.search_queries
    else:
        guardrail = None
        search_query = query
        search_queries = [query]

    # ── 2. Parallel Hybrid Search ──
    # Over-retrieve to give the reranker more candidates
    semantic_k = int(top_k * SEMANTIC_OVERRETRIEVE_FACTOR)
    bm25_k = int(top_k * BM25_OVERRETRIEVE_FACTOR)

    # Run semantic search for each query variant, then deduplicate
    all_semantic_text: list[ChunkOut] = []
    all_semantic_images: list[ImageChunkOut] = []

    for sq in search_queries:
        query_embedding = await embed_single(sq)
        text_results = await _semantic_search_text(
            db, query_embedding, paper_id, semantic_k
        )
        all_semantic_text.extend(text_results)

        if include_images:
            img_results = await _semantic_search_images(
                db, query_embedding, paper_id, max(semantic_k // 3, 5)
            )
            all_semantic_images.extend(img_results)

    # Deduplicate semantic results (keep highest similarity)
    all_semantic_text = _deduplicate_chunks(all_semantic_text)
    all_semantic_images = _deduplicate_image_chunks(all_semantic_images)

    # Run BM25 search (use original query — BM25 benefits from natural language)
    bm25_text_results = await bm25_search_chunks(
        search_query, db, paper_id, bm25_k
    )
    bm25_image_results: list[BM25ImageResult] = []
    if include_images:
        bm25_image_results = await bm25_search_images(
            search_query, db, paper_id, max(bm25_k // 3, 5)
        )

    # ── 3. Reciprocal Rank Fusion ──
    bm25_text_dicts = [
        {
            "id": r.chunk_id,
            "content": r.content,
            "page_number": r.page_number,
            "page_number_end": r.page_number_end,
            "section_header": r.section_header,
            "chunk_index": r.chunk_index,
            "token_count": r.token_count,
        }
        for r in bm25_text_results
    ]

    bm25_image_dicts = [
        {
            "id": r.image_id,
            "page_number": r.page_number,
            "image_index": r.image_index,
            "caption": r.caption,
            "section_header": r.section_header,
            "description": r.description,
        }
        for r in bm25_image_results
    ]

    ranked_chunks = reciprocal_rank_fusion(all_semantic_text, bm25_text_dicts)
    ranked_images = reciprocal_rank_fusion_images(
        all_semantic_images, bm25_image_dicts
    )

    logger.info(
        f"Hybrid search: {len(all_semantic_text)} semantic + "
        f"{len(bm25_text_results)} BM25 → {len(ranked_chunks)} fused candidates"
    )

    # ── 4. LLM Reranking (optional) ──
    if enable_reranking and ranked_chunks:
        ranked_chunks = await llm_rerank(
            search_query, ranked_chunks, top_n=RERANK_TOP_N
        )
        logger.info(
            f"Reranked top {min(RERANK_TOP_N, len(ranked_chunks))} chunks"
        )

    # ── 5. Dynamic Context Assembly ──
    query_type = guardrail.query_type if guardrail else QueryType.FACTUAL
    target_sections = guardrail.target_sections if guardrail else []

    # Get paper title for context formatting
    paper_title = None
    if paper_id:
        paper = await db.get(Paper, paper_id)
        if paper:
            paper_title = paper.title

    assembly_config = AssemblyConfig(max_tokens=context_max_tokens)
    assembled = assemble_context(
        ranked_chunks=ranked_chunks[:top_k * 2],  # give assembler headroom
        ranked_images=ranked_images,
        query=search_query,
        query_type=query_type,
        target_sections=target_sections,
        paper_title=paper_title,
        config=assembly_config,
    )

    # ── 6. Build final output ──
    final_text = [
        _ranked_to_chunk_out(rc) for rc in ranked_chunks[:top_k]
    ]
    final_images = [
        _ranked_image_to_out(ri) for ri in ranked_images[:max(top_k // 3, 3)]
    ]

    return SearchPipelineResult(
        text_chunks=final_text,
        image_chunks=final_images,
        assembled_context=assembled,
        guardrail_result=guardrail,
        pipeline_metadata={
            "semantic_candidates": len(all_semantic_text),
            "bm25_candidates": len(bm25_text_results),
            "fused_candidates": len(ranked_chunks),
            "reranking_applied": enable_reranking,
            "query_type": query_type.value,
            "search_queries": search_queries,
            "target_sections": target_sections,
            "context_tokens": assembled.total_tokens,
            "context_budget_used": round(assembled.token_budget_used, 2),
            "sections_covered": assembled.sections_covered,
        },
    )


# ── Semantic search (cosine similarity via pgvector) ──

async def _semantic_search_text(
    db: AsyncSession,
    query_embedding: list[float],
    paper_id: UUID | None,
    top_k: int,
) -> list[ChunkOut]:
    """Cosine similarity search on text chunks."""
    distance_expr = Chunk.embedding.cosine_distance(query_embedding)

    stmt = (
        select(
            Chunk.id,
            Chunk.content,
            Chunk.page_number,
            Chunk.page_number_end,
            Chunk.section_header,
            Chunk.chunk_index,
            Chunk.token_count,
            (1 - distance_expr).label("similarity"),
        )
        .where(Chunk.embedding.isnot(None))
        .order_by(distance_expr)
        .limit(top_k)
    )

    if paper_id:
        stmt = stmt.where(Chunk.paper_id == paper_id)

    result = await db.execute(stmt)
    rows = result.all()

    return [
        ChunkOut(
            id=row.id,
            content=row.content,
            page_number=row.page_number,
            page_number_end=row.page_number_end,
            section_header=row.section_header,
            chunk_index=row.chunk_index,
            token_count=row.token_count,
            similarity=round(float(row.similarity), 4),
        )
        for row in rows
    ]


async def _semantic_search_images(
    db: AsyncSession,
    query_embedding: list[float],
    paper_id: UUID | None,
    top_k: int,
) -> list[ImageChunkOut]:
    """Cosine similarity search on image description embeddings."""
    distance_expr = ImageChunk.embedding.cosine_distance(query_embedding)

    stmt = (
        select(
            ImageChunk.id,
            ImageChunk.page_number,
            ImageChunk.image_index,
            ImageChunk.caption,
            ImageChunk.section_header,
            ImageChunk.description,
            (1 - distance_expr).label("similarity"),
        )
        .where(ImageChunk.embedding.isnot(None))
        .order_by(distance_expr)
        .limit(top_k)
    )

    if paper_id:
        stmt = stmt.where(ImageChunk.paper_id == paper_id)

    result = await db.execute(stmt)
    rows = result.all()

    return [
        ImageChunkOut(
            id=row.id,
            page_number=row.page_number,
            image_index=row.image_index,
            caption=row.caption,
            section_header=row.section_header,
            description=row.description,
            similarity=round(float(row.similarity), 4),
        )
        for row in rows
    ]


# ── Deduplication ──

def _deduplicate_chunks(chunks: list[ChunkOut]) -> list[ChunkOut]:
    """Deduplicate by ID, keeping the one with highest similarity."""
    seen: dict[UUID, ChunkOut] = {}
    for c in chunks:
        if c.id not in seen or (c.similarity or 0) > (seen[c.id].similarity or 0):
            seen[c.id] = c
    return list(seen.values())


def _deduplicate_image_chunks(chunks: list[ImageChunkOut]) -> list[ImageChunkOut]:
    seen: dict[UUID, ImageChunkOut] = {}
    for c in chunks:
        if c.id not in seen or (c.similarity or 0) > (seen[c.id].similarity or 0):
            seen[c.id] = c
    return list(seen.values())


# ── Conversion ──

def _ranked_to_chunk_out(rc: RankedChunk) -> ChunkOut:
    out = rc.chunk.model_copy()
    out.similarity = round(rc.final_score, 4)
    return out


def _ranked_image_to_out(ri: RankedImageChunk) -> ImageChunkOut:
    out = ri.image.model_copy()
    out.similarity = round(ri.final_score, 4)
    return out