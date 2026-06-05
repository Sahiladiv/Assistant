"""
Dynamic Context Assembly
────────────────────────
Intelligently builds the final context window from reranked retrieval
results. Goes beyond simple "top-K concatenation" by:

1. Token budget management — fits within the LLM's context window
2. Section diversity — ensures coverage across paper sections,
   not just the single most-matched section
3. Chunk contiguity — when adjacent chunks are both retrieved,
   merges them for better coherence
4. Section boosting — uses guardrail hints to upweight target sections
5. Metadata enrichment — wraps each chunk with its provenance info
   (page, section, paper title) for grounded answers

The output is a structured context string ready to be injected into
the LLM prompt, plus metadata for citation support.
"""

import logging
from uuid import UUID
from dataclasses import dataclass, field

import tiktoken

from app.core.config import get_settings
from app.services.reranker import RankedChunk, RankedImageChunk
from app.services.query_guardrails import QueryType

logger = logging.getLogger(__name__)
settings = get_settings()

_tokenizer = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


@dataclass
class ContextBlock:
    """A single block in the assembled context."""
    content: str
    page_number: int
    page_number_end: int | None
    section_header: str | None
    chunk_ids: list[UUID]
    token_count: int
    source_type: str  # "text" or "image"
    relevance_score: float


@dataclass
class AssembledContext:
    """The final assembled context ready for LLM consumption."""
    context_string: str              # formatted text to inject into prompt
    blocks: list[ContextBlock]       # individual blocks with metadata
    total_tokens: int
    sections_covered: list[str]      # which sections are represented
    token_budget_used: float         # fraction of budget used (0-1)
    chunks_included: int
    chunks_dropped: int              # how many were cut due to budget


@dataclass
class AssemblyConfig:
    """Configuration for context assembly."""
    max_tokens: int = 6000               # total token budget for context
    max_chunks: int = 20                 # hard cap on number of chunks
    section_diversity_slots: int = 3     # reserve slots for underrepresented sections
    contiguity_bonus: float = 0.05       # score bonus for adjacent chunks
    section_boost: float = 0.1           # score bonus for target sections
    image_budget_fraction: float = 0.15  # reserve 15% of tokens for image descriptions
    min_relevance_threshold: float = 0.01  # drop chunks below this final score


def assemble_context(
    ranked_chunks: list[RankedChunk],
    ranked_images: list[RankedImageChunk],
    query: str,
    query_type: QueryType,
    target_sections: list[str] | None = None,
    paper_title: str | None = None,
    config: AssemblyConfig | None = None,
) -> AssembledContext:
    """
    Build the final context from reranked results.

    Steps:
      1. Apply section boosting & contiguity bonuses
      2. Reserve budget for images
      3. Greedily select text chunks respecting diversity
      4. Add image descriptions
      5. Merge contiguous chunks
      6. Format with metadata headers
    """
    if config is None:
        config = AssemblyConfig()

    target_sections = target_sections or []

    # ── Step 1: Apply score adjustments ──
    _apply_score_adjustments(ranked_chunks, target_sections, config)

    # Re-sort after adjustments
    ranked_chunks.sort(key=lambda x: x.final_score, reverse=True)

    # Filter by minimum relevance
    ranked_chunks = [
        c for c in ranked_chunks
        if c.final_score >= config.min_relevance_threshold
    ]

    # ── Step 2: Budget allocation ──
    image_budget = int(config.max_tokens * config.image_budget_fraction)
    text_budget = config.max_tokens - image_budget

    # ── Step 3: Select text chunks with section diversity ──
    selected_chunks = _select_with_diversity(
        ranked_chunks, text_budget, config
    )

    # ── Step 4: Select image descriptions ──
    selected_images = _select_images(ranked_images, image_budget)

    # ── Step 5: Merge contiguous chunks ──
    merged_blocks = _merge_contiguous(selected_chunks)

    # ── Step 6: Add image blocks ──
    image_blocks = _build_image_blocks(selected_images)

    # ── Step 7: Order blocks for coherence ──
    all_blocks = _order_blocks(merged_blocks, image_blocks, query_type)

    # ── Step 8: Format the final context string ──
    context_string = _format_context(all_blocks, query, paper_title, query_type)
    total_tokens = _count_tokens(context_string)

    sections_covered = list(set(
        b.section_header for b in all_blocks
        if b.section_header
    ))

    return AssembledContext(
        context_string=context_string,
        blocks=all_blocks,
        total_tokens=total_tokens,
        sections_covered=sections_covered,
        token_budget_used=total_tokens / config.max_tokens,
        chunks_included=len(all_blocks),
        chunks_dropped=len(ranked_chunks) - len(selected_chunks),
    )


# ── Score adjustments ──

def _apply_score_adjustments(
    chunks: list[RankedChunk],
    target_sections: list[str],
    config: AssemblyConfig,
):
    """Apply section boosting and contiguity bonuses."""
    target_set = set(s.lower() for s in target_sections)

    # Build a set of chunk_indices per paper for contiguity detection
    index_set: set[tuple[str, int]] = set()
    for rc in chunks:
        paper_key = str(rc.chunk.id)[:8]  # rough grouping
        index_set.add((paper_key, rc.chunk.chunk_index))

    for rc in chunks:
        # Section boost
        if (
            rc.chunk.section_header
            and rc.chunk.section_header.lower() in target_set
        ):
            rc.final_score += config.section_boost

        # Contiguity bonus: if adjacent chunk is also in results
        paper_key = str(rc.chunk.id)[:8]
        if (
            (paper_key, rc.chunk.chunk_index - 1) in index_set
            or (paper_key, rc.chunk.chunk_index + 1) in index_set
        ):
            rc.final_score += config.contiguity_bonus


# ── Diversity-aware selection ──

def _select_with_diversity(
    ranked: list[RankedChunk],
    token_budget: int,
    config: AssemblyConfig,
) -> list[RankedChunk]:
    """
    Select chunks greedily by score, but reserve slots for
    underrepresented sections to ensure diversity.
    """
    selected: list[RankedChunk] = []
    used_tokens = 0
    section_counts: dict[str, int] = {}
    diversity_reserved: list[RankedChunk] = []

    for rc in ranked:
        if len(selected) >= config.max_chunks:
            break

        chunk_tokens = rc.chunk.token_count or _count_tokens(rc.chunk.content)

        if used_tokens + chunk_tokens > token_budget:
            continue

        section = rc.chunk.section_header or "Unknown"

        # If this section is already well-represented, check if we should
        # reserve the slot for diversity
        if (
            section_counts.get(section, 0) >= 3
            and len(diversity_reserved) < config.section_diversity_slots
            and any(
                s.chunk.section_header != section
                for s in ranked
                if s not in selected and s != rc
            )
        ):
            # Skip for now, might pick up a diverse chunk instead
            diversity_reserved.append(rc)
            continue

        selected.append(rc)
        used_tokens += chunk_tokens
        section_counts[section] = section_counts.get(section, 0) + 1

    # Fill remaining budget with diversity reserves
    for rc in diversity_reserved:
        chunk_tokens = rc.chunk.token_count or _count_tokens(rc.chunk.content)
        if (
            used_tokens + chunk_tokens <= token_budget
            and len(selected) < config.max_chunks
        ):
            selected.append(rc)
            used_tokens += chunk_tokens

    return selected


# ── Image selection ──

def _select_images(
    ranked_images: list[RankedImageChunk],
    token_budget: int,
) -> list[RankedImageChunk]:
    """Select top image descriptions within budget."""
    selected: list[RankedImageChunk] = []
    used_tokens = 0

    for ri in ranked_images:
        desc = ri.image.description or ri.image.caption or ""
        tokens = _count_tokens(desc)
        if used_tokens + tokens > token_budget:
            break
        selected.append(ri)
        used_tokens += tokens

    return selected


# ── Contiguous chunk merging ──

def _merge_contiguous(chunks: list[RankedChunk]) -> list[ContextBlock]:
    """
    If two selected chunks are adjacent (consecutive chunk_index within
    the same section), merge them into a single block for coherence.
    """
    if not chunks:
        return []

    # Sort by section then chunk_index for merge detection
    sorted_chunks = sorted(
        chunks,
        key=lambda c: (c.chunk.section_header or "", c.chunk.chunk_index),
    )

    blocks: list[ContextBlock] = []
    current_group: list[RankedChunk] = [sorted_chunks[0]]

    for i in range(1, len(sorted_chunks)):
        prev = current_group[-1]
        curr = sorted_chunks[i]

        # Check if contiguous: same section and adjacent index
        same_section = (
            prev.chunk.section_header == curr.chunk.section_header
        )
        adjacent = curr.chunk.chunk_index == prev.chunk.chunk_index + 1

        if same_section and adjacent:
            current_group.append(curr)
        else:
            blocks.append(_group_to_block(current_group))
            current_group = [curr]

    # Don't forget the last group
    blocks.append(_group_to_block(current_group))
    return blocks


def _group_to_block(group: list[RankedChunk]) -> ContextBlock:
    """Convert a group of contiguous chunks into a single ContextBlock."""
    merged_content = "\n".join(c.chunk.content for c in group)
    page_start = min(c.chunk.page_number for c in group)
    page_ends = [c.chunk.page_number_end for c in group if c.chunk.page_number_end]
    page_end = max(page_ends) if page_ends else (
        max(c.chunk.page_number for c in group)
        if len(group) > 1 else None
    )
    avg_score = sum(c.final_score for c in group) / len(group)

    return ContextBlock(
        content=merged_content,
        page_number=page_start,
        page_number_end=page_end if page_end != page_start else None,
        section_header=group[0].chunk.section_header,
        chunk_ids=[c.chunk.id for c in group],
        token_count=_count_tokens(merged_content),
        source_type="text",
        relevance_score=avg_score,
    )


# ── Image blocks ──

def _build_image_blocks(images: list[RankedImageChunk]) -> list[ContextBlock]:
    """Convert image results into context blocks."""
    blocks = []
    for ri in images:
        desc = ri.image.description or ""
        caption = ri.image.caption or ""
        content = f"[Figure — Page {ri.image.page_number}]"
        if caption:
            content += f"\nCaption: {caption}"
        if desc:
            content += f"\nDescription: {desc}"

        blocks.append(ContextBlock(
            content=content,
            page_number=ri.image.page_number,
            page_number_end=None,
            section_header=ri.image.section_header,
            chunk_ids=[ri.image.id],
            token_count=_count_tokens(content),
            source_type="image",
            relevance_score=ri.final_score,
        ))
    return blocks


# ── Block ordering ──

def _order_blocks(
    text_blocks: list[ContextBlock],
    image_blocks: list[ContextBlock],
    query_type: QueryType,
) -> list[ContextBlock]:
    """
    Order context blocks for optimal LLM consumption.

    Strategy depends on query type:
    - FACTUAL / NAVIGATIONAL: order by relevance (most relevant first)
    - SUMMARY / CONCEPTUAL: order by document position (page, section)
    - PROCEDURAL: order by document position
    - COMPARATIVE: order by relevance
    """
    all_blocks = text_blocks + image_blocks

    if query_type in (QueryType.SUMMARY, QueryType.CONCEPTUAL, QueryType.PROCEDURAL):
        # Document order — helps LLM follow the paper's narrative
        all_blocks.sort(key=lambda b: (b.page_number, b.section_header or ""))
    else:
        # Relevance order — most relevant first
        all_blocks.sort(key=lambda b: b.relevance_score, reverse=True)

    return all_blocks


# ── Context formatting ──

def _format_context(
    blocks: list[ContextBlock],
    query: str,
    paper_title: str | None,
    query_type: QueryType,
) -> str:
    """
    Format the assembled blocks into a structured context string
    with provenance headers for each block.
    """
    parts: list[str] = []

    # Preamble
    if paper_title:
        parts.append(f'Paper: "{paper_title}"\n')

    parts.append("─── Retrieved Context ───\n")

    for i, block in enumerate(blocks):
        # Build provenance header
        header_parts = []
        if block.section_header:
            header_parts.append(f"Section: {block.section_header}")

        page_str = f"Page {block.page_number}"
        if block.page_number_end:
            page_str = f"Pages {block.page_number}–{block.page_number_end}"
        header_parts.append(page_str)

        if block.source_type == "image":
            header_parts.append("(Figure)")

        header = " │ ".join(header_parts)
        parts.append(f"[{i + 1}] {header}")
        parts.append(block.content)
        parts.append("")  # blank line separator

    parts.append("─── End Context ───")
    return "\n".join(parts)