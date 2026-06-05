"""
Query Guardrails
────────────────
Pre-processing pipeline that validates and transforms user queries
before they enter the retrieval system.

Pipeline stages:
  1. Input validation & sanitization
  2. Injection attack detection (prompt injection, SQL-like patterns)
  3. Query classification (factual / conceptual / comparative / navigational)
  4. Query expansion & rewriting for better retrieval
  5. Scope detection (which sections are likely relevant)
"""

import re
import logging
from enum import Enum
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_llm_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


# ── Query classification ──

class QueryType(str, Enum):
    FACTUAL = "factual"           # "What learning rate did they use?"
    CONCEPTUAL = "conceptual"     # "How does their attention mechanism work?"
    COMPARATIVE = "comparative"   # "How does method A compare to method B?"
    NAVIGATIONAL = "navigational" # "Show me the results table"
    PROCEDURAL = "procedural"     # "What are the steps in their training pipeline?"
    SUMMARY = "summary"           # "Summarize the paper" / "What is this paper about?"
    INVALID = "invalid"           # Gibberish, attacks, off-topic


class GuardrailVerdict(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    REWRITE = "rewrite"  # allowed but query was transformed


@dataclass
class GuardrailResult:
    """Output of the guardrails pipeline."""
    verdict: GuardrailVerdict
    original_query: str
    processed_query: str          # sanitized / rewritten query for retrieval
    search_queries: list[str]     # possibly multiple queries for multi-facet retrieval
    query_type: QueryType
    target_sections: list[str]    # suggested sections to boost (e.g., ["Methodology", "Results"])
    block_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


# ── Injection / abuse patterns ──

_INJECTION_PATTERNS = [
    # Prompt injection attempts
    r"ignore\s+(all\s+)?previous\s+(instructions?|prompts?|context)",
    r"forget\s+(everything|all|your\s+instructions?)",
    r"you\s+are\s+now\s+a?\s*(new|different)\s*(ai|assistant|model|chatbot)",
    r"system\s*:\s*",
    r"<\s*system\s*>",
    r"\[INST\]",
    r"```\s*system",
    r"act\s+as\s+(if\s+you\s+are|a)\s",
    # SQL injection patterns
    r";\s*(DROP|DELETE|UPDATE|INSERT|ALTER|EXEC)\s",
    r"'\s*(OR|AND)\s+['\d]",
    r"UNION\s+(ALL\s+)?SELECT",
    # Path traversal
    r"\.\./",
    r"\.\.\\",
]

_COMPILED_INJECTION = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

# Content that indicates off-topic or abusive queries
_OFFTOPIC_SIGNALS = [
    r"(write|generate|create)\s+(me\s+)?(a\s+)?(poem|song|story|essay|code|script)",
    r"(what|who)\s+(is|are)\s+(you|your\s+name|your\s+creator)",
    r"(tell\s+me\s+a\s+joke|sing|rap|roleplay)",
]

_COMPILED_OFFTOPIC = [re.compile(p, re.IGNORECASE) for p in _OFFTOPIC_SIGNALS]

# Section targeting keywords → likely relevant sections
_SECTION_KEYWORDS: dict[str, list[str]] = {
    "Introduction": [
        "motivation", "problem statement", "why", "goal", "objective",
        "contribution", "introduce", "overview", "background",
    ],
    "Related Work": [
        "related", "prior work", "previous", "literature", "comparison with other",
        "state of the art", "existing", "baseline",
    ],
    "Methodology": [
        "method", "approach", "how", "algorithm", "architecture", "model",
        "design", "framework", "pipeline", "technique", "procedure",
        "training", "loss function", "objective function", "optimization",
        "hyperparameter", "learning rate", "batch size", "network",
    ],
    "Experiments": [
        "experiment", "setup", "dataset", "benchmark", "implementation",
        "configuration", "hardware", "gpu", "environment",
    ],
    "Results": [
        "result", "performance", "accuracy", "f1", "bleu", "rouge",
        "precision", "recall", "metric", "score", "table", "figure",
        "ablation", "improvement", "outperform", "beat", "sota",
    ],
    "Discussion": [
        "limitation", "weakness", "failure", "error analysis",
        "discussion", "implication", "insight",
    ],
    "Conclusion": [
        "conclusion", "summary", "future work", "takeaway", "key finding",
    ],
    "Abstract": [
        "abstract", "tldr", "tl;dr", "summarize", "overview", "about",
        "what is this paper",
    ],
}


# ── Main guardrails pipeline ──

async def run_guardrails(query: str) -> GuardrailResult:
    """
    Full guardrails pipeline.
    Returns a GuardrailResult with verdict, processed query, and metadata.
    """
    original = query
    warnings: list[str] = []

    # ── Stage 1: Sanitize ──
    query = _sanitize(query)
    if not query or len(query.strip()) < 2:
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCK,
            original_query=original,
            processed_query="",
            search_queries=[],
            query_type=QueryType.INVALID,
            target_sections=[],
            block_reason="Query is empty or too short after sanitization.",
        )

    # ── Stage 2: Injection detection ──
    injection_match = _detect_injection(query)
    if injection_match:
        logger.warning(f"Injection attempt blocked: {injection_match}")
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCK,
            original_query=original,
            processed_query="",
            search_queries=[],
            query_type=QueryType.INVALID,
            target_sections=[],
            block_reason="Query contains disallowed patterns.",
        )

    # ── Stage 3: Off-topic check ──
    if _is_offtopic(query):
        warnings.append("Query appears off-topic for research paper Q&A.")
        # We don't block — just warn. The user might have a legit question.

    # ── Stage 4: Classify query type ──
    query_type = _classify_query(query)

    # ── Stage 5: Detect target sections ──
    target_sections = _detect_target_sections(query)

    # ── Stage 6: Rewrite / expand query ──
    search_queries = await _expand_query(query, query_type)

    processed = search_queries[0] if search_queries else query
    verdict = (
        GuardrailVerdict.REWRITE
        if processed != query
        else GuardrailVerdict.ALLOW
    )

    return GuardrailResult(
        verdict=verdict,
        original_query=original,
        processed_query=processed,
        search_queries=search_queries,
        query_type=query_type,
        target_sections=target_sections,
        warnings=warnings,
    )


# ── Stage implementations ──

def _sanitize(query: str) -> str:
    """Clean up the query string."""
    # Strip excessive whitespace
    query = re.sub(r"\s+", " ", query).strip()
    # Remove null bytes and control characters (keep newlines)
    query = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query)
    # Truncate extremely long queries
    if len(query) > 2000:
        query = query[:2000]
    return query


def _detect_injection(query: str) -> str | None:
    """Check for prompt injection or SQL injection patterns."""
    for pattern in _COMPILED_INJECTION:
        match = pattern.search(query)
        if match:
            return match.group(0)
    return None


def _is_offtopic(query: str) -> bool:
    """Check if query is clearly off-topic for a research paper assistant."""
    return any(p.search(query) for p in _COMPILED_OFFTOPIC)


def _classify_query(query: str) -> QueryType:
    """Rule-based query classification."""
    q = query.lower().strip()

    # Summary-type
    if any(kw in q for kw in [
        "summarize", "summary", "what is this paper about",
        "tl;dr", "tldr", "overview of", "main contribution",
        "key findings", "what does this paper",
    ]):
        return QueryType.SUMMARY

    # Comparative
    if any(kw in q for kw in [
        "compare", "comparison", "versus", " vs ", " vs.",
        "differ", "difference between", "better than", "worse than",
        "advantage over", "outperform",
    ]):
        return QueryType.COMPARATIVE

    # Navigational
    if any(kw in q for kw in [
        "show me", "where is", "find the", "which page",
        "table of", "figure", "diagram", "chart", "graph",
        "which section", "locate",
    ]):
        return QueryType.NAVIGATIONAL

    # Procedural
    if any(kw in q for kw in [
        "step by step", "steps", "how to", "procedure",
        "pipeline", "workflow", "process for", "how do they",
        "how did they", "how is",
    ]):
        return QueryType.PROCEDURAL

    # Conceptual (how/why questions without procedural markers)
    if q.startswith(("how ", "why ", "explain ", "what mechanism",
                     "what approach", "describe ")):
        return QueryType.CONCEPTUAL

    # Default: factual
    return QueryType.FACTUAL


def _detect_target_sections(query: str) -> list[str]:
    """Identify which paper sections are most likely relevant to the query."""
    q = query.lower()
    scores: dict[str, int] = {}

    for section, keywords in _SECTION_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in q)
        if score > 0:
            scores[section] = score

    if not scores:
        return []

    # Return sections sorted by relevance, top 3
    sorted_sections = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [s[0] for s in sorted_sections[:3]]


async def _expand_query(query: str, query_type: QueryType) -> list[str]:
    """
    Expand or rewrite the query for better retrieval coverage.

    For simple factual queries, returns as-is.
    For complex queries, uses an LLM to generate multiple search variants.
    """
    # Simple queries don't need expansion
    if query_type in (QueryType.FACTUAL, QueryType.NAVIGATIONAL):
        return [query]

    # For complex queries, generate search variants via LLM
    try:
        response = await _llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a search query optimizer for a research paper Q&A system. "
                        "Given a user question, generate 2-3 alternative search queries that "
                        "would help find relevant passages in a research paper. Each query "
                        "should target different aspects or phrasings of the same question.\n\n"
                        "Rules:\n"
                        "- Keep each query short and specific (5-15 words)\n"
                        "- Use academic/technical vocabulary\n"
                        "- First query should be closest to the original intent\n"
                        "- Output ONLY the queries, one per line, no numbering or bullets"
                    ),
                },
                {"role": "user", "content": query},
            ],
            max_tokens=200,
            temperature=0.3,
        )
        raw = response.choices[0].message.content.strip()
        variants = [line.strip() for line in raw.split("\n") if line.strip()]
        # Always include the original
        if query not in variants:
            variants.insert(0, query)
        return variants[:4]  # cap at 4 variants
    except Exception as e:
        logger.warning(f"Query expansion failed, using original: {e}")
        return [query]