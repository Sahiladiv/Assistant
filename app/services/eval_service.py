"""
RAG Evaluation Service
──────────────────────
Evaluates every query→answer cycle on three axes:

1. Embedding Similarity (retrieval quality)
   - Cosine similarity between query embedding and the answer embedding
   - Higher = answer is semantically aligned with the query

2. Hallucination Rate (LLM-as-Judge)
   - An LLM checks each claim in the answer against the retrieved context
   - Scores 0.0 (fully hallucinated) → 1.0 (fully grounded)
   - Returns a per-claim breakdown

3. Answer Completeness (LLM-as-Judge)
   - An LLM evaluates whether the answer addresses all aspects of the query
   - Scores 0.0 (completely incomplete) → 1.0 (fully complete)
   - Identifies missing aspects

All evaluations are logged to the `eval_logs` table for monitoring,
dashboarding, and regression detection.
"""

import json
import logging
import asyncio
from uuid import UUID
from datetime import datetime, timezone
from dataclasses import dataclass

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.services.embedding_service import embed_texts
from app.models.models import EvalLog

logger = logging.getLogger(__name__)
settings = get_settings()

_llm_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


# ═══════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════

@dataclass
class HallucinationVerdict:
    """Result of hallucination evaluation."""
    score: float              # 0.0 (all hallucinated) → 1.0 (fully grounded)
    total_claims: int
    grounded_claims: int
    hallucinated_claims: int
    details: list[dict]       # per-claim verdicts: {claim, verdict, reasoning}


@dataclass
class CompletenessVerdict:
    """Result of completeness evaluation."""
    score: float              # 0.0 → 1.0
    aspects_identified: int
    aspects_covered: int
    aspects_missing: list[str]
    reasoning: str


@dataclass
class EvalResult:
    """Combined evaluation result for a single query→answer cycle."""
    # Embedding similarity
    query_answer_similarity: float
    avg_chunk_similarity: float     # average similarity of retrieved chunks

    # Hallucination
    hallucination: HallucinationVerdict

    # Completeness
    completeness: CompletenessVerdict

    # Composite
    overall_score: float            # weighted combination


# ═══════════════════════════════════════════
# 1. Embedding Similarity
# ═══════════════════════════════════════════

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


async def compute_embedding_similarity(
    query: str,
    answer: str,
    chunk_similarities: list[float],
) -> tuple[float, float]:
    """
    Compute:
      1. Cosine similarity between query and answer embeddings
      2. Average similarity of the top retrieved chunks

    Returns:
        (query_answer_similarity, avg_chunk_similarity)
    """
    embeddings = await embed_texts([query, answer])
    query_emb, answer_emb = embeddings[0], embeddings[1]

    qa_sim = _cosine_similarity(query_emb, answer_emb)
    avg_chunk_sim = (
        sum(chunk_similarities) / len(chunk_similarities)
        if chunk_similarities
        else 0.0
    )

    return round(qa_sim, 4), round(avg_chunk_sim, 4)


# ═══════════════════════════════════════════
# 2. Hallucination Detection (LLM-as-Judge)
# ═══════════════════════════════════════════

_HALLUCINATION_SYSTEM = """You are an expert fact-checker evaluating whether an AI assistant's 
answer is grounded in the provided source context.

Your task:
1. Break the answer into individual factual claims (statements that can be verified).
   Skip filler phrases, hedging language, and meta-statements like "Based on the context..."
2. For each claim, determine if it is SUPPORTED, NOT_SUPPORTED, or CONTRADICTED by the context.
   - SUPPORTED: The claim can be directly verified from the context.
   - NOT_SUPPORTED: The claim cannot be verified from the context (the information is absent).
   - CONTRADICTED: The context directly contradicts the claim.

Respond ONLY with valid JSON in this exact format:
{
  "claims": [
    {
      "claim": "The model uses a learning rate of 0.001",
      "verdict": "SUPPORTED",
      "reasoning": "Page 5 in Methodology states the learning rate is 0.001"
    },
    {
      "claim": "This outperforms all existing methods",
      "verdict": "NOT_SUPPORTED",
      "reasoning": "The context only compares against 3 baselines, not all existing methods"
    }
  ]
}

If the answer explicitly states that information is not available in the context, 
mark that as SUPPORTED (it's an honest acknowledgment, not a hallucination).
If the answer is empty or is just an error message, return {"claims": []}."""


async def evaluate_hallucination(
    answer: str,
    context: str,
) -> HallucinationVerdict:
    """
    Use an LLM judge to evaluate each claim in the answer against the context.
    """
    if not answer or not context:
        return HallucinationVerdict(
            score=1.0, total_claims=0, grounded_claims=0,
            hallucinated_claims=0, details=[],
        )

    try:
        response = await _llm_client.chat.completions.create(
            model=settings.EVAL_MODEL,
            messages=[
                {"role": "system", "content": _HALLUCINATION_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"─── Source Context ───\n{context[:8000]}\n\n"
                        f"─── Answer to Evaluate ───\n{answer}"
                    ),
                },
            ],
            max_tokens=2000,
            temperature=0.0,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        claims = parsed.get("claims", [])

        if not claims:
            return HallucinationVerdict(
                score=1.0, total_claims=0, grounded_claims=0,
                hallucinated_claims=0, details=[],
            )

        total = len(claims)
        grounded = sum(
            1 for c in claims if c.get("verdict", "").upper() == "SUPPORTED"
        )
        hallucinated = sum(
            1 for c in claims
            if c.get("verdict", "").upper() in ("NOT_SUPPORTED", "CONTRADICTED")
        )
        score = grounded / total if total > 0 else 1.0

        return HallucinationVerdict(
            score=round(score, 4),
            total_claims=total,
            grounded_claims=grounded,
            hallucinated_claims=hallucinated,
            details=claims,
        )

    except Exception as e:
        logger.error(f"Hallucination evaluation failed: {e}")
        return HallucinationVerdict(
            score=-1.0, total_claims=0, grounded_claims=0,
            hallucinated_claims=0,
            details=[{"error": str(e)}],
        )


# ═══════════════════════════════════════════
# 3. Answer Completeness (LLM-as-Judge)
# ═══════════════════════════════════════════

_COMPLETENESS_SYSTEM = """You are an expert evaluator assessing whether an AI answer 
fully addresses all aspects of the user's question, given the available context.

Your task:
1. Identify all distinct aspects/sub-questions the user is asking about.
2. For each aspect, determine if the answer addresses it adequately.
3. Note any aspects that are missing or only partially addressed.
4. Consider that some aspects may genuinely not be answerable from the context — 
   if the answer correctly states this, that counts as addressed.

Respond ONLY with valid JSON in this exact format:
{
  "aspects": [
    {
      "aspect": "What optimization algorithm is used",
      "covered": true,
      "note": "Answer mentions Adam optimizer with specific parameters"
    },
    {
      "aspect": "Training duration",
      "covered": false,
      "note": "Not mentioned in the answer despite being in the context on page 7"
    }
  ],
  "overall_reasoning": "The answer covers the main methodology but misses training details",
  "score": 0.75
}

Score guide:
- 1.0: All aspects fully addressed
- 0.75: Most aspects addressed, minor gaps
- 0.5: About half of the aspects addressed
- 0.25: Major gaps, only partially addresses the question
- 0.0: Does not address the question at all"""


async def evaluate_completeness(
    query: str,
    answer: str,
    context: str,
) -> CompletenessVerdict:
    """
    Use an LLM judge to evaluate how completely the answer addresses the query.
    """
    if not answer or not query:
        return CompletenessVerdict(
            score=0.0, aspects_identified=0, aspects_covered=0,
            aspects_missing=[], reasoning="No answer provided",
        )

    try:
        response = await _llm_client.chat.completions.create(
            model=settings.EVAL_MODEL,
            messages=[
                {"role": "system", "content": _COMPLETENESS_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"─── User Question ───\n{query}\n\n"
                        f"─── Available Context ───\n{context[:6000]}\n\n"
                        f"─── AI Answer ───\n{answer}"
                    ),
                },
            ],
            max_tokens=1500,
            temperature=0.0,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)

        aspects = parsed.get("aspects", [])
        total = len(aspects)
        covered = sum(1 for a in aspects if a.get("covered", False))
        missing = [
            a.get("aspect", "unknown")
            for a in aspects if not a.get("covered", False)
        ]
        score = parsed.get("score", covered / total if total > 0 else 0.0)

        return CompletenessVerdict(
            score=round(float(score), 4),
            aspects_identified=total,
            aspects_covered=covered,
            aspects_missing=missing,
            reasoning=parsed.get("overall_reasoning", ""),
        )

    except Exception as e:
        logger.error(f"Completeness evaluation failed: {e}")
        return CompletenessVerdict(
            score=-1.0, aspects_identified=0, aspects_covered=0,
            aspects_missing=[], reasoning=f"Evaluation error: {e}",
        )


# ═══════════════════════════════════════════
# Full evaluation pipeline
# ═══════════════════════════════════════════

async def evaluate_response(
    query: str,
    answer: str,
    context: str,
    chunk_similarities: list[float],
) -> EvalResult:
    """
    Run all three evaluations in parallel and return combined results.
    """
    # Run all evals concurrently
    sim_task = compute_embedding_similarity(query, answer, chunk_similarities)
    hall_task = evaluate_hallucination(answer, context)
    comp_task = evaluate_completeness(query, answer, context)

    (qa_sim, avg_chunk_sim), hallucination, completeness = await asyncio.gather(
        sim_task, hall_task, comp_task
    )

    # Composite score: weighted average
    # Weight: similarity 20%, groundedness 40%, completeness 40%
    hall_score = max(hallucination.score, 0.0)  # treat -1 errors as 0
    comp_score = max(completeness.score, 0.0)
    overall = 0.2 * qa_sim + 0.4 * hall_score + 0.4 * comp_score

    return EvalResult(
        query_answer_similarity=qa_sim,
        avg_chunk_similarity=avg_chunk_sim,
        hallucination=hallucination,
        completeness=completeness,
        overall_score=round(overall, 4),
    )


# ═══════════════════════════════════════════
# Persist evaluation to database
# ═══════════════════════════════════════════

async def log_evaluation(
    db: AsyncSession,
    paper_id: UUID | None,
    query: str,
    answer: str,
    eval_result: EvalResult,
    pipeline_metadata: dict | None = None,
) -> EvalLog:
    """
    Write the evaluation result to the eval_logs table.
    """
    log_entry = EvalLog(
        paper_id=paper_id,
        query=query,
        answer=answer,
        query_answer_similarity=eval_result.query_answer_similarity,
        avg_chunk_similarity=eval_result.avg_chunk_similarity,
        hallucination_score=eval_result.hallucination.score,
        hallucination_total_claims=eval_result.hallucination.total_claims,
        hallucination_grounded_claims=eval_result.hallucination.grounded_claims,
        hallucination_details=eval_result.hallucination.details,
        completeness_score=eval_result.completeness.score,
        completeness_aspects_identified=eval_result.completeness.aspects_identified,
        completeness_aspects_covered=eval_result.completeness.aspects_covered,
        completeness_missing_aspects=eval_result.completeness.aspects_missing,
        completeness_reasoning=eval_result.completeness.reasoning,
        overall_score=eval_result.overall_score,
        pipeline_metadata=pipeline_metadata,
    )
    db.add(log_entry)
    await db.commit()
    await db.refresh(log_entry)
    return log_entry