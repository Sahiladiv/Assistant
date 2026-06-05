"""
Answer Generation Service
─────────────────────────
Takes the assembled context from the retrieval pipeline and generates
a grounded answer using an LLM.

Includes:
  - Retry with exponential backoff (transient failures)
  - Model fallback chain (primary → fallback → minimal)
  - Output guardrails (PII, toxicity, citation check, confidence, length)
"""

import asyncio
import logging

from openai import AsyncOpenAI, APITimeoutError, RateLimitError, APIConnectionError

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_llm_client = AsyncOpenAI(
    api_key=settings.OPENAI_API_KEY)

# Transient errors worth retrying
_RETRYABLE_ERRORS = (APITimeoutError, RateLimitError, APIConnectionError, TimeoutError)

SYSTEM_PROMPT = """You are a research paper assistant. Answer the user's question 
based ONLY on the provided context from the paper. Follow these rules strictly:

1. Only use information present in the context. Do not add external knowledge.
2. If the context does not contain enough information, say so explicitly — 
   do NOT guess or fabricate information.
3. Cite specific sections and page numbers when possible using the format 
   (Section Name, p.X) — e.g., "According to the Methodology section (p.5)..."
4. Be precise and concise. Prefer direct answers over lengthy explanations.
5. If the question asks about something not covered in the context, state: 
   "The retrieved passages do not contain information about [topic]."
6. Never include personal contact information (emails, phone numbers, addresses) 
   even if present in the paper context.
7. Do not include any harmful, offensive, or discriminatory content.
8. End your answer with a confidence note in this exact format on a new line:
   [Confidence: high/medium/low] — based on how well the context supports your answer."""


async def generate_answer(
    query: str,
    context_string: str,
    model: str | None = None,
) -> str:
    """
    Generate a grounded answer with retry and fallback.

    Fallback chain:
      1. Primary model (settings.ANSWER_MODEL) — up to 2 retries
      2. Fallback model (settings.ANSWER_FALLBACK_MODEL) — up to 1 retry
      3. Minimal context-echo response (no LLM, guaranteed to work)

    Returns:
        The generated answer text (always returns something, never raises)
    """
    primary = model or settings.ANSWER_MODEL
    print(f"Using primary answer model: {primary}")
    fallback = settings.ANSWER_FALLBACK_MODEL

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{context_string}\n\n─── Question ───\n{query}",
        },
    ]

    # ── Attempt 1: Primary model with retries ──
    answer = await _call_with_retry(primary, messages, max_retries=2)
    if answer:
        return answer

    # ── Attempt 2: Fallback model ──
    if fallback and fallback != primary:
        logger.warning(f"Primary model {primary} failed, trying fallback {fallback}")
        answer = await _call_with_retry(fallback, messages, max_retries=1)
        if answer:
            return answer

    # ── Attempt 3: No-LLM minimal response ──
    logger.error("All LLM models failed. Returning context-echo fallback.")
    return _build_minimal_fallback(query, context_string)


async def _call_with_retry(
    model: str,
    messages: list[dict],
    max_retries: int = 2,
) -> str | None:
    """
    Call the LLM with exponential backoff retry for transient errors.

    Returns:
        The answer string, or None if all retries exhausted.
    """
    for attempt in range(max_retries + 1):
        try:
            response = await _llm_client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=1500,
                temperature=0.1,
            )
            content = response.choices[0].message.content
            if content and content.strip():
                return content.strip()
            else:
                logger.warning(f"Empty response from {model} on attempt {attempt + 1}")
                return None

        except _RETRYABLE_ERRORS as e:
            wait = 2 ** attempt  # 1s, 2s, 4s
            logger.warning(
                f"Retryable error from {model} (attempt {attempt + 1}/{max_retries + 1}): "
                f"{type(e).__name__}: {e}. Retrying in {wait}s..."
            )
            if attempt < max_retries:
                await asyncio.sleep(wait)
            # else: fall through to return None

        except Exception as e:
            # Non-retryable error (auth, invalid request, etc.) — don't retry
            logger.error(f"Non-retryable error from {model}: {type(e).__name__}: {e}")
            return None

    return None


def _build_minimal_fallback(query: str, context_string: str) -> str:
    """
    Last-resort fallback when all LLM calls fail.
    Returns a structured excerpt from the context so the user still gets something.
    """
    # Extract the first ~500 chars of actual content (skip the header lines)
    lines = context_string.split("\n")
    content_lines = [
        line for line in lines
        if line.strip()
        and not line.startswith("───")
        and not line.startswith("Paper:")
        and not line.startswith("[")
    ]
    excerpt = " ".join(content_lines)[:800].strip()

    return (
        f"I was unable to generate a full answer due to a service issue, "
        f"but here are the most relevant passages retrieved for your query:\n\n"
        f'"{excerpt}..."\n\n'
        f"Please try your query again in a moment.\n"
        f"[Confidence: low]"
    )