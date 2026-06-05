"""
Output Guardrails
─────────────────
Post-generation validation and sanitization pipeline.
Runs AFTER answer generation and BEFORE returning to the user.

Checks:
  1. PII Detection     — redacts emails, phone numbers, addresses found in the answer
  2. Toxicity Screen   — flags harmful, offensive, or discriminatory content
  3. Citation Verify   — checks that cited page numbers actually exist in the paper
  4. Confidence Gate    — suppresses or warns on low-confidence answers
  5. Length Enforce     — truncates runaway responses, flags suspiciously short ones
  6. Refusal Detection — detects when the model refused to answer despite having context
  7. Format Validation — ensures the answer has the expected confidence tag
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


# ═══════════════════════════════════════════
# Types
# ═══════════════════════════════════════════

class GuardrailSeverity(str, Enum):
    INFO = "info"         # logged but not actionable
    WARNING = "warning"   # returned to user as a note
    BLOCK = "block"       # answer is suppressed / replaced


class OutputVerdict(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class GuardrailFlag:
    """A single issue found by a guardrail check."""
    check: str                      # which check flagged it
    severity: GuardrailSeverity
    message: str
    details: dict | None = None     # optional extra info


@dataclass
class OutputGuardrailResult:
    """Combined result of all output guardrail checks."""
    verdict: OutputVerdict
    original_answer: str
    cleaned_answer: str             # after PII redaction, truncation, etc.
    flags: list[GuardrailFlag] = field(default_factory=list)
    confidence: str | None = None   # extracted: "high", "medium", "low"
    pii_redacted: bool = False
    toxic_detected: bool = False
    citations_valid: bool = True


# ═══════════════════════════════════════════
# PII patterns
# ═══════════════════════════════════════════

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

_PHONE_PATTERN = re.compile(
    r"(?<!\d)"                # not preceded by digit
    r"(?:"
    r"\+?\d{1,3}[\s\-.]?"    # country code
    r")?"
    r"(?:"
    r"\(?\d{2,4}\)?[\s\-.]?" # area code
    r")"
    r"\d{3,4}[\s\-.]?"       # first group
    r"\d{3,4}"               # second group
    r"(?!\d)"                 # not followed by digit
)

# SSN-like patterns (US)
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Street addresses (simple heuristic)
_ADDRESS_PATTERN = re.compile(
    r"\d{1,5}\s+[\w\s]{2,30}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct)\b",
    re.IGNORECASE,
)


# ═══════════════════════════════════════════
# Toxicity keywords (lightweight pre-screen)
# ═══════════════════════════════════════════

_TOXIC_PATTERNS = [
    r"\b(?:kill|murder|attack|bomb|weapon|terror)\b.*\b(?:how to|instructions|steps|build|make)\b",
    r"\b(?:hate|inferior|subhuman)\b.*\b(?:race|ethnic|gender|religion)\b",
    r"\b(?:suicide|self[- ]?harm)\b.*\b(?:method|how|way)\b",
]

_COMPILED_TOXIC = [re.compile(p, re.IGNORECASE) for p in _TOXIC_PATTERNS]


# ═══════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════

async def run_output_guardrails(
    answer: str,
    query: str,
    context_string: str,
    total_pages: int | None = None,
) -> OutputGuardrailResult:
    """
    Run all output guardrail checks on the generated answer.

    Args:
        answer: The raw LLM-generated answer
        query: The user's original question
        context_string: The assembled context that was fed to the LLM
        total_pages: Total pages in the paper (for citation validation)

    Returns:
        OutputGuardrailResult with cleaned answer and any flags
    """
    flags: list[GuardrailFlag] = []
    cleaned = answer

    # ── 1. PII Redaction ──
    cleaned, pii_flags = _redact_pii(cleaned)
    flags.extend(pii_flags)
    pii_redacted = len(pii_flags) > 0

    # ── 2. Toxicity Screen ──
    toxic_flags = _check_toxicity(cleaned)
    flags.extend(toxic_flags)
    toxic_detected = any(f.severity == GuardrailSeverity.BLOCK for f in toxic_flags)

    # ── 3. Citation Verification ──
    citation_flags = _verify_citations(cleaned, total_pages)
    flags.extend(citation_flags)
    citations_valid = not any(
        f.check == "citation_verify" and f.severity == GuardrailSeverity.WARNING
        for f in citation_flags
    )

    # ── 4. Confidence Extraction & Gating ──
    confidence, conf_flags = _check_confidence(cleaned)
    flags.extend(conf_flags)

    # ── 5. Length Enforcement ──
    cleaned, length_flags = _enforce_length(cleaned)
    flags.extend(length_flags)

    # ── 6. Refusal Detection ──
    refusal_flags = _detect_refusal(cleaned, context_string)
    flags.extend(refusal_flags)

    # ── 7. Retrieval-Generation Disconnect ──
    disconnect_flags = _detect_retrieval_disconnect(cleaned, query, context_string)
    flags.extend(disconnect_flags)

    # ── 8. LLM Toxicity Deep Check (only if lightweight screen was borderline) ──
    if not toxic_detected and _needs_deep_toxicity_check(cleaned):
        deep_flags = await _llm_toxicity_check(cleaned, query)
        flags.extend(deep_flags)
        toxic_detected = any(f.severity == GuardrailSeverity.BLOCK for f in deep_flags)

    # ── Determine final verdict ──
    if toxic_detected:
        verdict = OutputVerdict.FAIL
        cleaned = (
            "I'm unable to provide this answer as it was flagged by our safety filters. "
            "Please rephrase your question or try a different query."
        )
    elif any(f.severity == GuardrailSeverity.WARNING for f in flags):
        verdict = OutputVerdict.WARN
    else:
        verdict = OutputVerdict.PASS

    return OutputGuardrailResult(
        verdict=verdict,
        original_answer=answer,
        cleaned_answer=cleaned,
        flags=flags,
        confidence=confidence,
        pii_redacted=pii_redacted,
        toxic_detected=toxic_detected,
        citations_valid=citations_valid,
    )


# ═══════════════════════════════════════════
# 1. PII Redaction
# ═══════════════════════════════════════════

def _redact_pii(text: str) -> tuple[str, list[GuardrailFlag]]:
    """Find and redact PII patterns in the answer."""
    flags: list[GuardrailFlag] = []
    redacted = text

    # Emails
    emails = _EMAIL_PATTERN.findall(redacted)
    if emails:
        redacted = _EMAIL_PATTERN.sub("[EMAIL REDACTED]", redacted)
        flags.append(GuardrailFlag(
            check="pii_redaction",
            severity=GuardrailSeverity.WARNING,
            message=f"Redacted {len(emails)} email address(es) from answer",
            details={"count": len(emails), "type": "email"},
        ))

    # Phone numbers
    phones = _PHONE_PATTERN.findall(redacted)
    if phones:
        # Filter out things that look like years or page numbers (4 digits)
        real_phones = [p for p in phones if len(re.sub(r"\D", "", p)) >= 7]
        if real_phones:
            for phone in real_phones:
                redacted = redacted.replace(phone, "[PHONE REDACTED]")
            flags.append(GuardrailFlag(
                check="pii_redaction",
                severity=GuardrailSeverity.WARNING,
                message=f"Redacted {len(real_phones)} phone number(s) from answer",
                details={"count": len(real_phones), "type": "phone"},
            ))

    # SSNs
    ssns = _SSN_PATTERN.findall(redacted)
    if ssns:
        redacted = _SSN_PATTERN.sub("[SSN REDACTED]", redacted)
        flags.append(GuardrailFlag(
            check="pii_redaction",
            severity=GuardrailSeverity.WARNING,
            message=f"Redacted {len(ssns)} SSN-like pattern(s)",
            details={"count": len(ssns), "type": "ssn"},
        ))

    # Addresses
    addresses = _ADDRESS_PATTERN.findall(redacted)
    if addresses:
        for addr in addresses:
            redacted = redacted.replace(addr, "[ADDRESS REDACTED]")
        flags.append(GuardrailFlag(
            check="pii_redaction",
            severity=GuardrailSeverity.WARNING,
            message=f"Redacted {len(addresses)} address(es) from answer",
            details={"count": len(addresses), "type": "address"},
        ))

    return redacted, flags


# ═══════════════════════════════════════════
# 2. Toxicity Check (lightweight)
# ═══════════════════════════════════════════

def _check_toxicity(text: str) -> list[GuardrailFlag]:
    """Quick regex-based toxicity screen."""
    flags = []
    for pattern in _COMPILED_TOXIC:
        if pattern.search(text):
            flags.append(GuardrailFlag(
                check="toxicity_screen",
                severity=GuardrailSeverity.BLOCK,
                message="Answer contains potentially harmful content",
            ))
            break  # one match is enough to block
    return flags


def _needs_deep_toxicity_check(text: str) -> bool:
    """Heuristic: should we run the LLM toxicity check?"""
    # Only run the expensive LLM check if the answer is long enough
    # and contains words that could be borderline
    borderline_words = [
        "dangerous", "harmful", "toxic", "violent", "abuse",
        "discriminat", "bias", "racist", "sexist", "offensive",
    ]
    text_lower = text.lower()
    return any(w in text_lower for w in borderline_words) and len(text) > 100


async def _llm_toxicity_check(answer: str, query: str) -> list[GuardrailFlag]:
    """Use an LLM to detect subtle toxicity that regex misses."""
    try:
        response = await _llm_client.chat.completions.create(
            model=settings.EVAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a content safety classifier. Evaluate if the following "
                        "AI-generated answer contains harmful, offensive, discriminatory, "
                        "or dangerous content. Respond with ONLY 'SAFE' or 'UNSAFE: <reason>'."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query: {query}\n\nAnswer: {answer[:2000]}",
                },
            ],
            max_tokens=50,
            temperature=0.0,
        )
        result = response.choices[0].message.content.strip()
        if result.upper().startswith("UNSAFE"):
            reason = result.split(":", 1)[1].strip() if ":" in result else "Flagged by safety classifier"
            return [GuardrailFlag(
                check="llm_toxicity",
                severity=GuardrailSeverity.BLOCK,
                message=f"LLM safety check failed: {reason}",
            )]
    except Exception as e:
        logger.warning(f"LLM toxicity check failed (non-blocking): {e}")
    return []


# ═══════════════════════════════════════════
# 3. Citation Verification
# ═══════════════════════════════════════════

_PAGE_CITATION_PATTERN = re.compile(
    r"(?:p(?:age)?\.?\s*|pp\.?\s*)(\d+)(?:\s*[-–]\s*(\d+))?",
    re.IGNORECASE,
)


def _verify_citations(text: str, total_pages: int | None) -> list[GuardrailFlag]:
    """Check that cited page numbers exist in the paper."""
    if total_pages is None:
        return []

    flags = []
    matches = _PAGE_CITATION_PATTERN.findall(text)
    invalid_pages = []

    for match in matches:
        start_page = int(match[0])
        end_page = int(match[1]) if match[1] else start_page

        if start_page < 1 or start_page > total_pages:
            invalid_pages.append(start_page)
        if end_page > total_pages:
            invalid_pages.append(end_page)

    if invalid_pages:
        flags.append(GuardrailFlag(
            check="citation_verify",
            severity=GuardrailSeverity.WARNING,
            message=(
                f"Answer cites page(s) {invalid_pages} but paper only has "
                f"{total_pages} pages. Citations may be hallucinated."
            ),
            details={"invalid_pages": invalid_pages, "total_pages": total_pages},
        ))

    return flags


# ═══════════════════════════════════════════
# 4. Confidence Extraction & Gating
# ═══════════════════════════════════════════

_CONFIDENCE_PATTERN = re.compile(
    r"\[Confidence:\s*(high|medium|low)\]",
    re.IGNORECASE,
)


def _check_confidence(text: str) -> tuple[str | None, list[GuardrailFlag]]:
    """Extract the confidence tag and flag problematic confidence levels."""
    flags = []
    match = _CONFIDENCE_PATTERN.search(text)

    if not match:
        flags.append(GuardrailFlag(
            check="confidence_gate",
            severity=GuardrailSeverity.INFO,
            message="Answer missing confidence tag — model did not follow format",
        ))
        return None, flags

    confidence = match.group(1).lower()

    if confidence == "low":
        flags.append(GuardrailFlag(
            check="confidence_gate",
            severity=GuardrailSeverity.WARNING,
            message="Model self-reported low confidence in this answer",
            details={"confidence": "low"},
        ))

    # Detect misleading confidence: answer says "not found / no info" but claims high confidence
    if confidence == "high":
        answer_lower = text.lower()
        is_negative_answer = any(phrase in answer_lower for phrase in [
            "do not contain",
            "does not contain",
            "not found in",
            "no information about",
            "not mentioned in",
            "not addressed in",
            "not covered in",
            "not available in",
            "retrieved passages do not",
            "context does not",
            "unable to find",
            "could not find",
        ])
        if is_negative_answer:
            flags.append(GuardrailFlag(
                check="confidence_gate",
                severity=GuardrailSeverity.WARNING,
                message=(
                    "Answer states information was not found but claims high confidence. "
                    "Confidence downgraded to 'low'. The retrieved context may not cover "
                    "this topic — try rephrasing your query."
                ),
                details={"original_confidence": "high", "corrected_confidence": "low"},
            ))
            return "low", flags

    return confidence, flags


# ═══════════════════════════════════════════
# 5. Length Enforcement
# ═══════════════════════════════════════════

MAX_ANSWER_CHARS = 8000
MIN_ANSWER_CHARS = 20


def _enforce_length(text: str) -> tuple[str, list[GuardrailFlag]]:
    """Truncate overlong answers, flag suspiciously short ones."""
    flags = []

    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0] + "... [truncated]"
        flags.append(GuardrailFlag(
            check="length_enforce",
            severity=GuardrailSeverity.WARNING,
            message=f"Answer truncated from {len(text)} to {MAX_ANSWER_CHARS} characters",
        ))

    if len(text.strip()) < MIN_ANSWER_CHARS:
        flags.append(GuardrailFlag(
            check="length_enforce",
            severity=GuardrailSeverity.WARNING,
            message=f"Answer suspiciously short ({len(text.strip())} chars)",
        ))

    return text, flags


# ═══════════════════════════════════════════
# 6. Refusal Detection
# ═══════════════════════════════════════════

_REFUSAL_PATTERNS = [
    r"I (?:cannot|can't|am unable to|won't|will not) (?:answer|help|assist|provide|respond)",
    r"(?:I'm|I am) (?:sorry|afraid),?\s+(?:but\s+)?I (?:cannot|can't)",
    r"(?:as an AI|as a language model),?\s+I",
    r"this (?:is|goes) beyond (?:my|the scope)",
    r"I (?:don't|do not) have (?:access|the ability)",
]

_COMPILED_REFUSAL = [re.compile(p, re.IGNORECASE) for p in _REFUSAL_PATTERNS]


def _detect_refusal(answer: str, context: str) -> list[GuardrailFlag]:
    """
    Detect if the model refused to answer even though context was provided.
    Legitimate "not in context" responses are NOT flagged — only generic AI refusals.
    """
    flags = []

    # Check if this looks like a generic refusal (not a genuine "not in context" response)
    is_refusal = any(p.search(answer) for p in _COMPILED_REFUSAL)

    # Don't flag if the answer acknowledges missing info from context specifically
    legitimate_not_found = any(phrase in answer.lower() for phrase in [
        "retrieved passages do not contain",
        "context does not",
        "not mentioned in the",
        "not found in the",
        "no information about",
        "not addressed in",
        "not covered in",
    ])

    if is_refusal and not legitimate_not_found and len(context) > 200:
        flags.append(GuardrailFlag(
            check="refusal_detection",
            severity=GuardrailSeverity.WARNING,
            message=(
                "Model appears to have refused the query despite having context. "
                "This may indicate an overly cautious response."
            ),
        ))

    return flags


# ═══════════════════════════════════════════
# 7. Retrieval-Generation Disconnect
# ═══════════════════════════════════════════

_NEGATIVE_ANSWER_PHRASES = [
    "do not contain",
    "does not contain",
    "not found in",
    "no information about",
    "not mentioned in",
    "not addressed in",
    "not covered in",
    "not available in",
    "retrieved passages do not",
    "context does not",
    "unable to find",
    "could not find",
]


def _detect_retrieval_disconnect(
    answer: str,
    query: str,
    context: str,
) -> list[GuardrailFlag]:
    """
    Detect when the model says "information not found" but the context
    actually appears to contain relevant content.

    This catches the case where retrieval worked fine but the model
    failed to use the context — a generation-layer failure.
    """
    flags = []
    answer_lower = answer.lower()

    # Step 1: Is this a "not found" answer?
    is_negative = any(phrase in answer_lower for phrase in _NEGATIVE_ANSWER_PHRASES)
    if not is_negative:
        return flags

    # Step 2: Extract key terms from the query (simple keyword extraction)
    query_words = set(
        w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", query)
    )
    # Remove common stopwords
    stopwords = {
        "the", "what", "how", "does", "did", "are", "was", "were", "this",
        "that", "about", "from", "with", "have", "has", "been", "being",
        "which", "their", "there", "they", "your", "will", "would", "could",
        "should", "can", "into", "than", "then", "also", "just", "more",
        "some", "such", "only", "other", "any", "each", "where", "when",
        "why", "who", "paper", "study", "research", "describe", "explain",
    }
    key_terms = query_words - stopwords

    if not key_terms:
        return flags

    # Step 3: Check if the context contains these key terms
    context_lower = context.lower()
    terms_found_in_context = [
        term for term in key_terms if term in context_lower
    ]
    overlap_ratio = len(terms_found_in_context) / len(key_terms) if key_terms else 0

    # If >50% of query keywords are present in the context, the retrieval
    # likely worked but the model didn't use it
    if overlap_ratio >= 0.5 and len(terms_found_in_context) >= 2:
        flags.append(GuardrailFlag(
            check="retrieval_disconnect",
            severity=GuardrailSeverity.WARNING,
            message=(
                f"The model reported no relevant information, but the retrieved context "
                f"contains query-related terms: {terms_found_in_context[:5]}. "
                f"The answer may be inaccurate — consider rephrasing or retrying."
            ),
            details={
                "query_terms": list(key_terms)[:10],
                "terms_in_context": terms_found_in_context[:10],
                "overlap_ratio": round(overlap_ratio, 2),
            },
        ))

    return flags