from pydantic import BaseModel, Field
from typing import Optional
from uuid import UUID
from datetime import datetime


# ── Paper ──

class PaperOut(BaseModel):
    id: UUID
    filename: str
    title: Optional[str] = None
    authors: Optional[str] = None
    abstract: Optional[str] = None
    total_pages: int
    upload_date: datetime
    chunk_count: int = 0
    image_count: int = 0

    model_config = {"from_attributes": True}


class PaperListOut(BaseModel):
    papers: list[PaperOut]
    total: int


# ── Chunk ──

class ChunkOut(BaseModel):
    id: UUID
    content: str
    page_number: int
    page_number_end: Optional[int] = None
    section_header: Optional[str] = None
    chunk_index: int
    token_count: int
    similarity: Optional[float] = None

    model_config = {"from_attributes": True}


class ImageChunkOut(BaseModel):
    id: UUID
    page_number: int
    image_index: int
    caption: Optional[str] = None
    section_header: Optional[str] = None
    description: Optional[str] = None
    similarity: Optional[float] = None

    model_config = {"from_attributes": True}


# ── Query ──
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    paper_id: Optional[UUID] = None
    top_k: int = Field(default=10, ge=1, le=50)
    include_images: bool = True
    enable_reranking: bool = True
    enable_guardrails: bool = True
    context_max_tokens: int = Field(default=6000, ge=1000, le=20000)
    generate_answer: bool = True    
    enable_eval: bool = True        

class GuardrailInfo(BaseModel):
    verdict: str
    query_type: str
    processed_query: str
    search_queries: list[str]
    target_sections: list[str]
    warnings: list[str] = []

class ContextAssemblyInfo(BaseModel):
    context_string: str
    total_tokens: int
    sections_covered: list[str]
    token_budget_used: float
    chunks_included: int
    chunks_dropped: int

class PipelineMetadata(BaseModel):
    semantic_candidates: int = 0
    bm25_candidates: int = 0
    fused_candidates: int = 0
    reranking_applied: bool = False
    query_type: str = "factual"
    search_queries: list[str] = []
    target_sections: list[str] = []
    context_tokens: int = 0
    context_budget_used: float = 0.0
    sections_covered: list[str] = []

class QueryResult(BaseModel):
    """Full pipeline response with chunks, context, and metadata."""
    text_chunks: list[ChunkOut]
    image_chunks: list[ImageChunkOut]
    answer: Optional[str] = None
    assembled_context: Optional[ContextAssemblyInfo] = None
    guardrail_info: Optional[GuardrailInfo] = None
    pipeline_metadata: Optional[PipelineMetadata] = None
    blocked: bool = False
    block_reason: Optional[str] = None
    output_guardrails: Optional["OutputGuardrailInfo"] = None  # ← NEW
    evaluation: Optional["EvalResultOut"] = None


# ── Output Guardrails ──

class OutputGuardrailFlag(BaseModel):
    check: str
    severity: str           # "info", "warning", "block"
    message: str
    details: Optional[dict] = None


class OutputGuardrailInfo(BaseModel):
    verdict: str            # "pass", "warn", "fail"
    confidence: Optional[str] = None
    pii_redacted: bool = False
    toxic_detected: bool = False
    citations_valid: bool = True
    flags: list[OutputGuardrailFlag] = []

# ── Evaluation ──

class HallucinationOut(BaseModel):
    score: float
    total_claims: int
    grounded_claims: int
    hallucinated_claims: int
    details: list[dict] = []


class CompletenessOut(BaseModel):
    score: float
    aspects_identified: int
    aspects_covered: int
    aspects_missing: list[str] = []
    reasoning: str = ""


class EvalResultOut(BaseModel):
    query_answer_similarity: float
    avg_chunk_similarity: float
    hallucination: HallucinationOut
    completeness: CompletenessOut
    overall_score: float


class EvalLogOut(BaseModel):
    id: UUID
    paper_id: Optional[UUID] = None
    created_at: datetime
    query: str
    answer: str
    query_answer_similarity: Optional[float] = None
    avg_chunk_similarity: Optional[float] = None
    hallucination_score: Optional[float] = None
    hallucination_total_claims: Optional[int] = None
    hallucination_grounded_claims: Optional[int] = None
    completeness_score: Optional[float] = None
    completeness_aspects_identified: Optional[int] = None
    completeness_aspects_covered: Optional[int] = None
    completeness_missing_aspects: Optional[list[str]] = None
    completeness_reasoning: Optional[str] = None
    overall_score: Optional[float] = None

    model_config = {"from_attributes": True}


class EvalLogListOut(BaseModel):
    logs: list[EvalLogOut]
    total: int


class EvalSummaryOut(BaseModel):
    total_queries: int
    avg_overall_score: Optional[float] = None
    avg_hallucination_score: Optional[float] = None
    avg_completeness_score: Optional[float] = None
    avg_query_answer_similarity: Optional[float] = None
    avg_chunk_similarity: Optional[float] = None
    
# ── Upload ──

class UploadResponse(BaseModel):
    paper_id: UUID
    filename: str
    total_pages: int
    chunks_created: int
    images_extracted: int
    title: Optional[str] = None


# ── Document structure ──

class SectionInfo(BaseModel):
    header: str
    page_number: int
    level: int  # 1 = top-level, 2 = subsection, etc.


class DocumentStructure(BaseModel):
    paper_id: UUID
    title: Optional[str] = None
    sections: list[SectionInfo]
