"""
API Routes
──────────
- POST /papers/upload       → upload & ingest a PDF
- GET  /papers              → list all papers
- GET  /papers/{id}         → get paper details + structure
- DELETE /papers/{id}       → delete a paper and all its chunks
- POST /query               → semantic search across chunks
- GET  /papers/{id}/chunks  → list all chunks for a paper (paginated)
"""

import os
from unittest import result
import uuid
import logging

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.models.models import Paper, Chunk, ImageChunk, EvalLog
from app.schemas.schemas import (
    PaperOut, PaperListOut, UploadResponse,
    QueryRequest, QueryResult, DocumentStructure, SectionInfo, ChunkOut,
    GuardrailInfo, ContextAssemblyInfo, PipelineMetadata,
    EvalResultOut, HallucinationOut, CompletenessOut,
    EvalLogOut, EvalLogListOut, EvalSummaryOut,
    OutputGuardrailInfo, OutputGuardrailFlag,         
)
from app.services.ingestion import ingest_paper
from app.services.retrieval import search_chunks
from app.services.answer_generation import generate_answer
from app.services.output_guardrails import run_output_guardrails
from app.services.eval_service import evaluate_response, log_evaluation

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter()


# ── Upload ──

@router.post("/papers/upload", response_model=UploadResponse)
async def upload_paper(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Upload a research paper PDF for parsing, chunking, and embedding."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    # Check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(413, f"File too large ({size_mb:.1f}MB). Max: {settings.MAX_UPLOAD_SIZE_MB}MB")

    # Save to disk
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_id = uuid.uuid4().hex
    file_path = os.path.join(settings.UPLOAD_DIR, f"{file_id}.pdf")
    with open(file_path, "wb") as f:
        f.write(content)

    try:
        paper, chunks_created, images_extracted = await ingest_paper(
            file_path=file_path,
            filename=file.filename,
            db=db,
        )
        return UploadResponse(
            paper_id=paper.id,
            filename=paper.filename,
            total_pages=paper.total_pages,
            chunks_created=chunks_created,
            images_extracted=images_extracted,
            title=paper.title,
        )
    except Exception as e:
        logger.exception(f"Ingestion failed for {file.filename}")
        # Cleanup
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(500, f"Failed to process PDF: {str(e)[:200]}")


# ── List papers ──

@router.get("/papers", response_model=PaperListOut)
async def list_papers(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """List all uploaded papers with chunk/image counts."""
    # Count total
    total_result = await db.execute(select(func.count(Paper.id)))
    total = total_result.scalar()

    # Fetch papers with counts
    stmt = (
        select(
            Paper,
            func.count(func.distinct(Chunk.id)).label("chunk_count"),
            func.count(func.distinct(ImageChunk.id)).label("image_count"),
        )
        .outerjoin(Chunk, Paper.id == Chunk.paper_id)
        .outerjoin(ImageChunk, Paper.id == ImageChunk.paper_id)
        .group_by(Paper.id)
        .order_by(Paper.upload_date.desc())
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(stmt)
    rows = result.all()

    papers = [
        PaperOut(
            id=row.Paper.id,
            filename=row.Paper.filename,
            title=row.Paper.title,
            authors=row.Paper.authors,
            abstract=row.Paper.abstract,
            total_pages=row.Paper.total_pages,
            upload_date=row.Paper.upload_date,
            chunk_count=row.chunk_count,
            image_count=row.image_count,
        )
        for row in rows
    ]
    return PaperListOut(papers=papers, total=total)


# ── Get paper detail + structure ──

@router.get("/papers/{paper_id}", response_model=DocumentStructure)
async def get_paper_structure(
    paper_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get the detected document structure (sections) of a paper."""
    paper = await db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")

    sections = []
    if paper.metadata_ and "sections" in paper.metadata_:
        for s in paper.metadata_["sections"]:
            sections.append(SectionInfo(
                header=s["header"],
                page_number=s["page"],
                level=s["level"],
            ))

    return DocumentStructure(
        paper_id=paper.id,
        title=paper.title,
        sections=sections,
    )


# ── Delete paper ──

@router.delete("/papers/{paper_id}")
async def delete_paper(
    paper_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Delete a paper and all its chunks and images."""
    paper = await db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")

    # Clean up file
    if paper.file_path and os.path.exists(paper.file_path):
        os.remove(paper.file_path)

    await db.delete(paper)
    await db.commit()
    return {"status": "deleted", "paper_id": str(paper_id)}


# ── Hybrid (Semantic + BM25) search ──


@router.post("/query", response_model=QueryResult)
async def query_papers(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Full pipeline:
    Query → Guardrails → Semantic + BM25 → RRF → Rerank → Context Assembly
         → Answer Generation → Evaluation Logging
    """
    result = await search_chunks(
        query=request.query,
        db=db,
        paper_id=request.paper_id,
        top_k=request.top_k,
        include_images=request.include_images,
        enable_reranking=request.enable_reranking,
        enable_guardrails=request.enable_guardrails,
        context_max_tokens=request.context_max_tokens,
    )

    # Build guardrail info
    guardrail_info = None
    if result.guardrail_result:
        gr = result.guardrail_result
        guardrail_info = GuardrailInfo(
            verdict=gr.verdict.value,
            query_type=gr.query_type.value,
            processed_query=gr.processed_query,
            search_queries=gr.search_queries,
            target_sections=gr.target_sections,
            warnings=gr.warnings,
        )

    # Build context info
    context_info = None
    context_string = ""
    if result.assembled_context:
        ac = result.assembled_context
        context_string = ac.context_string
        context_info = ContextAssemblyInfo(
            context_string=ac.context_string,
            total_tokens=ac.total_tokens,
            sections_covered=ac.sections_covered,
            token_budget_used=ac.token_budget_used,
            chunks_included=ac.chunks_included,
            chunks_dropped=ac.chunks_dropped,
        )

    # ── Answer generation ──
    answer_text = None
    if request.generate_answer and context_string and not result.blocked:
        answer_text = await generate_answer(
            query=request.query,
            context_string=context_string,
        )
        print("Generated answer:", answer_text)

    # ── Output guardrails ──
    output_guard_info = None
    if answer_text:
        # Get total pages for citation verification
        total_pages = None
        if request.paper_id:
            paper = await db.get(Paper, request.paper_id)
            if paper:
                total_pages = paper.total_pages

        guard_result = await run_output_guardrails(
            answer=answer_text,
            query=request.query,
            context_string=context_string,
            total_pages=total_pages,
        )

        # Use the cleaned answer going forward
        answer_text = guard_result.cleaned_answer

        output_guard_info = OutputGuardrailInfo(
            verdict=guard_result.verdict.value,
            confidence=guard_result.confidence,
            pii_redacted=guard_result.pii_redacted,
            toxic_detected=guard_result.toxic_detected,
            citations_valid=guard_result.citations_valid,
            flags=[
                OutputGuardrailFlag(
                    check=f.check,
                    severity=f.severity.value,
                    message=f.message,
                    details=f.details,
                )
                for f in guard_result.flags
            ],
        )

    # ── Evaluation ──
    eval_out = None
    if request.enable_eval and answer_text and context_string:
        chunk_sims = [
            c.similarity for c in result.text_chunks
            if c.similarity is not None
        ]

        eval_result = await evaluate_response(
            query=request.query,
            answer=answer_text,
            context=context_string,
            chunk_similarities=chunk_sims,
        )

        # Persist to DB
        await log_evaluation(
            db=db,
            paper_id=request.paper_id,
            query=request.query,
            answer=answer_text,
            eval_result=eval_result,
            pipeline_metadata=result.pipeline_metadata,
        )

        eval_out = EvalResultOut(
            query_answer_similarity=eval_result.query_answer_similarity,
            avg_chunk_similarity=eval_result.avg_chunk_similarity,
            hallucination=HallucinationOut(
                score=eval_result.hallucination.score,
                total_claims=eval_result.hallucination.total_claims,
                grounded_claims=eval_result.hallucination.grounded_claims,
                hallucinated_claims=eval_result.hallucination.hallucinated_claims,
                details=eval_result.hallucination.details,
            ),
            completeness=CompletenessOut(
                score=eval_result.completeness.score,
                aspects_identified=eval_result.completeness.aspects_identified,
                aspects_covered=eval_result.completeness.aspects_covered,
                aspects_missing=eval_result.completeness.aspects_missing,
                reasoning=eval_result.completeness.reasoning,
            ),
            overall_score=eval_result.overall_score,
        )

    return QueryResult(
        text_chunks=result.text_chunks,
        image_chunks=result.image_chunks,
        answer=answer_text,
        assembled_context=context_info,
        guardrail_info=guardrail_info,
        pipeline_metadata=PipelineMetadata(**result.pipeline_metadata) if isinstance(result.pipeline_metadata, dict) and result.pipeline_metadata else None,
        block_reason=result.block_reason,
        output_guardrails=output_guard_info,
        evaluation=eval_out,
    )
# ── Eval Logs ──

@router.get("/eval/logs", response_model=EvalLogListOut)
async def list_eval_logs(
    paper_id: uuid.UUID = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    """List evaluation logs, optionally filtered by paper."""
    count_stmt = select(func.count(EvalLog.id))
    data_stmt = (
        select(EvalLog)
        .order_by(EvalLog.created_at.desc())
        .offset(skip)
        .limit(limit)
    )

    if paper_id:
        count_stmt = count_stmt.where(EvalLog.paper_id == paper_id)
        data_stmt = data_stmt.where(EvalLog.paper_id == paper_id)

    total = (await db.execute(count_stmt)).scalar()
    rows = (await db.execute(data_stmt)).scalars().all()

    return EvalLogListOut(
        logs=[
            EvalLogOut(
                id=r.id,
                paper_id=r.paper_id,
                created_at=r.created_at,
                query=r.query,
                answer=r.answer,
                query_answer_similarity=r.query_answer_similarity,
                avg_chunk_similarity=r.avg_chunk_similarity,
                hallucination_score=r.hallucination_score,
                hallucination_total_claims=r.hallucination_total_claims,
                hallucination_grounded_claims=r.hallucination_grounded_claims,
                completeness_score=r.completeness_score,
                completeness_aspects_identified=r.completeness_aspects_identified,
                completeness_aspects_covered=r.completeness_aspects_covered,
                completeness_missing_aspects=r.completeness_missing_aspects,
                completeness_reasoning=r.completeness_reasoning,
                overall_score=r.overall_score,
            )
            for r in rows
        ],
        total=total,
    )


@router.get("/eval/summary", response_model=EvalSummaryOut)
async def eval_summary(
    paper_id: uuid.UUID = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """Aggregate evaluation metrics across all queries (or per paper)."""
    stmt = select(
        func.count(EvalLog.id).label("total"),
        func.avg(EvalLog.overall_score).label("avg_overall"),
        func.avg(EvalLog.hallucination_score).label("avg_hallucination"),
        func.avg(EvalLog.completeness_score).label("avg_completeness"),
        func.avg(EvalLog.query_answer_similarity).label("avg_qa_sim"),
        func.avg(EvalLog.avg_chunk_similarity).label("avg_chunk_sim"),
    )

    if paper_id:
        stmt = stmt.where(EvalLog.paper_id == paper_id)

    row = (await db.execute(stmt)).one()

    return EvalSummaryOut(
        total_queries=row.total,
        avg_overall_score=round(float(row.avg_overall), 4) if row.avg_overall else None,
        avg_hallucination_score=round(float(row.avg_hallucination), 4) if row.avg_hallucination else None,
        avg_completeness_score=round(float(row.avg_completeness), 4) if row.avg_completeness else None,
        avg_query_answer_similarity=round(float(row.avg_qa_sim), 4) if row.avg_qa_sim else None,
        avg_chunk_similarity=round(float(row.avg_chunk_sim), 4) if row.avg_chunk_sim else None,
    )

# ── List chunks for a paper ──

@router.get("/papers/{paper_id}/chunks", response_model=list[ChunkOut])
async def list_paper_chunks(
    paper_id: uuid.UUID,
    page: int = Query(None, ge=1),
    section: str = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    """List chunks for a specific paper, optionally filtered by page or section."""
    paper = await db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")

    stmt = (
        select(Chunk)
        .where(Chunk.paper_id == paper_id)
        .order_by(Chunk.chunk_index)
        .offset(skip)
        .limit(limit)
    )
    if page:
        stmt = stmt.where(Chunk.page_number == page)
    if section:
        stmt = stmt.where(Chunk.section_header.ilike(f"%{section}%"))

    result = await db.execute(stmt)
    chunks = result.scalars().all()

    return [
        ChunkOut(
            id=c.id,
            content=c.content,
            page_number=c.page_number,
            page_number_end=c.page_number_end,
            section_header=c.section_header,
            chunk_index=c.chunk_index,
            token_count=c.token_count,
        )
        for c in chunks
    ]
