"""
Ingestion Pipeline
──────────────────
Orchestrates the full flow:
  PDF upload → parse → chunk → vision describe → embed → store in PostgreSQL
"""

import os
import uuid
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.models import Paper, Chunk, ImageChunk
from app.services.pdf_parser import PDFParser, ParseResult
from app.services.embedding_service import embed_texts
from app.services.vision_service import describe_image

logger = logging.getLogger(__name__)
settings = get_settings()


async def ingest_paper(
    file_path: str,
    filename: str,
    db: AsyncSession,
) -> tuple[Paper, int, int]:
    """
    Full ingestion pipeline for a research paper PDF.

    Returns:
        (paper, chunks_created, images_extracted)
    """
    # ── 1. Parse PDF ──
    image_dir = os.path.join(settings.UPLOAD_DIR, "images", uuid.uuid4().hex)
    parser = PDFParser(file_path, image_output_dir=image_dir)
    result: ParseResult = parser.parse()

    logger.info(
        f"Parsed '{filename}': {result.total_pages} pages, "
        f"{len(result.chunks)} chunks, {len(result.images)} images, "
        f"{len(result.sections)} sections detected"
    )

    # ── 2. Create paper record ──
    paper = Paper(
        filename=filename,
        title=result.title,
        authors=result.authors,
        abstract=result.abstract,
        total_pages=result.total_pages,
        file_path=file_path,
        metadata_={
            "sections": [
                {"header": s.header, "page": s.page_number, "level": s.level}
                for s in result.sections
            ]
        },
    )
    db.add(paper)
    await db.flush()  # get paper.id

    # ── 3. Embed text chunks ──
    if result.chunks:
        chunk_texts = [c.content for c in result.chunks]
        logger.info(f"Embedding {len(chunk_texts)} text chunks...")
        embeddings = await embed_texts(chunk_texts)

        chunk_records = []
        for chunk_data, embedding in zip(result.chunks, embeddings):
            chunk_records.append(Chunk(
                paper_id=paper.id,
                content=chunk_data.content,
                token_count=chunk_data.token_count,
                page_number=chunk_data.page_number,
                page_number_end=chunk_data.page_number_end,
                section_header=chunk_data.section_header,
                chunk_index=chunk_data.chunk_index,
                embedding=embedding,
            ))
        db.add_all(chunk_records)

    # ── 4. Process images with vision model + embed ──
    image_records = []
    if result.images:
        logger.info(f"Processing {len(result.images)} images with vision model...")
        descriptions = []
        for img in result.images:
            desc = await describe_image(
                image_bytes=img.image_bytes,
                image_ext=img.ext,
                caption=img.caption,
                section_header=img.section_header,
            )
            descriptions.append(desc)

        # Embed descriptions
        if descriptions:
            logger.info(f"Embedding {len(descriptions)} image descriptions...")
            img_embeddings = await embed_texts(descriptions)

            for img_data, desc, embedding in zip(result.images, descriptions, img_embeddings):
                img_path = os.path.join(
                    image_dir, f"p{img_data.page_number}_i{img_data.image_index}.{img_data.ext}"
                )
                # Save image with a predictable name
                try:
                    with open(img_path, "wb") as f:
                        f.write(img_data.image_bytes)
                except Exception:
                    img_path = ""

                image_records.append(ImageChunk(
                    paper_id=paper.id,
                    page_number=img_data.page_number,
                    image_index=img_data.image_index,
                    image_path=img_path,
                    caption=img_data.caption,
                    section_header=img_data.section_header,
                    description=desc,
                    embedding=embedding,
                ))
            db.add_all(image_records)

    await db.commit()
    await db.refresh(paper)

    return paper, len(result.chunks), len(result.images)
