import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column, String, Integer, Text, DateTime, ForeignKey, Float, JSON, Index
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

from app.core.config import get_settings
from app.core.database import Base

settings = get_settings()


class Paper(Base):
    """Represents an uploaded research paper."""
    __tablename__ = "papers"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(500), nullable=False)
    title = Column(String(1000), nullable=True)
    authors = Column(Text, nullable=True)
    abstract = Column(Text, nullable=True)
    total_pages = Column(Integer, nullable=False)
    file_path = Column(String(1000), nullable=False)
    upload_date = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    metadata_ = Column("metadata", JSON, nullable=True)  # extra metadata

    # Relationships
    chunks = relationship("Chunk", back_populates="paper", cascade="all, delete-orphan")
    images = relationship("ImageChunk", back_populates="paper", cascade="all, delete-orphan")


class Chunk(Base):
    """A text chunk from a paper with its embedding vector."""
    __tablename__ = "chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(UUID(as_uuid=True), ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)

    # Content
    content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False)

    # Metadata for retrieval context
    page_number = Column(Integer, nullable=False)
    page_number_end = Column(Integer, nullable=True)  # if chunk spans pages
    section_header = Column(String(500), nullable=True)
    chunk_index = Column(Integer, nullable=False)  # ordering within the paper

    # Embedding
    embedding = Column(Vector(settings.EMBEDDING_DIMENSIONS), nullable=True)

    # Relationships
    paper = relationship("Paper", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_paper_id", "paper_id"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 200},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class ImageChunk(Base):
    """An image/figure extracted from a paper, described by a vision model."""
    __tablename__ = "image_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(UUID(as_uuid=True), ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)

    # Image metadata
    page_number = Column(Integer, nullable=False)
    image_index = Column(Integer, nullable=False)  # ordering on the page
    image_path = Column(String(1000), nullable=False)  # saved image file
    caption = Column(Text, nullable=True)  # caption extracted from text near image
    section_header = Column(String(500), nullable=True)

    # Vision model description
    description = Column(Text, nullable=True)

    # Embedding of the description
    embedding = Column(Vector(settings.EMBEDDING_DIMENSIONS), nullable=True)

    # Relationships
    paper = relationship("Paper", back_populates="images")

    __table_args__ = (
        Index("ix_image_chunks_paper_id", "paper_id"),
        Index(
            "ix_image_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 200},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class EvalLog(Base):
    """Stores evaluation metrics for every query→answer cycle."""
    __tablename__ = "eval_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(UUID(as_uuid=True), ForeignKey("papers.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Query & Answer
    query = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)

    # 1. Embedding similarity
    query_answer_similarity = Column(Float, nullable=True)
    avg_chunk_similarity = Column(Float, nullable=True)

    # 2. Hallucination (LLM-as-Judge)
    hallucination_score = Column(Float, nullable=True)
    hallucination_total_claims = Column(Integer, nullable=True)
    hallucination_grounded_claims = Column(Integer, nullable=True)
    hallucination_details = Column(JSON, nullable=True)

    # 3. Completeness (LLM-as-Judge)
    completeness_score = Column(Float, nullable=True)
    completeness_aspects_identified = Column(Integer, nullable=True)
    completeness_aspects_covered = Column(Integer, nullable=True)
    completeness_missing_aspects = Column(JSON, nullable=True)
    completeness_reasoning = Column(Text, nullable=True)

    # Composite
    overall_score = Column(Float, nullable=True)

    # Pipeline context
    pipeline_metadata = Column(JSON, nullable=True)

    __table_args__ = (
        Index("ix_eval_logs_paper_id", "paper_id"),
        Index("ix_eval_logs_created_at", "created_at"),
    )