"""
Research Paper RAG Assistant
─────────────────────────────
FastAPI + PostgreSQL (pgvector) backend for ingesting, chunking,
embedding, and querying research papers.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.database import init_db
from app.api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)s │ %(levelname)s │ %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup."""
    logging.info("Initializing database...")
    await init_db()
    logging.info("Database ready.")
    yield


app = FastAPI(
    title="Research Paper RAG Assistant",
    description=(
        "Upload research papers (PDF), automatically parse structure, "
        "chunk with metadata, embed, and query via semantic search."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1", tags=["papers"])


@app.get("/health")
async def health():
    return {"status": "ok"}
