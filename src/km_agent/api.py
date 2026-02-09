from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from km_agent.config import ensure_openai_api_key, ensure_postgres_dsn, load_config
from km_agent.indexing import build_index, build_index_pgvector
from km_agent.retrieval import KnowledgeRetriever, RetrievedChunk


warnings.filterwarnings(
    "ignore",
    message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.",
    category=UserWarning,
)

load_dotenv()
app = FastAPI(title="KM Agent API", version="0.1.0")


class BuildIndexRequest(BaseModel):
    backend: Literal["local", "postgres"] | None = None
    docs_dir: str | None = None
    persist_dir: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = Field(
        default=None,
        description="Optional dimensions override for text-embedding-3 models.",
    )
    postgres_dsn: str | None = None
    pg_table: str | None = None
    reset_table: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    backend: Literal["local", "postgres"] | None = None
    docs_dir: str | None = None
    persist_dir: str | None = None
    model: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    topics: list[str] | None = None
    postgres_dsn: str | None = None
    pg_table: str | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    backend: Literal["local", "postgres"] | None = None
    persist_dir: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    top_k: int = Field(default=8, ge=1, le=100)
    code_only: bool = False
    topics: list[str] | None = None
    postgres_dsn: str | None = None
    pg_table: str | None = None


class RetrievedChunkModel(BaseModel):
    topic: str
    path: str
    heading: str
    is_code: bool
    language: str
    score: float
    text: str


def _normalize_topics(topics: list[str] | None) -> list[str] | None:
    if not topics:
        return None
    normalized: list[str] = []
    for raw in topics:
        for token in raw.split(","):
            value = token.strip().lower()
            if value and value not in normalized:
                normalized.append(value)
    return normalized or None


def _auth_dependency(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    expected = os.getenv("KM_AGENT_API_KEY", "").strip()
    if not expected:
        return
    if x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key.",
        )


def _create_retriever(
    *,
    backend: str,
    persist_dir: Path,
    embedding_model: str,
    embedding_dimensions: int | None,
    top_k: int,
    topics: list[str] | None,
    postgres_dsn: str,
    pg_table: str,
) -> KnowledgeRetriever:
    if backend == "postgres":
        ensure_postgres_dsn(postgres_dsn)
        return KnowledgeRetriever.from_pgvector(
            postgres_dsn=postgres_dsn,
            pg_table=pg_table,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            top_k=top_k,
            default_topics=topics,
        )
    return KnowledgeRetriever.from_persist_dir(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        top_k=top_k,
        default_topics=topics,
    )


def _chunks_to_models(chunks: list[RetrievedChunk]) -> list[RetrievedChunkModel]:
    return [
        RetrievedChunkModel(
            topic=chunk.topic,
            path=chunk.path,
            heading=chunk.heading,
            is_code=chunk.is_code,
            language=chunk.language,
            score=chunk.score,
            text=chunk.text,
        )
        for chunk in chunks
    ]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/topics", dependencies=[Depends(_auth_dependency)])
def list_topics(
    backend: Literal["local", "postgres"] | None = None,
    persist_dir: str | None = None,
    embedding_model: str | None = None,
    embedding_dimensions: int | None = None,
    postgres_dsn: str | None = None,
    pg_table: str | None = None,
) -> dict[str, list[str] | str]:
    cfg = load_config()
    backend_value = backend or cfg.backend
    retriever = _create_retriever(
        backend=backend_value,
        persist_dir=Path(persist_dir or cfg.persist_dir),
        embedding_model=embedding_model or cfg.embedding_model,
        embedding_dimensions=embedding_dimensions if embedding_dimensions is not None else cfg.embedding_dimensions,
        top_k=8,
        topics=None,
        postgres_dsn=postgres_dsn or cfg.postgres_dsn,
        pg_table=pg_table or cfg.pgvector_table,
    )
    return {"backend": backend_value, "topics": retriever.known_topics()}


@app.post("/v1/build-index", dependencies=[Depends(_auth_dependency)])
def build_index_api(request: BuildIndexRequest) -> dict[str, object]:
    cfg = load_config()
    ensure_openai_api_key()

    docs_dir = Path(request.docs_dir or cfg.docs_dir)
    if not docs_dir.exists():
        raise HTTPException(status_code=400, detail=f"Docs directory does not exist: {docs_dir}")

    backend = request.backend or cfg.backend
    embedding_model = request.embedding_model or cfg.embedding_model
    embedding_dimensions = (
        request.embedding_dimensions if request.embedding_dimensions is not None else cfg.embedding_dimensions
    )

    if backend == "postgres":
        postgres_dsn = request.postgres_dsn or cfg.postgres_dsn
        pg_table = request.pg_table or cfg.pgvector_table
        ensure_postgres_dsn(postgres_dsn)
        stats = build_index_pgvector(
            docs_dir=docs_dir,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            postgres_dsn=postgres_dsn,
            pg_table=pg_table,
            reset_table=request.reset_table,
        )
        return {"backend": backend, "table": pg_table, "stats": stats}

    persist_dir = Path(request.persist_dir or cfg.persist_dir)
    stats = build_index(
        docs_dir=docs_dir,
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
    )
    return {"backend": backend, "persist_dir": str(persist_dir), "stats": stats}


@app.post("/v1/retrieve", dependencies=[Depends(_auth_dependency)])
def retrieve_api(request: RetrieveRequest) -> dict[str, object]:
    cfg = load_config()
    ensure_openai_api_key()

    backend = request.backend or cfg.backend
    retriever = _create_retriever(
        backend=backend,
        persist_dir=Path(request.persist_dir or cfg.persist_dir),
        embedding_model=request.embedding_model or cfg.embedding_model,
        embedding_dimensions=(
            request.embedding_dimensions if request.embedding_dimensions is not None else cfg.embedding_dimensions
        ),
        top_k=request.top_k,
        topics=_normalize_topics(request.topics),
        postgres_dsn=request.postgres_dsn or cfg.postgres_dsn,
        pg_table=request.pg_table or cfg.pgvector_table,
    )
    chunks = retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        code_only=request.code_only,
        topics=_normalize_topics(request.topics),
    )
    return {
        "backend": backend,
        "routing": retriever.last_route_summary(),
        "chunks": [item.model_dump() for item in _chunks_to_models(chunks)],
    }


@app.post("/v1/ask", dependencies=[Depends(_auth_dependency)])
def ask_api(request: AskRequest) -> dict[str, str]:
    from km_agent.agent import RagAgentSession

    cfg = load_config()
    ensure_openai_api_key()

    backend = request.backend or cfg.backend
    docs_dir = Path(request.docs_dir or cfg.docs_dir)
    retriever = _create_retriever(
        backend=backend,
        persist_dir=Path(request.persist_dir or cfg.persist_dir),
        embedding_model=request.embedding_model or cfg.embedding_model,
        embedding_dimensions=(
            request.embedding_dimensions if request.embedding_dimensions is not None else cfg.embedding_dimensions
        ),
        top_k=request.top_k,
        topics=_normalize_topics(request.topics),
        postgres_dsn=request.postgres_dsn or cfg.postgres_dsn,
        pg_table=request.pg_table or cfg.pgvector_table,
    )
    session = RagAgentSession(
        retriever=retriever,
        docs_dir=docs_dir,
        model=request.model or cfg.chat_model,
    )
    answer = session.ask(request.question)
    return {"backend": backend, "routing": retriever.last_route_summary(), "answer": answer}


def run() -> None:
    host = os.getenv("KM_AGENT_API_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.getenv("KM_AGENT_API_PORT", "8000"))
    uvicorn.run("km_agent.api:app", host=host, port=port, reload=False)
