from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    backend: str
    docs_dir: Path
    persist_dir: Path
    chat_model: str
    embedding_model: str
    embedding_dimensions: int | None
    postgres_dsn: str
    pgvector_table: str


def load_config() -> AppConfig:
    load_dotenv()
    backend = os.getenv("RAG_BACKEND", "local").strip().lower()
    docs_dir = Path(os.getenv("RAG_DOCS_DIR", "docs"))
    persist_dir = Path(os.getenv("RAG_PERSIST_DIR", ".rag/index"))
    chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    raw_embedding_dimensions = os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "").strip()
    embedding_dimensions: int | None = int(raw_embedding_dimensions) if raw_embedding_dimensions else None
    postgres_dsn = os.getenv("POSTGRES_DSN", "").strip()
    pgvector_table = os.getenv("PGVECTOR_TABLE", "km_agent_chunks").strip()
    return AppConfig(
        backend=backend,
        docs_dir=docs_dir,
        persist_dir=persist_dir,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        postgres_dsn=postgres_dsn,
        pgvector_table=pgvector_table,
    )


def ensure_openai_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your environment or .env.")


def ensure_postgres_dsn(dsn: str) -> None:
    if not dsn.strip():
        raise RuntimeError("POSTGRES_DSN is not set. Add it to your environment or .env.")
