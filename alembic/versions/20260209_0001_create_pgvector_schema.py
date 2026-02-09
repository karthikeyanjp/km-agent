"""create pgvector schema objects

Revision ID: 20260209_0001
Revises: 
Create Date: 2026-02-09 10:00:00
"""
from __future__ import annotations

import os
import re
import warnings

from alembic import op


revision = "20260209_0001"
down_revision = None
branch_labels = None
depends_on = None

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _table_parts() -> tuple[str, str]:
    value = os.getenv("PGVECTOR_TABLE", "km_agent_chunks").strip() or "km_agent_chunks"
    if "." in value:
        schema, table = value.split(".", 1)
        schema = schema.strip()
        table = table.strip()
    else:
        schema = "public"
        table = value
    if not _IDENT_RE.fullmatch(schema) or not _IDENT_RE.fullmatch(table):
        raise ValueError(f"Invalid PGVECTOR_TABLE value: {value!r}")
    return schema, table


def _embedding_dim() -> int:
    raw = os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "2000").strip() or "2000"
    value = int(raw)
    if value < 1:
        raise ValueError("OPENAI_EMBEDDING_DIMENSIONS must be >= 1")
    return value


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def upgrade() -> None:
    schema, table = _table_parts()
    dim = _embedding_dim()

    table_ref = f"{_q(schema)}.{_q(table)}"
    topic_idx = _q(f"{table}_topic_idx")
    path_idx = _q(f"{table}_path_idx")
    ivf_idx = _q(f"{table}_embedding_ivfflat_idx")

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table_ref} (
            chunk_id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            path TEXT NOT NULL,
            heading TEXT NOT NULL,
            is_code BOOLEAN NOT NULL,
            language TEXT NOT NULL,
            mkdocs_directive BOOLEAN NOT NULL,
            content TEXT NOT NULL,
            embedding vector({dim})
        )
        """
    )
    op.execute(f"CREATE INDEX IF NOT EXISTS {topic_idx} ON {table_ref} (topic)")
    op.execute(f"CREATE INDEX IF NOT EXISTS {path_idx} ON {table_ref} (path)")
    if dim <= 2000:
        try:
            op.execute("SET maintenance_work_mem = '256MB'")
            op.execute(
                f"CREATE INDEX IF NOT EXISTS {ivf_idx} ON {table_ref} USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping IVFFlat index creation in migration: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


def downgrade() -> None:
    schema, table = _table_parts()
    table_ref = f"{_q(schema)}.{_q(table)}"
    op.execute(f"DROP TABLE IF EXISTS {table_ref}")
