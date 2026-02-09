from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import sql


@dataclass(frozen=True)
class PgVectorRow:
    chunk_id: str
    topic: str
    path: str
    heading: str
    is_code: bool
    language: str
    mkdocs_directive: bool
    content: str
    embedding: list[float]


IVFFLAT_MAX_DIMS = 2000


def ensure_pgvector_table(postgres_dsn: str, table_name: str, embedding_dim: int, reset_table: bool = False) -> None:
    schema_name, bare_table_name = _split_table_name(table_name)
    table_ident = sql.Identifier(schema_name, bare_table_name)
    with psycopg.connect(postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            if reset_table:
                cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table_ident))
            cur.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {} (
                        chunk_id TEXT PRIMARY KEY,
                        topic TEXT NOT NULL,
                        path TEXT NOT NULL,
                        heading TEXT NOT NULL,
                        is_code BOOLEAN NOT NULL,
                        language TEXT NOT NULL,
                        mkdocs_directive BOOLEAN NOT NULL,
                        content TEXT NOT NULL,
                        embedding vector({})
                    )
                    """
                ).format(table_ident, sql.SQL(str(embedding_dim)))
            )
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (topic)").format(
                    sql.Identifier(f"{bare_table_name}_topic_idx"),
                    table_ident,
                )
            )
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (path)").format(
                    sql.Identifier(f"{bare_table_name}_path_idx"),
                    table_ident,
                )
            )


def upsert_pgvector_rows(
    postgres_dsn: str,
    table_name: str,
    rows: list[PgVectorRow],
    create_embedding_index: bool = True,
) -> int:
    if not rows:
        return 0

    schema_name, bare_table_name = _split_table_name(table_name)
    table_ident = sql.Identifier(schema_name, bare_table_name)
    statement = sql.SQL(
        """
        INSERT INTO {} (
            chunk_id, topic, path, heading, is_code, language, mkdocs_directive, content, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (chunk_id)
        DO UPDATE SET
            topic = EXCLUDED.topic,
            path = EXCLUDED.path,
            heading = EXCLUDED.heading,
            is_code = EXCLUDED.is_code,
            language = EXCLUDED.language,
            mkdocs_directive = EXCLUDED.mkdocs_directive,
            content = EXCLUDED.content,
            embedding = EXCLUDED.embedding
        """
    ).format(table_ident)

    payloads = [
        (
            row.chunk_id,
            row.topic,
            row.path,
            row.heading,
            row.is_code,
            row.language,
            row.mkdocs_directive,
            row.content,
            _vector_literal(row.embedding),
        )
        for row in rows
    ]

    with psycopg.connect(postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.executemany(statement, payloads)
            if create_embedding_index:
                embedding_dim = len(rows[0].embedding)
                if embedding_dim <= IVFFLAT_MAX_DIMS:
                    # Raise memory budget for index build in this session.
                    cur.execute("SET maintenance_work_mem = '256MB'")
                    try:
                        cur.execute(
                            sql.SQL(
                                "CREATE INDEX IF NOT EXISTS {} ON {} USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
                            ).format(
                                sql.Identifier(f"{bare_table_name}_embedding_ivfflat_idx"),
                                table_ident,
                            )
                        )
                    except psycopg.errors.ProgramLimitExceeded as exc:
                        warnings.warn(
                            (
                                f"Skipping IVFFlat index for {table_name}: {exc}. "
                                "Retrieval still works via exact search; increase maintenance_work_mem "
                                "or reduce index lists if ANN index is required."
                            ),
                            RuntimeWarning,
                            stacklevel=2,
                        )
                else:
                    warnings.warn(
                        (
                            f"Skipping IVFFlat index for {table_name}: embedding dimension {embedding_dim} exceeds "
                            f"pgvector IVFFlat limit ({IVFFLAT_MAX_DIMS}). "
                            "Set OPENAI_EMBEDDING_DIMENSIONS=2000 (or lower) or use text-embedding-3-small."
                        ),
                        RuntimeWarning,
                        stacklevel=2,
                    )
                cur.execute(sql.SQL("ANALYZE {}").format(table_ident))
    return len(rows)


def query_pgvector_rows(
    postgres_dsn: str,
    table_name: str,
    query_embedding: list[float],
    top_k: int,
    code_only: bool = False,
    topics: list[str] | None = None,
) -> list[dict[str, Any]]:
    schema_name, bare_table_name = _split_table_name(table_name)
    table_ident = sql.Identifier(schema_name, bare_table_name)

    clauses = []
    params: list[Any] = []
    if code_only:
        clauses.append(sql.SQL("is_code = TRUE"))
    if topics:
        normalized_topics = [topic.strip().lower() for topic in topics if topic.strip()]
        if normalized_topics:
            clauses.append(sql.SQL("lower(topic) = ANY(%s)"))
            params.append(normalized_topics)

    where_sql = sql.SQL("")
    if clauses:
        where_sql = sql.SQL(" WHERE ") + sql.SQL(" AND ").join(clauses)

    query = sql.SQL(
        """
        SELECT topic, path, heading, is_code, language, content, (1 - (embedding <=> %s::vector)) AS score
        FROM {}
        {}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """
    ).format(table_ident, where_sql)

    vector = _vector_literal(query_embedding)
    run_params = [vector, *params, vector, top_k]

    with psycopg.connect(postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(query, run_params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        topic, path, heading, is_code, language, content, score = row
        results.append(
            {
                "topic": str(topic),
                "path": str(path),
                "heading": str(heading),
                "is_code": bool(is_code),
                "language": str(language or ""),
                "text": str(content),
                "score": float(score or 0.0),
            }
        )
    return results


def list_pgvector_topics(
    postgres_dsn: str,
    table_name: str,
) -> list[str]:
    schema_name, bare_table_name = _split_table_name(table_name)
    table_ident = sql.Identifier(schema_name, bare_table_name)

    query = sql.SQL(
        """
        SELECT DISTINCT lower(topic) AS topic
        FROM {}
        WHERE topic IS NOT NULL AND topic <> ''
        ORDER BY topic
        """
    ).format(table_ident)

    with psycopg.connect(postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
    return [str(row[0]).strip().lower() for row in rows if row and row[0]]


def _split_table_name(table_name: str) -> tuple[str, str]:
    value = table_name.strip()
    if not value:
        raise ValueError("PGVECTOR_TABLE must not be empty.")
    if "." in value:
        schema_name, bare_table_name = value.split(".", 1)
        schema = schema_name.strip()
        table = bare_table_name.strip()
        if not schema or not table:
            raise ValueError(f"Invalid table name: {table_name}")
        return schema, table
    return "public", value


def _vector_literal(values: list[float]) -> str:
    # pgvector accepts bracket notation for vectors in text form.
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"
