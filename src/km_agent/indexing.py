from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.openai import OpenAIEmbedding

from km_agent.ingestion import ChunkRecord, load_markdown_documents
from km_agent.pgvector_backend import PgVectorRow, ensure_pgvector_table, upsert_pgvector_rows


def build_index(
    docs_dir: Path,
    persist_dir: Path,
    embedding_model: str,
    embedding_dimensions: int | None = None,
) -> dict[str, int]:
    docs, records = load_markdown_documents(docs_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    Settings.embed_model = _create_openai_embedding(embedding_model=embedding_model, embedding_dimensions=embedding_dimensions)
    index = VectorStoreIndex.from_documents(docs, show_progress=True)
    index.storage_context.persist(persist_dir=str(persist_dir))
    _write_manifest(persist_dir, records)

    return {
        "documents": len(docs),
        "chunks": len(records),
        "files": len({r.path for r in records}),
        "topics": len({r.topic for r in records}),
    }


def build_index_pgvector(
    docs_dir: Path,
    embedding_model: str,
    embedding_dimensions: int | None,
    postgres_dsn: str,
    pg_table: str,
    reset_table: bool = False,
    batch_size: int = 64,
) -> dict[str, int]:
    _documents, records = load_markdown_documents(docs_dir)
    if not records:
        return {"documents": 0, "chunks": 0, "files": 0, "topics": 0}

    Settings.embed_model = _create_openai_embedding(embedding_model=embedding_model, embedding_dimensions=embedding_dimensions)
    embed_model = Settings.embed_model

    texts = [record.text for record in records]
    embeddings = _embed_texts(embed_model, texts, batch_size=batch_size)
    if not embeddings:
        return {"documents": 0, "chunks": 0, "files": 0, "topics": 0}

    embedding_dim = len(embeddings[0])
    ensure_pgvector_table(
        postgres_dsn=postgres_dsn,
        table_name=pg_table,
        embedding_dim=embedding_dim,
        reset_table=reset_table,
    )

    rows = [
        PgVectorRow(
            chunk_id=record.chunk_id,
            topic=record.topic,
            path=record.path,
            heading=record.heading,
            is_code=record.is_code,
            language=record.language,
            mkdocs_directive=record.has_mkdocs_directive,
            content=record.text,
            embedding=embeddings[i],
        )
        for i, record in enumerate(records)
    ]
    upserted = upsert_pgvector_rows(postgres_dsn=postgres_dsn, table_name=pg_table, rows=rows)

    return {
        "documents": upserted,
        "chunks": len(records),
        "files": len({r.path for r in records}),
        "topics": len({r.topic for r in records}),
    }


def load_index(persist_dir: Path, embedding_model: str, embedding_dimensions: int | None = None):
    Settings.embed_model = _create_openai_embedding(embedding_model=embedding_model, embedding_dimensions=embedding_dimensions)
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    return load_index_from_storage(storage_context)


def _write_manifest(persist_dir: Path, records: list[ChunkRecord]) -> None:
    manifest_path = persist_dir / "chunks.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")


def _embed_texts(embed_model, texts: list[str], batch_size: int = 64) -> list[list[float]]:
    if not texts:
        return []
    if hasattr(embed_model, "get_text_embedding_batch"):
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            vectors.extend(embed_model.get_text_embedding_batch(texts[i : i + batch_size]))
        return vectors
    return [embed_model.get_text_embedding(text) for text in texts]


def _create_openai_embedding(embedding_model: str, embedding_dimensions: int | None):
    kwargs = {"model": embedding_model}
    if embedding_dimensions is not None:
        kwargs["dimensions"] = embedding_dimensions
    return OpenAIEmbedding(**kwargs)
