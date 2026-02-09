from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.openai import OpenAIEmbedding

from km_agent.ingestion import ChunkRecord, load_markdown_documents


def build_index(docs_dir: Path, persist_dir: Path, embedding_model: str) -> dict[str, int]:
    docs, records = load_markdown_documents(docs_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    Settings.embed_model = OpenAIEmbedding(model=embedding_model)
    index = VectorStoreIndex.from_documents(docs, show_progress=True)
    index.storage_context.persist(persist_dir=str(persist_dir))
    _write_manifest(persist_dir, records)

    return {
        "documents": len(docs),
        "chunks": len(records),
        "files": len({r.path for r in records}),
        "topics": len({r.topic for r in records}),
    }


def load_index(persist_dir: Path, embedding_model: str):
    Settings.embed_model = OpenAIEmbedding(model=embedding_model)
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    return load_index_from_storage(storage_context)


def _write_manifest(persist_dir: Path, records: list[ChunkRecord]) -> None:
    manifest_path = persist_dir / "chunks.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")
