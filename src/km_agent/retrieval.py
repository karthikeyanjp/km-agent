from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from km_agent.indexing import load_index


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    path: str
    heading: str
    is_code: bool
    language: str
    score: float


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_RE.findall(text)}


class KnowledgeRetriever:
    def __init__(self, index, top_k: int = 8):
        self._index = index
        self._top_k = top_k
        self._retriever = self._index.as_retriever(similarity_top_k=max(top_k * 3, top_k))

    @classmethod
    def from_persist_dir(cls, persist_dir: Path, embedding_model: str, top_k: int = 8) -> "KnowledgeRetriever":
        index = load_index(persist_dir=persist_dir, embedding_model=embedding_model)
        return cls(index=index, top_k=top_k)

    def retrieve(self, query: str, top_k: int | None = None, code_only: bool = False) -> list[RetrievedChunk]:
        limit = top_k or self._top_k
        raw_results = self._retriever.retrieve(query)
        query_tokens = _tokenize(query)

        ranked: list[tuple[float, RetrievedChunk]] = []
        for item in raw_results:
            node = item.node
            metadata = node.metadata or {}
            is_code = bool(metadata.get("is_code", False))
            if code_only and not is_code:
                continue

            text = node.get_content(metadata_mode="none")
            vector_score = float(item.score or 0.0)
            lexical = self._lexical_overlap(query_tokens, text)
            final_score = 0.85 * vector_score + 0.15 * lexical

            ranked.append(
                (
                    final_score,
                    RetrievedChunk(
                        text=text,
                        path=str(metadata.get("path", "")),
                        heading=str(metadata.get("heading", "root")),
                        is_code=is_code,
                        language=str(metadata.get("language", "")),
                        score=final_score,
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in ranked[:limit]]

    def format_chunks(self, chunks: list[RetrievedChunk], max_chars_per_chunk: int = 700) -> str:
        if not chunks:
            return "No matching documentation chunks were found."

        blocks: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            snippet = chunk.text.strip()
            if len(snippet) > max_chars_per_chunk:
                snippet = snippet[: max_chars_per_chunk - 3].rstrip() + "..."
            chunk_type = "code" if chunk.is_code else "doc"
            lang = chunk.language if chunk.language else "-"
            blocks.append(
                (
                    f"[{i}] {chunk.path} | heading: {chunk.heading} | type: {chunk_type} | "
                    f"lang: {lang} | score: {chunk.score:.4f}\n{snippet}"
                )
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _lexical_overlap(query_tokens: set[str], text: str) -> float:
        if not query_tokens:
            return 0.0
        text_tokens = _tokenize(text)
        if not text_tokens:
            return 0.0
        overlap = len(query_tokens.intersection(text_tokens))
        return overlap / max(len(query_tokens), 1)

