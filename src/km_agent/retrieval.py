from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from llama_index.embeddings.openai import OpenAIEmbedding

from km_agent.indexing import load_index
from km_agent.pgvector_backend import query_pgvector_rows


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass(frozen=True)
class RetrievedChunk:
    topic: str
    text: str
    path: str
    heading: str
    is_code: bool
    language: str
    score: float


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_RE.findall(text)}


class KnowledgeRetriever:
    def __init__(self, top_k: int = 8, default_topics: list[str] | None = None):
        self._top_k = top_k
        self._default_topics = self._normalize_topics(default_topics)
        self._backend = "local"
        self._retriever = None
        self._postgres_dsn = ""
        self._pg_table = ""
        self._embed_model = None

    @classmethod
    def from_persist_dir(
        cls,
        persist_dir: Path,
        embedding_model: str,
        embedding_dimensions: int | None = None,
        top_k: int = 8,
        default_topics: list[str] | None = None,
    ) -> "KnowledgeRetriever":
        retriever = cls(top_k=top_k, default_topics=default_topics)
        index = load_index(
            persist_dir=persist_dir,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
        )
        retriever._backend = "local"
        retriever._retriever = index.as_retriever(similarity_top_k=max(top_k * 3, top_k))
        return retriever

    @classmethod
    def from_pgvector(
        cls,
        postgres_dsn: str,
        pg_table: str,
        embedding_model: str,
        embedding_dimensions: int | None = None,
        top_k: int = 8,
        default_topics: list[str] | None = None,
    ) -> "KnowledgeRetriever":
        retriever = cls(top_k=top_k, default_topics=default_topics)
        retriever._backend = "postgres"
        retriever._postgres_dsn = postgres_dsn
        retriever._pg_table = pg_table
        kwargs = {"model": embedding_model}
        if embedding_dimensions is not None:
            kwargs["dimensions"] = embedding_dimensions
        retriever._embed_model = OpenAIEmbedding(**kwargs)
        return retriever

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        code_only: bool = False,
        topics: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        limit = top_k or self._top_k
        topic_filter = self._normalize_topics(topics) or self._default_topics
        query_tokens = _tokenize(query)
        candidate_limit = max(limit * 3, limit)

        if self._backend == "postgres":
            raw_results = self._retrieve_pgvector_candidates(
                query=query,
                top_k=candidate_limit,
                code_only=code_only,
                topic_filter=topic_filter,
            )
        else:
            raw_results = self._retrieve_local_candidates(query=query)

        ranked: list[tuple[float, RetrievedChunk]] = []
        for item in raw_results:
            metadata = item["metadata"]
            topic = item["topic"]
            if topic_filter and topic not in topic_filter:
                continue
            is_code = bool(metadata.get("is_code", item["is_code"]))
            if code_only and not is_code:
                continue

            text = item["text"]
            vector_score = float(item["vector_score"])
            lexical = self._lexical_overlap(query_tokens, text)
            final_score = 0.85 * vector_score + 0.15 * lexical

            ranked.append(
                (
                    final_score,
                    RetrievedChunk(
                        topic=topic,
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
                    f"[{i}] topic: {chunk.topic} | {chunk.path} | heading: {chunk.heading} | type: {chunk_type} | "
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

    @staticmethod
    def _normalize_topics(topics: list[str] | None) -> set[str] | None:
        if not topics:
            return None
        normalized = {topic.strip().lower() for topic in topics if topic and topic.strip()}
        return normalized or None

    def _retrieve_local_candidates(self, query: str) -> list[dict]:
        if self._retriever is None:
            raise RuntimeError("Local retriever is not initialized.")
        nodes = self._retriever.retrieve(query)
        results: list[dict] = []
        for item in nodes:
            node = item.node
            metadata = node.metadata or {}
            raw_topic = str(metadata.get("topic", "_root")).strip()
            topic = raw_topic.lower() or "_root"
            results.append(
                {
                    "topic": topic,
                    "metadata": metadata,
                    "is_code": bool(metadata.get("is_code", False)),
                    "text": node.get_content(metadata_mode="none"),
                    "vector_score": float(item.score or 0.0),
                }
            )
        return results

    def _retrieve_pgvector_candidates(
        self,
        query: str,
        top_k: int,
        code_only: bool,
        topic_filter: set[str] | None,
    ) -> list[dict]:
        if self._embed_model is None:
            raise RuntimeError("Postgres retriever is not initialized.")
        query_embedding = self._embed_model.get_text_embedding(query)
        rows = query_pgvector_rows(
            postgres_dsn=self._postgres_dsn,
            table_name=self._pg_table,
            query_embedding=query_embedding,
            top_k=top_k,
            code_only=code_only,
            topics=sorted(topic_filter) if topic_filter else None,
        )
        results: list[dict] = []
        for row in rows:
            topic = str(row.get("topic", "_root")).strip().lower() or "_root"
            path = str(row.get("path", ""))
            heading = str(row.get("heading", "root"))
            is_code = bool(row.get("is_code", False))
            language = str(row.get("language", ""))
            text = str(row.get("text", ""))
            metadata = {
                "topic": topic,
                "path": path,
                "heading": heading,
                "is_code": is_code,
                "language": language,
            }
            results.append(
                {
                    "topic": topic,
                    "metadata": metadata,
                    "is_code": is_code,
                    "text": text,
                    "vector_score": float(row.get("score", 0.0)),
                }
            )
        return results
