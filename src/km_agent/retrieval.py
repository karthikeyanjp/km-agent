from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llama_index.embeddings.openai import OpenAIEmbedding
from rank_bm25 import BM25Okapi

from km_agent.indexing import load_index
from km_agent.pgvector_backend import list_pgvector_topics, query_pgvector_rows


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


def _tokenize_list(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class KnowledgeRetriever:
    def __init__(self, top_k: int = 8, default_topics: list[str] | None = None):
        self._top_k = top_k
        self._default_topics = self._normalize_topics(default_topics)
        self._backend = "local"
        self._index = None
        self._postgres_dsn = ""
        self._pg_table = ""
        self._embed_model = None
        self._known_topics: set[str] = set()
        self._last_route_summary = "global"
        self._vector_weight = 0.70
        self._bm25_weight = 0.20
        self._lexical_weight = 0.10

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
        retriever._index = index
        retriever._known_topics = _load_topics_from_manifest(persist_dir)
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
        try:
            retriever._known_topics = set(list_pgvector_topics(postgres_dsn=postgres_dsn, table_name=pg_table))
        except Exception:
            retriever._known_topics = set()
        return retriever

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        code_only: bool = False,
        topics: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        limit = max(1, top_k or self._top_k)
        explicit_topic_filter = self._normalize_topics(topics) or self._default_topics
        query_tokens = _tokenize(query)
        candidate_limit = max(limit * 3, limit)

        if explicit_topic_filter:
            self._last_route_summary = f"manual:{','.join(sorted(explicit_topic_filter))}"
            raw_results = self._fetch_candidates(
                query=query,
                top_k=candidate_limit,
                code_only=code_only,
                topic_filter=explicit_topic_filter,
            )
            return self._rank_candidates(
                query=query,
                raw_results=raw_results,
                query_tokens=query_tokens,
                limit=limit,
                code_only=code_only,
                topic_filter=explicit_topic_filter,
            )

        routed_topics, probe_results = self._route_topics(
            query=query,
            query_tokens=query_tokens,
            code_only=code_only,
            candidate_limit=candidate_limit,
        )

        if routed_topics:
            routed_results = self._fetch_candidates(
                query=query,
                top_k=candidate_limit,
                code_only=code_only,
                topic_filter=routed_topics,
            )
            ranked_routed = self._rank_candidates(
                query=query,
                raw_results=routed_results,
                query_tokens=query_tokens,
                limit=limit,
                code_only=code_only,
                topic_filter=routed_topics,
            )
            if not self._should_fallback_to_global(ranked_routed, limit):
                self._last_route_summary = f"auto:{','.join(sorted(routed_topics))}"
                return ranked_routed
            if probe_results is None:
                probe_results = self._fetch_candidates(
                    query=query,
                    top_k=candidate_limit,
                    code_only=code_only,
                    topic_filter=None,
                )
            ranked_global = self._rank_candidates(
                query=query,
                raw_results=probe_results,
                query_tokens=query_tokens,
                limit=limit,
                code_only=code_only,
                topic_filter=None,
            )
            if len(ranked_global) >= len(ranked_routed):
                self._last_route_summary = (
                    f"auto:{','.join(sorted(routed_topics))} -> fallback:global"
                )
                return ranked_global
            self._last_route_summary = f"auto:{','.join(sorted(routed_topics))}"
            return ranked_routed

        if probe_results is None:
            probe_results = self._fetch_candidates(
                query=query,
                top_k=candidate_limit,
                code_only=code_only,
                topic_filter=None,
            )
        self._last_route_summary = "auto:none -> global"
        return self._rank_candidates(
            query=query,
            raw_results=probe_results,
            query_tokens=query_tokens,
            limit=limit,
            code_only=code_only,
            topic_filter=None,
        )

    def known_topics(self) -> list[str]:
        return sorted(self._known_topics)

    def last_route_summary(self) -> str:
        return self._last_route_summary

    def _rank_candidates(
        self,
        query: str,
        raw_results: list[dict[str, Any]],
        query_tokens: set[str],
        limit: int,
        code_only: bool,
        topic_filter: set[str] | None,
    ) -> list[RetrievedChunk]:
        filtered: list[dict[str, Any]] = []
        for item in raw_results:
            metadata = item["metadata"]
            topic = item["topic"]
            if topic_filter and topic not in topic_filter:
                continue
            is_code = bool(metadata.get("is_code", item["is_code"]))
            if code_only and not is_code:
                continue
            filtered.append(item)

        if not filtered:
            return []

        texts = [str(item["text"]) for item in filtered]
        vector_scores = [float(item["vector_score"]) for item in filtered]
        lexical_scores = [self._lexical_overlap(query_tokens, text) for text in texts]
        bm25_scores = self._bm25_scores(query, texts)

        normalized_vector = self._normalize_scores(vector_scores)
        normalized_bm25 = self._normalize_scores(bm25_scores)

        ranked: list[tuple[float, RetrievedChunk]] = []
        for i, item in enumerate(filtered):
            metadata = item["metadata"]
            text = texts[i]
            final_score = (
                self._vector_weight * normalized_vector[i]
                + self._bm25_weight * normalized_bm25[i]
                + self._lexical_weight * lexical_scores[i]
            )
            ranked.append(
                (
                    final_score,
                    RetrievedChunk(
                        topic=item["topic"],
                        text=text,
                        path=str(metadata.get("path", "")),
                        heading=str(metadata.get("heading", "root")),
                        is_code=bool(metadata.get("is_code", item["is_code"])),
                        language=str(metadata.get("language", "")),
                        score=final_score,
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in ranked[:limit]]

    def _fetch_candidates(
        self,
        query: str,
        top_k: int,
        code_only: bool,
        topic_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        if self._backend == "postgres":
            return self._retrieve_pgvector_candidates(
                query=query,
                top_k=top_k,
                code_only=code_only,
                topic_filter=topic_filter,
            )
        return self._retrieve_local_candidates(query=query, top_k=top_k)

    def _route_topics(
        self,
        query: str,
        query_tokens: set[str],
        code_only: bool,
        candidate_limit: int,
    ) -> tuple[set[str] | None, list[dict[str, Any]] | None]:
        if len(self._known_topics) <= 1:
            return None, None

        lexical_topics = self._lexical_topic_route(query=query, query_tokens=query_tokens)
        if lexical_topics:
            return lexical_topics, None

        probe_results = self._fetch_candidates(
            query=query,
            top_k=max(candidate_limit, 18),
            code_only=code_only,
            topic_filter=None,
        )
        semantic_topics = self._semantic_topic_route(probe_results)
        return semantic_topics, probe_results

    def _lexical_topic_route(self, query: str, query_tokens: set[str]) -> set[str] | None:
        query_lower = query.lower()
        scores: list[tuple[str, int]] = []

        for topic in sorted(self._known_topics):
            topic_tokens = _tokenize(topic)
            if not topic_tokens and topic != "_root":
                continue
            score = 0
            if topic in query_lower:
                score += 3
            score += len(query_tokens.intersection(topic_tokens)) * 2
            if score > 0:
                scores.append((topic, score))

        if not scores:
            return None

        scores.sort(key=lambda item: item[1], reverse=True)
        if len(scores) == 1:
            return {scores[0][0]}

        best_topic, best_score = scores[0]
        second_score = scores[1][1]
        if best_score >= second_score + 2:
            return {best_topic}
        top_topics = [topic for topic, score in scores if score == best_score]
        return set(top_topics[:2])

    @staticmethod
    def _semantic_topic_route(probe_results: list[dict[str, Any]]) -> set[str] | None:
        if not probe_results:
            return None

        by_topic: dict[str, dict[str, float]] = {}
        for row in probe_results:
            topic = str(row.get("topic", "")).strip().lower()
            if not topic:
                continue
            bucket = by_topic.setdefault(topic, {"score_sum": 0.0, "hits": 0.0})
            bucket["score_sum"] += max(float(row.get("vector_score", 0.0)), 0.0)
            bucket["hits"] += 1.0

        if not by_topic:
            return None

        ranked_topics: list[tuple[str, float, float]] = []
        for topic, payload in by_topic.items():
            hits = payload["hits"]
            base = payload["score_sum"] / max(hits, 1.0)
            routed_score = base + min(hits, 3.0) * 0.03
            ranked_topics.append((topic, routed_score, hits))

        ranked_topics.sort(key=lambda item: item[1], reverse=True)
        if len(ranked_topics) == 1:
            return {ranked_topics[0][0]}

        best_topic, best_score, best_hits = ranked_topics[0]
        second_topic, second_score, second_hits = ranked_topics[1]

        if best_score >= second_score * 1.15:
            return {best_topic}
        if best_hits >= 2 and best_score >= second_score * 1.05:
            return {best_topic}
        if (best_hits + second_hits) >= 3:
            return {best_topic, second_topic}
        return None

    @staticmethod
    def _should_fallback_to_global(routed_chunks: list[RetrievedChunk], limit: int) -> bool:
        if not routed_chunks:
            return True
        minimum = max(1, min(3, limit // 2 if limit > 1 else 1))
        if len(routed_chunks) < minimum:
            return True
        return routed_chunks[0].score < 0.20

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
    def _bm25_scores(query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        query_tokens = _tokenize_list(query)
        if not query_tokens:
            return [0.0 for _ in texts]

        corpus_tokens: list[list[str]] = []
        for text in texts:
            tokens = _tokenize_list(text)
            corpus_tokens.append(tokens if tokens else ["_empty_"])
        bm25 = BM25Okapi(corpus_tokens)
        return [float(score) for score in bm25.get_scores(query_tokens)]

    @staticmethod
    def _normalize_scores(scores: list[float]) -> list[float]:
        if not scores:
            return []
        max_score = max(scores)
        min_score = min(scores)
        if max_score - min_score <= 1e-9:
            return [1.0 if max_score > 0 else 0.0 for _ in scores]
        return [(score - min_score) / (max_score - min_score) for score in scores]

    @staticmethod
    def _normalize_topics(topics: list[str] | None) -> set[str] | None:
        if not topics:
            return None
        normalized = {topic.strip().lower() for topic in topics if topic and topic.strip()}
        return normalized or None

    def _retrieve_local_candidates(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if self._index is None:
            raise RuntimeError("Local retriever is not initialized.")
        retriever = self._index.as_retriever(similarity_top_k=max(top_k, self._top_k))
        nodes = retriever.retrieve(query)
        results: list[dict[str, Any]] = []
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
    ) -> list[dict[str, Any]]:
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
        results: list[dict[str, Any]] = []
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


def _load_topics_from_manifest(persist_dir: Path) -> set[str]:
    manifest_path = persist_dir / "chunks.jsonl"
    if not manifest_path.exists():
        return set()

    topics: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = line.strip()
            if not row:
                continue
            try:
                payload = json.loads(row)
            except json.JSONDecodeError:
                continue
            topic = str(payload.get("topic", "")).strip().lower()
            if topic:
                topics.add(topic)
    return topics
