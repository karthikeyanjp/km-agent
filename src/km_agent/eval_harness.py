from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from km_agent.retrieval import KnowledgeRetriever, RetrievedChunk


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    expected_topics: list[str]
    expected_paths: list[str]
    expected_keywords: list[str]
    expected_headings: list[str]
    code_only: bool
    top_k: int | None


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    query: str
    top_k: int
    hit_at_k: bool
    reciprocal_rank: float
    topic_recall: float | None
    path_recall: float | None
    keyword_recall: float | None
    heading_recall: float | None
    retrieved_topics: list[str]
    retrieved_paths: list[str]
    retrieved_headings: list[str]


@dataclass(frozen=True)
class EvalSummary:
    total_cases: int
    hit_rate: float
    mean_mrr: float
    mean_topic_recall: float | None
    mean_path_recall: float | None
    mean_keyword_recall: float | None
    mean_heading_recall: float | None


@dataclass(frozen=True)
class EvalReport:
    summary: EvalSummary
    cases: list[CaseResult]


def load_eval_cases(eval_file: Path) -> list[EvalCase]:
    payload = yaml.safe_load(eval_file.read_text(encoding="utf-8")) or {}
    if isinstance(payload, list):
        raw_cases = payload
    elif isinstance(payload, dict):
        raw_cases = payload.get("cases", [])
    else:
        raise ValueError(f"Unsupported eval format in {eval_file}")

    cases: list[EvalCase] = []
    for i, item in enumerate(raw_cases, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid case at index {i}: expected object")
        case_id = str(item.get("id") or f"case_{i}")
        query = str(item.get("query", "")).strip()
        if not query:
            raise ValueError(f"Case '{case_id}' has empty query")
        expected_topics = _string_list(item.get("expected_topics", []))
        expected_paths = _string_list(item.get("expected_paths", []))
        expected_keywords = _string_list(item.get("expected_keywords", []))
        expected_headings = _string_list(item.get("expected_headings", []))
        code_only = bool(item.get("code_only", False))
        top_k_value = item.get("top_k", None)
        top_k = int(top_k_value) if top_k_value is not None else None
        cases.append(
            EvalCase(
                case_id=case_id,
                query=query,
                expected_topics=expected_topics,
                expected_paths=expected_paths,
                expected_keywords=expected_keywords,
                expected_headings=expected_headings,
                code_only=code_only,
                top_k=top_k,
            )
        )
    return cases


def run_retrieval_eval(
    retriever: KnowledgeRetriever,
    cases: list[EvalCase],
    default_top_k: int = 8,
    topics: list[str] | None = None,
) -> EvalReport:
    results: list[CaseResult] = []

    for case in cases:
        top_k = case.top_k or default_top_k
        chunks = retriever.retrieve(
            query=case.query,
            top_k=top_k,
            code_only=case.code_only,
            topics=topics,
        )
        results.append(_score_case(case=case, chunks=chunks, top_k=top_k))

    summary = _build_summary(results)
    return EvalReport(summary=summary, cases=results)


def format_report(report: EvalReport) -> str:
    summary = report.summary
    lines = [
        "Retrieval Evaluation Summary",
        f"- total_cases: {summary.total_cases}",
        f"- hit_rate: {summary.hit_rate:.3f}",
        f"- mean_mrr: {summary.mean_mrr:.3f}",
        f"- mean_topic_recall: {_fmt_optional(summary.mean_topic_recall)}",
        f"- mean_path_recall: {_fmt_optional(summary.mean_path_recall)}",
        f"- mean_keyword_recall: {_fmt_optional(summary.mean_keyword_recall)}",
        f"- mean_heading_recall: {_fmt_optional(summary.mean_heading_recall)}",
        "",
        "Per-case",
    ]

    for case in report.cases:
        lines.append(
            (
                f"- {case.case_id}: hit@{case.top_k}={str(case.hit_at_k).lower()} "
                f"mrr={case.reciprocal_rank:.3f} topic_recall={_fmt_optional(case.topic_recall)} "
                f"path_recall={_fmt_optional(case.path_recall)} "
                f"keyword_recall={_fmt_optional(case.keyword_recall)} "
                f"heading_recall={_fmt_optional(case.heading_recall)}"
            )
        )
        if case.retrieved_topics:
            lines.append(f"  retrieved_topics: {', '.join(case.retrieved_topics[:5])}")
        if case.retrieved_paths:
            lines.append(f"  retrieved_paths: {', '.join(case.retrieved_paths[:5])}")
    return "\n".join(lines)


def write_report_json(report: EvalReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": asdict(report.summary),
        "cases": [asdict(case) for case in report.cases],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _score_case(case: EvalCase, chunks: list[RetrievedChunk], top_k: int) -> CaseResult:
    expected_topics = {topic.lower() for topic in case.expected_topics}
    expected_paths = {_normalize_path(p) for p in case.expected_paths}
    expected_keywords = {k.lower() for k in case.expected_keywords}
    expected_headings = {h.lower() for h in case.expected_headings}

    retrieved_topics = [chunk.topic for chunk in chunks]
    retrieved_paths = [_normalize_path(chunk.path) for chunk in chunks]
    retrieved_headings = [chunk.heading for chunk in chunks]
    retrieved_joined = "\n".join(chunk.text for chunk in chunks).lower()

    first_path_rank = _first_matching_rank(expected_paths, retrieved_paths)
    hit_at_k = first_path_rank is not None if expected_paths else False
    reciprocal_rank = (1.0 / first_path_rank) if first_path_rank else 0.0

    topic_recall: float | None
    if expected_topics:
        found_topics = {topic for topic in retrieved_topics if topic in expected_topics}
        topic_recall = len(found_topics) / max(len(expected_topics), 1)
    else:
        topic_recall = None

    path_recall: float | None
    if expected_paths:
        found_paths = {path for path in retrieved_paths if path in expected_paths}
        path_recall = len(found_paths) / max(len(expected_paths), 1)
    else:
        path_recall = None

    keyword_recall: float | None
    if expected_keywords:
        matched = sum(1 for keyword in expected_keywords if keyword in retrieved_joined)
        keyword_recall = matched / max(len(expected_keywords), 1)
    else:
        keyword_recall = None

    heading_recall: float | None
    if expected_headings:
        lowered_headings = [h.lower() for h in retrieved_headings]
        heading_matches = 0
        for expected_heading in expected_headings:
            if any(expected_heading in heading for heading in lowered_headings):
                heading_matches += 1
        heading_recall = heading_matches / max(len(expected_headings), 1)
    else:
        heading_recall = None

    return CaseResult(
        case_id=case.case_id,
        query=case.query,
        top_k=top_k,
        hit_at_k=hit_at_k,
        reciprocal_rank=reciprocal_rank,
        topic_recall=topic_recall,
        path_recall=path_recall,
        keyword_recall=keyword_recall,
        heading_recall=heading_recall,
        retrieved_topics=retrieved_topics,
        retrieved_paths=retrieved_paths,
        retrieved_headings=retrieved_headings,
    )


def _build_summary(results: list[CaseResult]) -> EvalSummary:
    total = len(results)
    hit_rate = _avg([1.0 if result.hit_at_k else 0.0 for result in results]) if total else 0.0
    mean_mrr = _avg([result.reciprocal_rank for result in results]) if total else 0.0
    mean_topic_recall = _avg_optional([result.topic_recall for result in results])
    mean_path_recall = _avg_optional([result.path_recall for result in results])
    mean_keyword_recall = _avg_optional([result.keyword_recall for result in results])
    mean_heading_recall = _avg_optional([result.heading_recall for result in results])
    return EvalSummary(
        total_cases=total,
        hit_rate=hit_rate,
        mean_mrr=mean_mrr,
        mean_topic_recall=mean_topic_recall,
        mean_path_recall=mean_path_recall,
        mean_keyword_recall=mean_keyword_recall,
        mean_heading_recall=mean_heading_recall,
    )


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"Expected list but got {type(value)}")
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_path(path: str) -> str:
    normalized = path.strip().replace("\\", "/")
    if normalized.startswith("docs/"):
        normalized = normalized[5:]
    return normalized


def _first_matching_rank(expected_paths: set[str], retrieved_paths: list[str]) -> int | None:
    if not expected_paths:
        return None
    for i, path in enumerate(retrieved_paths, start=1):
        if path in expected_paths:
            return i
    return None


def _avg(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _avg_optional(values: list[float | None]) -> float | None:
    numeric = [value for value in values if value is not None]
    if not numeric:
        return None
    return _avg(numeric)


def _fmt_optional(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"
