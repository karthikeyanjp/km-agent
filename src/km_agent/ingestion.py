from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from llama_index.core.schema import Document


HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)\n```", re.DOTALL)
MKDOCS_DIRECTIVE_RE = re.compile(r"^\s*(:::|!!!)\b", re.MULTILINE)


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    topic: str
    path: str
    heading: str
    text: str
    is_code: bool
    language: str
    has_mkdocs_directive: bool


def _md_files(docs_dir: Path) -> Iterator[Path]:
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".md":
            yield path


def _split_frontmatter(raw: str) -> tuple[str, str]:
    if not raw.startswith("---\n"):
        return "", raw
    end = raw.find("\n---\n", 4)
    if end == -1:
        return "", raw
    frontmatter = raw[: end + 5]
    body = raw[end + 5 :]
    return frontmatter.strip(), body


def _split_sections(body: str) -> list[tuple[str, str]]:
    lines = body.splitlines()
    sections: list[tuple[str, str]] = []
    heading_stack: list[str] = []
    buffer: list[str] = []
    current_heading = "root"

    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            if buffer:
                text = "\n".join(buffer).strip()
                if text:
                    sections.append((current_heading, text))
                buffer = []

            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            current_heading = " > ".join(heading_stack)
            buffer.append(line)
            continue

        buffer.append(line)

    if buffer:
        text = "\n".join(buffer).strip()
        if text:
            sections.append((current_heading, text))

    return sections


def _split_long_text(text: str, max_chars: int = 1200, overlap: int = 120) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            boundary = text.rfind("\n\n", start, end)
            if boundary <= start + (max_chars // 2):
                boundary = text.rfind("\n", start, end)
            if boundary <= start:
                boundary = end
        else:
            boundary = end

        chunk = text[start:boundary].strip()
        if chunk:
            chunks.append(chunk)
        if boundary >= text_len:
            break
        start = max(boundary - overlap, start + 1)

    return chunks


def _chunk_id(path: str, heading: str, index: int, is_code: bool, text: str) -> str:
    payload = f"{path}|{heading}|{index}|{is_code}|{text[:120]}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return digest


def _topic_from_rel_path(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) > 1:
        return parts[0]
    return "_root"


def _section_to_chunks(path: str, topic: str, heading: str, text: str) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    has_mkdocs_directive = bool(MKDOCS_DIRECTIVE_RE.search(text))

    # Extract code blocks and index them independently for code-centric queries.
    code_matches = list(FENCED_CODE_RE.finditer(text))
    prose_text = FENCED_CODE_RE.sub("\n[CODE_BLOCK]\n", text).strip()

    prose_parts = _split_long_text(prose_text, max_chars=1400, overlap=150)
    for i, part in enumerate(prose_parts):
        chunk_id = _chunk_id(path, heading, i, False, part)
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                topic=topic,
                path=path,
                heading=heading,
                text=part,
                is_code=False,
                language="",
                has_mkdocs_directive=has_mkdocs_directive,
            )
        )

    for i, match in enumerate(code_matches):
        language = (match.group(1) or "").strip().lower()
        code_body = match.group(2).strip()
        if not code_body:
            continue
        code_text = f"```{language}\n{code_body}\n```".strip()
        code_heading = f"{heading} [code]"
        chunk_id = _chunk_id(path, code_heading, i, True, code_body)
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                topic=topic,
                path=path,
                heading=code_heading,
                text=code_text,
                is_code=True,
                language=language,
                has_mkdocs_directive=has_mkdocs_directive,
            )
        )

    return chunks


def load_markdown_documents(docs_dir: Path) -> tuple[list[Document], list[ChunkRecord]]:
    docs_dir = docs_dir.resolve()
    documents: list[Document] = []
    records: list[ChunkRecord] = []

    for path in _md_files(docs_dir):
        rel_path = path.relative_to(docs_dir).as_posix()
        topic = _topic_from_rel_path(rel_path)
        raw = path.read_text(encoding="utf-8")
        frontmatter, body = _split_frontmatter(raw)
        sections = _split_sections(body)

        if frontmatter:
            fm_chunks = _split_long_text(frontmatter, max_chars=900, overlap=100)
            for i, part in enumerate(fm_chunks):
                record = ChunkRecord(
                    chunk_id=_chunk_id(rel_path, "frontmatter", i, False, part),
                    topic=topic,
                    path=rel_path,
                    heading="frontmatter",
                    text=part,
                    is_code=False,
                    language="",
                    has_mkdocs_directive=False,
                )
                records.append(record)

        for heading, section_text in sections:
            records.extend(_section_to_chunks(rel_path, topic, heading, section_text))

    for record in records:
        documents.append(
            Document(
                text=record.text,
                metadata={
                    "topic": record.topic,
                    "path": record.path,
                    "heading": record.heading,
                    "is_code": record.is_code,
                    "language": record.language,
                    "mkdocs_directive": record.has_mkdocs_directive,
                    "chunk_id": record.chunk_id,
                },
            )
        )

    return documents, records
