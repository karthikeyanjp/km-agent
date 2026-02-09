from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from km_agent.retrieval import KnowledgeRetriever


SYSTEM_PROMPT = """You are a documentation knowledge agent.

Rules:
1. Use tools when the answer needs factual support from docs.
2. Prefer direct evidence from retrieved chunks.
3. Always cite sources using [n] where n matches the tool output block number.
4. If the evidence is insufficient, say so clearly.
5. For code/config questions, include concise code snippets from retrieved content.
"""


HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


class RagAgentSession:
    def __init__(
        self,
        retriever: KnowledgeRetriever,
        docs_dir: Path,
        model: str,
        max_tool_rounds: int = 4,
    ):
        self._retriever = retriever
        self._docs_dir = docs_dir.resolve()
        self._llm = ChatOpenAI(model=model, temperature=0)
        self._max_tool_rounds = max_tool_rounds
        self._tools = self._build_tools()
        self._tools_by_name = {t.name: t for t in self._tools}
        self._messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]

    def ask(self, question: str) -> str:
        llm_with_tools = self._llm.bind_tools(self._tools)
        self._messages.append(HumanMessage(content=question))

        for _ in range(self._max_tool_rounds):
            response = llm_with_tools.invoke(self._messages)
            self._messages.append(response)

            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                return _as_text(response.content)

            for call in tool_calls:
                tool_name = call.get("name", "")
                tool = self._tools_by_name.get(tool_name)
                if not tool:
                    tool_output = f"Tool '{tool_name}' not found."
                else:
                    try:
                        tool_output = tool.invoke(call.get("args", {}))
                    except Exception as exc:  # pragma: no cover
                        tool_output = f"Tool error in '{tool_name}': {exc}"
                self._messages.append(
                    ToolMessage(content=str(tool_output), tool_call_id=call["id"])
                )

        final = self._llm.invoke(self._messages + [HumanMessage(content="Finalize the answer now.")])
        self._messages.append(final)
        return _as_text(final.content)

    def _build_tools(self):
        retriever = self._retriever
        docs_dir = self._docs_dir

        @tool
        def search_docs(
            query: str,
            top_k: int = 6,
            code_only: bool = False,
            topics_csv: str = "",
        ) -> str:
            """Search documentation chunks. Optionally restrict to comma-separated topics."""
            topics = [t.strip() for t in topics_csv.split(",") if t.strip()] if topics_csv else None
            chunks = retriever.retrieve(query=query, top_k=top_k, code_only=code_only, topics=topics)
            route = retriever.last_route_summary()
            return f"Routing: {route}\n\n{retriever.format_chunks(chunks)}"

        @tool
        def read_source(path: str, heading: str = "", max_chars: int = 1800) -> str:
            """Read a markdown source file in docs. `path` can be relative path or start with docs/."""
            source_path = _resolve_doc_path(docs_dir, path)
            raw = source_path.read_text(encoding="utf-8")
            if heading:
                section = _extract_heading_section(raw, heading)
                if section:
                    raw = section
            raw = raw.strip()
            if len(raw) > max_chars:
                return raw[: max_chars - 3].rstrip() + "..."
            return raw

        return [search_docs, read_source]


def _resolve_doc_path(docs_dir: Path, user_path: str) -> Path:
    candidate = Path(user_path)
    if not candidate.is_absolute():
        if str(candidate).startswith("docs/"):
            candidate = docs_dir.parent / candidate
        else:
            candidate = docs_dir / candidate
    candidate = candidate.resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Path not found: {candidate}")
    if docs_dir not in candidate.parents and candidate != docs_dir:
        raise ValueError("Path must stay within docs directory.")
    return candidate


def _extract_heading_section(markdown_text: str, heading: str) -> str:
    lines = markdown_text.splitlines()
    target_heading = heading.strip().lower()
    start = -1
    start_level = 0

    for i, line in enumerate(lines):
        match = HEADING_RE.match(line)
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip().lower()
        if title == target_heading:
            start = i
            start_level = level
            break

    if start == -1:
        return ""

    end = len(lines)
    for i in range(start + 1, len(lines)):
        match = HEADING_RE.match(lines[i])
        if not match:
            continue
        level = len(match.group(1))
        if level <= start_level:
            end = i
            break

    return "\n".join(lines[start:end]).strip()


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content)
