from __future__ import annotations

from pathlib import Path

import typer
from dotenv import load_dotenv

from km_agent.agent import RagAgentSession
from km_agent.config import ensure_openai_api_key, load_config
from km_agent.eval_harness import format_report, load_eval_cases, run_retrieval_eval, write_report_json
from km_agent.indexing import build_index
from km_agent.retrieval import KnowledgeRetriever


app = typer.Typer(help="Agentic RAG over local MkDocs-style markdown.")


def _normalize_topic_inputs(topics: list[str] | None) -> list[str] | None:
    if not topics:
        return None
    normalized: list[str] = []
    for raw in topics:
        for token in raw.split(","):
            value = token.strip().lower()
            if value and value not in normalized:
                normalized.append(value)
    return normalized or None


@app.command("build-index")
def build_index_cmd(
    docs_dir: Path | None = typer.Option(None, help="Path to docs directory."),
    persist_dir: Path | None = typer.Option(None, help="Path to index persistence directory."),
    embedding_model: str | None = typer.Option(None, help="OpenAI embedding model name."),
) -> None:
    """Build vector index from markdown docs."""
    load_dotenv()
    cfg = load_config()
    ensure_openai_api_key()

    docs_dir = docs_dir or cfg.docs_dir
    persist_dir = persist_dir or cfg.persist_dir
    embedding_model = embedding_model or cfg.embedding_model

    if not docs_dir.exists():
        raise typer.BadParameter(f"Docs directory does not exist: {docs_dir}")

    stats = build_index(docs_dir=docs_dir, persist_dir=persist_dir, embedding_model=embedding_model)
    typer.echo(
        "Index built in "
        f"{persist_dir} | topics={stats['topics']} files={stats['files']} "
        f"chunks={stats['chunks']} documents={stats['documents']}"
    )


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(..., help="Question to ask."),
    persist_dir: Path | None = typer.Option(None, help="Path to index persistence directory."),
    docs_dir: Path | None = typer.Option(None, help="Path to docs directory."),
    model: str | None = typer.Option(None, help="OpenAI chat model."),
    embedding_model: str | None = typer.Option(None, help="OpenAI embedding model."),
    top_k: int = typer.Option(8, help="Retriever top-k."),
    topic: list[str] | None = typer.Option(
        None, "--topic", help="Restrict retrieval to topic(s). Repeat or pass comma-separated values."
    ),
) -> None:
    """Ask one question using the existing index."""
    load_dotenv()
    cfg = load_config()
    ensure_openai_api_key()

    persist_dir = persist_dir or cfg.persist_dir
    docs_dir = docs_dir or cfg.docs_dir
    model = model or cfg.chat_model
    embedding_model = embedding_model or cfg.embedding_model
    topic_filters = _normalize_topic_inputs(topic)

    retriever = KnowledgeRetriever.from_persist_dir(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        top_k=top_k,
        default_topics=topic_filters,
    )
    session = RagAgentSession(retriever=retriever, docs_dir=docs_dir, model=model)
    answer = session.ask(question)
    typer.echo(answer)


@app.command("chat")
def chat_cmd(
    persist_dir: Path | None = typer.Option(None, help="Path to index persistence directory."),
    docs_dir: Path | None = typer.Option(None, help="Path to docs directory."),
    model: str | None = typer.Option(None, help="OpenAI chat model."),
    embedding_model: str | None = typer.Option(None, help="OpenAI embedding model."),
    top_k: int = typer.Option(8, help="Retriever top-k."),
    topic: list[str] | None = typer.Option(
        None, "--topic", help="Restrict retrieval to topic(s). Repeat or pass comma-separated values."
    ),
) -> None:
    """Start interactive chat session."""
    load_dotenv()
    cfg = load_config()
    ensure_openai_api_key()

    persist_dir = persist_dir or cfg.persist_dir
    docs_dir = docs_dir or cfg.docs_dir
    model = model or cfg.chat_model
    embedding_model = embedding_model or cfg.embedding_model
    topic_filters = _normalize_topic_inputs(topic)

    retriever = KnowledgeRetriever.from_persist_dir(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        top_k=top_k,
        default_topics=topic_filters,
    )
    session = RagAgentSession(retriever=retriever, docs_dir=docs_dir, model=model)

    typer.echo("Interactive mode. Type 'exit' to quit.")
    while True:
        try:
            question = typer.prompt("You")
        except (EOFError, KeyboardInterrupt):
            typer.echo("")
            break
        if question.strip().lower() in {"exit", "quit"}:
            break
        if not question.strip():
            continue
        answer = session.ask(question)
        typer.echo(f"\n{answer}\n")


@app.command("eval")
def eval_cmd(
    eval_file: Path = typer.Option(Path("eval/questions.yaml"), help="YAML file containing evaluation cases."),
    persist_dir: Path | None = typer.Option(None, help="Path to index persistence directory."),
    embedding_model: str | None = typer.Option(None, help="OpenAI embedding model."),
    top_k: int = typer.Option(8, help="Default retriever top-k."),
    topic: list[str] | None = typer.Option(
        None, "--topic", help="Restrict retrieval to topic(s). Repeat or pass comma-separated values."
    ),
    json_out: Path | None = typer.Option(None, help="Optional path to write JSON report."),
    min_hit_rate: float | None = typer.Option(
        None, help="Optional threshold for hit_rate. Command exits non-zero when below threshold."
    ),
) -> None:
    """Run retrieval evaluation over a YAML query set."""
    load_dotenv()
    cfg = load_config()
    ensure_openai_api_key()

    persist_dir = persist_dir or cfg.persist_dir
    embedding_model = embedding_model or cfg.embedding_model
    topic_filters = _normalize_topic_inputs(topic)

    if not eval_file.exists():
        raise typer.BadParameter(f"Eval file does not exist: {eval_file}")

    cases = load_eval_cases(eval_file)
    if not cases:
        raise typer.BadParameter(f"No eval cases found in: {eval_file}")

    retriever = KnowledgeRetriever.from_persist_dir(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        top_k=top_k,
        default_topics=topic_filters,
    )
    report = run_retrieval_eval(retriever=retriever, cases=cases, default_top_k=top_k, topics=topic_filters)
    typer.echo(format_report(report))

    if json_out is not None:
        write_report_json(report, json_out)
        typer.echo(f"\nJSON report written to {json_out}")

    if min_hit_rate is not None and report.summary.hit_rate < min_hit_rate:
        typer.echo(
            f"\nEvaluation failed: hit_rate={report.summary.hit_rate:.3f} is below min_hit_rate={min_hit_rate:.3f}"
        )
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
