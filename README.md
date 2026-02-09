# Knowledge Agent

Agentic RAG over local MkDocs-style markdown in `docs/`, built with:

- LlamaIndex for ingestion + vector indexing
- LangChain for tool-calling agent behavior
- OpenAI for embeddings + chat model

## What it does

- Parses markdown with heading-aware chunking
- Extracts fenced code blocks as separate retrievable chunks
- Preserves MkDocs directive text (`:::`, `!!!`) in retrieval chunks
- Stores citation metadata (`path`, `heading`, `is_code`, `language`)
- Answers questions with citations to source docs

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

## Build index

```bash
km-agent build-index
```

Optional flags:

```bash
km-agent build-index --docs-dir docs --persist-dir .rag/index --embedding-model text-embedding-3-large
```

## Ask one question

```bash
km-agent ask "How does MkDocs resolve navigation from nav config?"
```

## Interactive chat

```bash
km-agent chat
```

## Evaluate retrieval

Use the default eval set:

```bash
km-agent eval
```

Use a custom eval file and emit JSON:

```bash
km-agent eval --eval-file eval/questions.yaml --json-out .rag/eval/report.json
```

Fail in CI when retrieval quality drops below threshold:

```bash
km-agent eval --min-hit-rate 0.70
```

## Notes

- This starter is optimized for markdown docs in your local repo.
- It uses dense retrieval with a lexical re-rank heuristic for better code/config matches.
- The eval harness reports `hit_rate`, `MRR`, and recall for expected paths/keywords/headings.
