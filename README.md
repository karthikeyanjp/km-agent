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
- Derives `topic` from first path segment (for `docs/mkdocs/...`, topic is `mkdocs`)
- Answers questions with citations to source docs

## Architecture Decisions

- Decision: support two index backends behind one CLI.
  - `local`: on-disk LlamaIndex vector index for simple local dev.
  - `postgres`: pgvector table for shared/persistent server-side retrieval.
- Decision: keep retrieval interface stable across backends.
  - `KnowledgeRetriever` exposes the same `retrieve()` behavior for `ask`, `chat`, and `eval`.
- Decision: keep answer generation separate from indexing.
  - Ingestion/indexing writes retrieval data; agent layer only reads via tools (`search_docs`, `read_source`).
- Decision: preserve source metadata in every chunk.
  - `topic`, `path`, `heading`, `is_code`, `language` are always attached for filtering/citations.
- Decision: expose production runtime as an API service.
  - FastAPI layer wraps indexing/retrieval/ask operations behind typed HTTP endpoints.
- Decision: schema lifecycle should be explicit.
  - Alembic migrations are used to bootstrap pgvector schema objects in deployment environments.

## Library Decisions

- `LlamaIndex`
  - Used for local vector index build/load and embedding integration.
  - Chosen for straightforward document/index primitives and compatibility with OpenAI embeddings.
- `LangChain`
  - Used for tool-calling chat agent orchestration.
  - Chosen for simple agent loop with explicit tools and controlled tool invocation rounds.
- `OpenAI`
  - `text-embedding-3-*` for embeddings and `gpt-4o-mini` (configurable) for response generation.
  - Chosen for reliable embeddings + model quality in one provider.
  - For pgvector IVFFlat indexing, embedding dimensions must be `<= 2000`.
- `FastAPI`
  - Used for production API endpoints (`/v1/ask`, `/v1/retrieve`, `/v1/build-index`, `/v1/topics`).
  - Chosen for typed request/response schemas and operational deployment simplicity.
- `Alembic` + `SQLAlchemy`
  - Used for database schema migrations and pgvector bootstrap in managed environments.
- `psycopg` + `pgvector`
  - Used for Postgres schema management, upserts, and vector similarity queries (`<=>`).
  - Chosen to support production-style persistent retrieval storage.
- `rank-bm25`
  - Used to add lexical BM25 scoring on retrieved candidates for hybrid ranking.

## Chunking and Indexing Decisions

- Decision: custom Markdown chunker instead of generic splitter defaults.
  - Reason: preserve MkDocs nuances (`:::`, `!!!`) and template/code-heavy docs.
- Chunking algorithm:
  - Split by heading hierarchy first.
  - Extract fenced code blocks into dedicated code chunks (`is_code=true`, `language=...`).
  - Chunk prose with boundary-aware character windows + overlap.
- Topic strategy:
  - Topic is derived from first docs path segment (`docs/<topic>/...`).
  - Enables `--topic` filtering in `ask`, `chat`, and `eval`.
- Retrieval strategy:
  - Dense retrieval first (local index or pgvector cosine similarity), then hybrid re-rank with BM25 + lexical overlap.
  - Final score uses weighted fusion: `0.70 * vector + 0.20 * BM25 + 0.10 * lexical overlap`.
  - Keeps semantic recall while improving keyword/config/code match precision.
  - Automatic topic-router is applied when no `--topic` filter is provided:
    - Step 1: lexical routing against known topic names.
    - Step 2: semantic probe across all topics if lexical routing is inconclusive.
    - Step 3: topic-scoped retrieval, with automatic fallback to global retrieval if routed results are weak.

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

Build directly into PostgreSQL (pgvector):

```bash
km-agent build-index --backend postgres --postgres-dsn "postgresql://postgres:postgres@localhost:5432/km_agent" --pg-table km_agent_chunks
```

If you use `text-embedding-3-large`, set dimensions to `2000` (or lower) for IVFFlat:

```bash
km-agent build-index --backend postgres --embedding-model text-embedding-3-large --embedding-dimensions 2000 --postgres-dsn "postgresql://postgres:postgres@localhost:5432/km_agent" --pg-table km_agent_chunks
```

This supports nested corpora such as:

```text
docs/
  mkdocs/...
  abc/...
  xyz/...
```

## Run API

Run the FastAPI server locally:

```bash
km-agent-api
```

Sample API calls:

```bash
curl -X GET "http://localhost:8000/health"
```

```bash
curl -X POST "http://localhost:8000/v1/retrieve" \
  -H "Content-Type: application/json" \
  -d '{"query":"How does nav work?","backend":"postgres","top_k":5}'
```

```bash
curl -X POST "http://localhost:8000/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"How does nav work?","backend":"postgres","top_k":6}'
```

If `KM_AGENT_API_KEY` is set, include header `X-API-Key: <value>`.

## Alembic Migrations

Create/upgrade schema objects (including pgvector extension and default chunk table):

```bash
alembic upgrade head
```

Show migration state:

```bash
alembic current
alembic history
```

Migration reads:

- `POSTGRES_DSN` for database connection
- `PGVECTOR_TABLE` for table name (default `km_agent_chunks`)
- `OPENAI_EMBEDDING_DIMENSIONS` for vector column dimension (default `2000`)

## Docker

Build and run API + Postgres (pgvector):

```bash
docker compose up --build
```

API: `http://localhost:8000`, Postgres: `localhost:5432`.

Then run migrations from the API container:

```bash
docker compose exec api alembic upgrade head
```

## Ask one question

```bash
km-agent ask "How does MkDocs resolve navigation from nav config?"
```

By default (without `--topic`), retrieval auto-routes to likely topic(s) first and falls back to global search when needed.

Ask from PostgreSQL-backed index:

```bash
km-agent ask "How does nav work?" --backend postgres --postgres-dsn "postgresql://postgres:postgres@localhost:5432/km_agent" --pg-table km_agent_chunks
```

Scope retrieval to specific topic(s):

```bash
km-agent ask "How does nav work?" --topic mkdocs
km-agent ask "How does nav work?" --topic mkdocs --topic abc
km-agent ask "How does nav work?" --topic mkdocs,abc
```

## Interactive chat

```bash
km-agent chat
```

```bash
km-agent chat --topic mkdocs
```

```bash
km-agent chat --backend postgres --postgres-dsn "postgresql://postgres:postgres@localhost:5432/km_agent" --pg-table km_agent_chunks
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

```bash
km-agent eval --topic mkdocs --min-hit-rate 0.70
```

```bash
km-agent eval --backend postgres --postgres-dsn "postgresql://postgres:postgres@localhost:5432/km_agent" --pg-table km_agent_chunks
```

Fail in CI when retrieval quality drops below threshold:

```bash
km-agent eval --min-hit-rate 0.70
```

## Notes

- This starter is optimized for markdown docs in your local repo.
- It supports two backends: `local` (LlamaIndex persisted index) and `postgres` (pgvector).
- It uses dense retrieval with a lexical re-rank heuristic for better code/config matches.
- The eval harness reports `hit_rate`, `MRR`, and recall for expected topics/paths/keywords/headings.
- pgvector IVFFlat index cannot be created for vector dimensions > `2000`; use `OPENAI_EMBEDDING_DIMENSIONS=2000` or `text-embedding-3-small`.
