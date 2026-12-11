# DocChat AI Service

FastAPI microservice powering document ingestion, hybrid vector + keyword retrieval, ColBERT reranking, and grounded answer generation for **DocChat**.

## Architecture

- **Ingestion Worker (`app/workers/ingestion_worker.py`)**  
  Consumes jobs from Redis (`document_ingestion_queue`), downloads uploaded `.pdf` / `.txt` files from MinIO, parses text page-by-page with PyMuPDF4LLM + Tesseract OCR fallback (`app/ingestion/parser.py`), chunks recursively with token limits (`MarkdownRecursiveChunker`), upserts chunks to Qdrant Cloud (`cloud_inference=True` for `all-MiniLM-L6-v2` dense + `answerai-colbert-small-v1` multi-vectors + scoring-enabled BM25 `text` index), and sends `PROCESSING` / `INDEXED` / `FAILED` callbacks to Spring Boot.
- **Deletion Worker (`app/workers/deletion_worker.py`)**  
  Consumes events from Redis (`document_deletion_queue`) and removes deleted document vectors from Qdrant.
- **Query & RAG Pipeline (`app/generation/rag_pipeline.py`)**  
  1. Loads the last 3 Q&A turns from Redis session memory (`app/generation/memory.py`).
  2. Routes and rewrites the query via `QueryRouter` (`conversational`, `document_summary`, or `document_query`).
  3. Runs dense + BM25 search in parallel (`app/retrieval/hybrid_search.py`), fuses results with Reciprocal Rank Fusion (RRF), and reranks candidates using hosted ColBERT (`app/retrieval/reranker.py`).
  4. Generates Markdown + KaTeX-compatible answers with inline `[1]` citations via Groq (`app/generation/llm.py`) and attaches supporting source excerpts.
- **Observability (`app/observability/langfuse.py`)**  
  Logs non-sensitive stage timings and token totals (`TRACE rag.query` / `TRACE rag.ingestion`) and optionally forwards nested traces to Langfuse when `LANGFUSE_ENABLED=true`.

## Local Setup

Requirements: **Python 3.12** and **Tesseract OCR** (for scanned/image PDF fallback).

```sh
cd ai-service
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in Qdrant Cloud, Groq, Redis, MinIO, and Spring Boot callback settings in `.env` (keep `.env` private; it is excluded by `.gitignore` and `.dockerignore`).

Run the API + embedded workers locally:

```sh
python -m uvicorn app.main:app --host 0.0.0.0 --port 8081 --reload
```

## Docker & Render Deployment

Build and test the container locally:

```sh
cd ai-service
docker build -t rag-backend .
docker run --rm -p 8081:8081 --env-file .env -e PORT=8081 rag-backend
```

- `Dockerfile` respects Render's `$PORT` environment variable (defaulting to `8081`) and pre-bakes the `all-MiniLM-L6-v2` tokenizer during build so cold starts require no runtime model downloads.
- Set `ENABLE_EMBEDDED_WORKERS=false` if running multiple Uvicorn workers (`--workers N`) separately from standalone worker processes.

## API Endpoints

- `GET /health` — Service health check (`{"status": "healthy"}`).
- `POST /query` — Accepts `query`, `userId`, optional `sessionId`, and optional `documentId`; returns `answer`, `sessionId`, and `sources` (`citationIndex`, `fileName`, `pageNumber`, `chunkId`, `text`).

## Running Tests

Run the offline unit test suite (no external Redis, Qdrant, MinIO, or Groq connection required):

```sh
cd ai-service
./venv/bin/python -m unittest \
  app.tests.test_api \
  app.tests.test_rag_generation \
  app.tests.test_llm \
  app.tests.test_retrieval \
  app.tests.test_deletion_worker \
  app.tests.test_ingestion_worker \
  app.tests.test_pipeline \
  app.tests.test_qdrant \
  app.tests.test_chunking \
  app.tests.test_parser \
  app.tests.test_observability -v
```

`app/tests/smoke_qdrant.py` and `app/tests/smoke_ingestion.py` are manual scripts that connect to the live services configured in `.env`.
