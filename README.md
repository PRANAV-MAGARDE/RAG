# Document Q&A / RAG Retrieval System

A RAG (Retrieval-Augmented Generation) pipeline: ingests documents, indexes them
in a vector database, retrieves the most relevant chunks for a question, and
generates a citation-grounded answer using a local Ollama LLM.

## Stack
- **FastAPI** — retrieval + generation API
- **sentence-transformers** (`all-MiniLM-L6-v2`) — embeddings
- **ChromaDB** — vector store / similarity search
- **Ollama** — local LLM for answer generation

## Setup

```bash
pip install -r requirements.txt

# Install Ollama separately: https://ollama.com
ollama pull llama3.1:8b   # or whichever model you configure in src/config.py
```

Put your source documents (`.txt` or `.pdf`) into `data/documents/`.

## Running

```bash
# 1. Ingest your documents (chunk, embed, index)
python -m src.ingest

# 2. Start the API
uvicorn src.app:app --reload

# 3. Query it
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

Response includes the answer, cited sources, and **separate** retrieval/generation
timings:

```json
{
  "question": "What is the refund policy?",
  "answer": "... [source: policy.txt, chunk 2]",
  "sources": [{"source": "policy.txt", "chunk_index": 2, "distance": 0.18}],
  "retrieval_ms": 12.4,
  "generation_ms": 1840.6
}
```

## Evaluation

Replace the entries in `eval/eval_queries.json` with your real labeled test
queries (question + which source document should be retrieved), then run:

```bash
python eval/run_eval.py
```

This prints hit-rate@k and a per-query hit/miss breakdown.

To reproduce a chunk-size tuning experiment: change `CHUNK_SIZE` /
`CHUNK_OVERLAP` in `src/config.py`, re-run `python -m src.ingest`, then
re-run the eval script and compare hit-rate across settings.

## Notes on the numbers in your resume bullets

- **Ingestion time** ("250 pages in under 90 seconds"): timed automatically
  by `run_ingestion()` — check the printed `seconds` value on your actual
  document set and hardware.
- **Latency ("p95 250ms")**: the API reports `retrieval_ms` and
  `generation_ms` separately on purpose. Local LLM generation via Ollama is
  typically much slower than embedding + vector search (low seconds vs.
  milliseconds), especially under concurrent load without a GPU. Report
  these as two distinct numbers rather than one blended figure — it's more
  accurate and holds up better under interview questions.
- **Retrieval accuracy@5 / hit-rate**: computed by `eval/run_eval.py` against
  your labeled query set. With only ~22 queries, treat this as indicative
  rather than statistically rigorous, and say so if asked.

## What this project is (and isn't)

This is a single-pass retrieval-then-generation pipeline — a standard RAG
architecture, not an agentic system. There's no multi-step reasoning, tool
use, or looping decision-making by the LLM.


## CAUTION: THIS IS AN ONGOING PROJECT, AND IS TIMELY UPDATED AFTER EXPECTED RESULTS ARE ACHIEVED.
