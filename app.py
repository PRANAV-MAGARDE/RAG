import time
from typing import Optional, List

from fastapi import FastAPI
from pydantic import BaseModel

from . import config
from .vector_store import VectorStore
from .generation import generate_answer
from .ingest import run_ingestion

app = FastAPI(title="Document Q&A / RAG Retrieval System")
store = VectorStore()


class QueryRequest(BaseModel):
    question: str
    top_k: int = config.TOP_K
    generate: bool = True  # set False to time retrieval only


class SourceHit(BaseModel):
    source: str
    chunk_index: int
    distance: float


class QueryResponse(BaseModel):
    question: str
    answer: Optional[str]
    sources: List[SourceHit]
    retrieval_ms: float
    generation_ms: Optional[float]


@app.post("/ingest")
def ingest(reset: bool = True):
    """Run the ingestion pipeline over config.DATA_DIR."""
    return run_ingestion(reset=reset)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Retrieval step (always) + generation step (optional).
    retrieval_ms and generation_ms are reported separately so latency
    claims are honest and reproducible — don't blend them into one number.
    """
    t0 = time.time()
    hits = store.query(req.question, top_k=req.top_k)
    retrieval_ms = (time.time() - t0) * 1000

    answer = None
    generation_ms = None
    if req.generate:
        t1 = time.time()
        answer = generate_answer(req.question, hits)
        generation_ms = (time.time() - t1) * 1000

    sources = [
        SourceHit(source=h["source"], chunk_index=h["chunk_index"], distance=h["distance"])
        for h in hits
    ]

    return QueryResponse(
        question=req.question,
        answer=answer,
        sources=sources,
        retrieval_ms=round(retrieval_ms, 2),
        generation_ms=round(generation_ms, 2) if generation_ms is not None else None,
    )


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": store.count()}
