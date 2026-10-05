import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.vector_store import VectorStore  # noqa: E402


def load_eval_queries(path: str) -> list:
    with open(path, "r") as f:
        return json.load(f)


def evaluate(eval_path: str, top_k: int = 5) -> dict:
    """
    For each labeled query, checks whether the expected source document
    appears anywhere in the top_k retrieved chunks. This is the "hit-rate@k"
    / "accuracy@5" metric referenced in your resume bullet.

    To reproduce the "74% -> 88% via chunk size tuning" result: change
    CHUNK_SIZE / CHUNK_OVERLAP in src/config.py, re-run ingestion
    (python -m src.ingest), then re-run this script and compare hit_rate.
    """
    store = VectorStore()
    queries = load_eval_queries(eval_path)

    hits_at_k = 0
    results = []

    for q in queries:
        retrieved = store.query(q["question"], top_k=top_k)
        retrieved_sources = [r["source"] for r in retrieved]
        hit = q["expected_source"] in retrieved_sources
        hits_at_k += int(hit)
        results.append(
            {
                "question": q["question"],
                "expected_source": q["expected_source"],
                "retrieved_sources": retrieved_sources,
                "hit": hit,
            }
        )

    hit_rate = hits_at_k / len(queries) if queries else 0.0

    print(f"\nEvaluated {len(queries)} queries, top_k={top_k}")
    print(f"Hit-rate@{top_k}: {hit_rate:.2%}\n")

    for r in results:
        status = "HIT " if r["hit"] else "MISS"
        print(f"[{status}] {r['question']}")
        print(f"        expected: {r['expected_source']} | retrieved: {r['retrieved_sources']}")

    return {"hit_rate": hit_rate, "top_k": top_k, "results": results}


if __name__ == "__main__":
    eval_path = os.path.join(os.path.dirname(__file__), "eval_queries.json")
    evaluate(eval_path)
