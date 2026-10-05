from typing import List, Dict

import requests

from . import config

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions using ONLY the context below.
If the answer is not contained in the context, say "I don't have enough information to answer that."
For every claim, cite the source in the form [source: <filename>, chunk <chunk_index>].

Context:
{context}

Question: {question}

Answer (with citations):"""


def build_context(chunks: List[Dict]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[source: {c['source']}, chunk {c['chunk_index']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, chunks: List[Dict]) -> str:
    """
    Sends the retrieved chunks + question to a local Ollama model and
    returns a citation-grounded answer.

    NOTE on latency: this call typically dominates end-to-end response time.
    Local inference (no GPU, or a modest one) commonly takes low seconds per
    request, not milliseconds — measure retrieval and generation separately
    rather than reporting one blended number.
    """
    context = build_context(chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    response = requests.post(
        f"{config.OLLAMA_HOST}/api/generate",
        json={
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"].strip()
