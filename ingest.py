import time

from . import config
from .document_loader import load_documents
from .chunking import chunk_text
from .vector_store import VectorStore


def run_ingestion(data_dir: str = None, reset: bool = True) -> dict:
    """
    Full ingestion pipeline: load documents -> chunk -> embed -> index in ChromaDB.
    This is the step that corresponds to your "processing 250 pages / 20-25
    documents in under 90 seconds" resume bullet — time it end-to-end to get
    a real number for your own setup.
    """
    data_dir = data_dir or config.DATA_DIR
    store = VectorStore()
    if reset:
        store.reset()

    start = time.time()

    documents = load_documents(data_dir)
    print(f"Loaded {len(documents)} documents from {data_dir}")

    all_chunks = []
    for doc in documents:
        pieces = chunk_text(doc["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        for idx, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "id": f"{doc['doc_id']}::chunk_{idx}",
                    "text": piece,
                    "source": doc["source"],
                    "chunk_index": idx,
                }
            )

    store.add_chunks(all_chunks)

    elapsed = time.time() - start
    print(
        f"Indexed {len(all_chunks)} chunks from {len(documents)} documents "
        f"in {elapsed:.2f}s"
    )

    return {
        "documents": len(documents),
        "chunks": len(all_chunks),
        "seconds": round(elapsed, 2),
    }


if __name__ == "__main__":
    run_ingestion()
