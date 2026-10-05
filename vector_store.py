from typing import List, Dict

import chromadb
from sentence_transformers import SentenceTransformer

from . import config


class VectorStore:
    """
    Thin wrapper around ChromaDB + a sentence-transformers embedding model.
    Handles both indexing (ingestion) and similarity search (retrieval).
    """

    def __init__(self):
        self.client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity for search
        )
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)

    def embed(self, texts: List[str]) -> List[List[float]]:
        # normalize_embeddings=True makes cosine similarity equivalent to a dot product
        return self.model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        ).tolist()

    def add_chunks(self, chunks: List[Dict]) -> None:
        """
        chunks: list of {"id": str, "text": str, "source": str, "chunk_index": int}
        """
        if not chunks:
            return

        ids = [c["id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks
        ]
        embeddings = self.embed(texts)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(self, question: str, top_k: int = None) -> List[Dict]:
        """
        Embed the question and return the top_k most similar chunks.
        This is the core "retrieval" step of the RAG pipeline.
        """
        top_k = top_k or config.TOP_K
        query_embedding = self.embed([question])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        hits = []
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "chunk_index": results["metadatas"][0][i]["chunk_index"],
                    "distance": results["distances"][0][i],  # lower = more similar
                }
            )
        return hits

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection — used before a fresh ingestion run."""
        self.client.delete_collection(config.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
