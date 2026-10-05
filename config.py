import os

# --- Paths ---
DATA_DIR = os.getenv("RAG_DATA_DIR", "data/documents")
CHROMA_DIR = os.getenv("RAG_CHROMA_DIR", "data/chroma_db")
COLLECTION_NAME = "documents"

# --- Embedding model ---
# Small, fast, local model. 384-dim output. Good baseline for personal-scale projects.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Chunking ---
# Tune these and re-run eval/run_eval.py to reproduce the hit-rate improvement
# (this is the "chunk size tuning" step referenced in your resume bullet).
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 100    # character overlap between adjacent chunks

# --- Retrieval ---
TOP_K = 5

# --- Ollama (local LLM generation) ---
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
