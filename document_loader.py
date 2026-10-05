import os
from typing import List, Dict


def load_documents(data_dir: str) -> List[Dict]:
    """
    Load every supported file in data_dir.

    Returns:
        List of {"doc_id": str, "text": str, "source": str}
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. "
            f"Create it and add .txt / .pdf files before running ingestion."
        )

    docs = []
    for filename in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, filename)
        if not os.path.isfile(path):
            continue

        ext = filename.lower().rsplit(".", 1)[-1]
        text = None

        if ext == "txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == "pdf":
            text = _load_pdf(path)
        else:
            continue  # unsupported type — skip silently

        if text and text.strip():
            docs.append({"doc_id": filename, "text": text, "source": filename})

    return docs


def _load_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        # Tag the page number inline so it survives into chunks — useful for citations.
        pages.append(f"[page {page_num}]\n{page_text}")
    return "\n\n".join(pages)
