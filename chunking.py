from typing import List


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks.

    Tries to break on a paragraph boundary ("\n\n") or sentence boundary (". ")
    near the target chunk_size, rather than cutting mid-sentence, so each chunk
    stays semantically coherent. Falls back to a hard cut if no good boundary
    is found nearby.

    Args:
        text: full document text
        chunk_size: target max characters per chunk
        overlap: how many characters of overlap to carry into the next chunk,
                 so context isn't lost right at a chunk boundary

    Returns:
        List of chunk strings, in order.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            boundary = text.rfind("\n\n", start, end)
            if boundary == -1:
                boundary = text.rfind(". ", start, end)
            # Only use the boundary if it's not absurdly close to `start`
            # (otherwise chunks could become tiny)
            if boundary != -1 and boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        next_start = end - overlap
        start = next_start if next_start > start else end  # guard against infinite loop

    return chunks
