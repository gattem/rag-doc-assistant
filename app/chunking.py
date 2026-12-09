import re


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks, breaking on sentence boundaries where possible."""
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    chunks, cur = [], ""
    for s in filter(None, (x.strip() for x in sentences)):
        if cur and len(cur) + len(s) + 1 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + " " + s if overlap else s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks
