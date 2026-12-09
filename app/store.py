"""Minimal vector store: cosine similarity over normalised vectors, persisted to JSON."""
import json
import math
import os
from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    id: str
    source: str
    text: str
    vector: list[float]


def _cos(a, b):
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class VectorStore:
    def __init__(self, path: str | None = None):
        self.path = path
        self.chunks: list[Chunk] = []
        if path and os.path.exists(path):
            with open(path) as f:
                self.chunks = [Chunk(**c) for c in json.load(f)]

    def add(self, chunks: list[Chunk]) -> None:
        sources = {c.source for c in chunks}
        self.chunks = [c for c in self.chunks if c.source not in sources] + chunks  # re-ingest replaces
        self._save()

    def search(self, vector: list[float], k: int = 4) -> list[tuple[Chunk, float]]:
        scored = sorted(((c, _cos(vector, c.vector)) for c in self.chunks), key=lambda x: x[1], reverse=True)
        return scored[:k]

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def _save(self):
        if self.path:
            with open(self.path, "w") as f:
                json.dump([asdict(c) for c in self.chunks], f)
