"""Embedding backends. Default is a local hashing embedder (no downloads, no API key);
set EMBEDDINGS=ollama to use a real embedding model served by Ollama."""
import hashlib
import math
import os
import re

import httpx


STOPWORDS = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its this that
these those i you he she we they my your our their what which who whom when where why how do does did can could will would
shall should may might must not no yes so than then there here about into over after before up down out off any all""".split())


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


class HashingEmbedder:
    """Bag-of-words hashed into a fixed-size vector (with bigrams). Fast and fully offline."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in self._tokens(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class OllamaEmbedder:
    def __init__(self, model: str = "nomic-embed-text", url: str = "http://localhost:11434"):
        self.model, self.url = model, url

    def embed(self, texts: list[str]) -> list[list[float]]:
        r = httpx.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts}, timeout=120)
        r.raise_for_status()
        return r.json()["embeddings"]


def get_embedder():
    if os.getenv("EMBEDDINGS", "hashing") == "ollama":
        return OllamaEmbedder(os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
                              os.getenv("OLLAMA_URL", "http://localhost:11434"))
    return HashingEmbedder()
