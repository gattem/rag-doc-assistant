"""Answer generation. Uses Ollama if LLM=ollama, otherwise returns the best matching passages (extractive)."""
import math
import os
import re

import httpx

PROMPT = """Answer the question using ONLY the context below. If the answer is not in the context, say you don't know.
Cite sources as [source].

Context:
{context}

Question: {question}
Answer:"""


def generate(question: str, passages: list[tuple[str, str]], embedder=None) -> str:
    context = "\n\n".join(f"[{src}] {txt}" for src, txt in passages)
    if os.getenv("LLM", "none") == "ollama":
        r = httpx.post(f"{os.getenv('OLLAMA_URL', 'http://localhost:11434')}/api/generate",
                       json={"model": os.getenv("OLLAMA_MODEL", "llama3.2"), "stream": False,
                             "prompt": PROMPT.format(context=context, question=question)}, timeout=300)
        r.raise_for_status()
        return r.json()["response"].strip()
    if not passages:
        return "I don't know - no relevant documents found."
    return _best_sentence(question, passages, embedder)


def _best_sentence(question: str, passages: list[tuple[str, str]], embedder) -> str:
    """Extractive fallback: return the single sentence that best matches the question, with its source."""
    sents = [(src, s.strip()) for src, txt in passages
             for s in re.split(r"(?<=[.!?])\s+", txt) if len(s.strip()) > 15]
    if embedder is None or not sents:
        return f"{passages[0][1]} [{passages[0][0]}]"
    vecs = embedder.embed([question] + [s for _, s in sents])
    q = vecs[0]
    score = lambda v: sum(a * b for a, b in zip(q, v)) / ((math.sqrt(sum(a * a for a in v)) or 1.0) * (math.sqrt(sum(a * a for a in q)) or 1.0))
    i = max(range(len(sents)), key=lambda k: score(vecs[k + 1]))
    return f"{sents[i][1]} [{sents[i][0]}]"
