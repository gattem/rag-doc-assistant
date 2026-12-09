# RAG Doc Assistant

A small Retrieval-Augmented Generation (RAG) API: upload text documents, then ask questions and get answers grounded in those documents, with sources.

```
upload ─► chunk (sentence-aware, overlapping) ─► embed ─► vector store (cosine)
ask    ─► embed question ─► top-k chunks ─► LLM prompt with context ─► answer + sources
```

## Features
- **FastAPI** endpoints: `POST /documents`, `GET /documents`, `POST /ask`, `GET /health` (Swagger UI at `/docs`)
- **Pluggable embeddings:** offline hashing embedder by default; `EMBEDDINGS=ollama` uses a real model (`nomic-embed-text`)
- **Pluggable LLM:** `LLM=ollama` generates answers with a local model (e.g. `llama3.2`); otherwise returns the best passage
- **Grounded answers:** the prompt tells the model to answer only from context and cite sources; low-similarity chunks are filtered out
- Re-uploading a file replaces its old chunks

## Limitations (and why the Ollama option exists)
The default offline embedder matches **words**, not meaning. "When is payment due?" works, but "What happens if I don't pay on time?" misses the passage about *payment not received by the due date*, because the two share no keywords. Switching to a real embedding model (`EMBEDDINGS=ollama`) fixes this, which is exactly why production RAG systems use learned embeddings.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
curl -F "file=@docs/billing_faq.md" localhost:8000/documents
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question":"When is payment due?"}'
```

With a local LLM ([Ollama](https://ollama.com)):
```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
EMBEDDINGS=ollama LLM=ollama uvicorn app.main:app
```

## Tests
```bash
pytest -q
```

## Tech
Python · FastAPI · Embeddings · Vector search · Ollama (Llama) · Docker · pytest
