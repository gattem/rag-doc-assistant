import os
import uuid

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunking import chunk_text
from app.embeddings import get_embedder
from app.llm import generate
from app.store import Chunk, VectorStore

app = FastAPI(title="RAG Doc Assistant", version="1.0")
store = VectorStore(os.getenv("STORE_PATH", "store.json"))
embedder = get_embedder()
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.15"))


class Question(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(4, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(store.sources()), "chunks": len(store.chunks)}


@app.post("/documents")
async def upload(file: UploadFile):
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(400, "Only .txt and .md files are supported")
    text = (await file.read()).decode("utf-8", errors="ignore")
    pieces = chunk_text(text, size=300, overlap=60)
    if not pieces:
        raise HTTPException(400, "File is empty")
    vectors = embedder.embed(pieces)
    store.add([Chunk(str(uuid.uuid4()), file.filename, t, v) for t, v in zip(pieces, vectors)])
    return {"source": file.filename, "chunks": len(pieces)}


@app.get("/documents")
def documents():
    return {"sources": store.sources()}


@app.post("/ask")
def ask(q: Question):
    hits = [(c, s) for c, s in store.search(embedder.embed([q.question])[0], q.top_k) if s >= MIN_SCORE]
    answer = generate(q.question, [(c.source, c.text) for c, _ in hits], embedder)
    return {"answer": answer,
            "sources": [{"source": c.source, "score": round(s, 3), "text": c.text[:200]} for c, s in hits]}
