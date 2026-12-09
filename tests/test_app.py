import os

os.environ["STORE_PATH"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.chunking import chunk_text  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
FAQ = open(os.path.join(os.path.dirname(__file__), "..", "docs", "billing_faq.md")).read()


def test_chunking_respects_size():
    chunks = chunk_text("Sentence one. " * 200, size=300, overlap=50)
    assert len(chunks) > 5 and all(len(c) <= 360 for c in chunks)


def test_upload_and_ask_returns_relevant_source():
    r = client.post("/documents", files={"file": ("billing_faq.md", FAQ, "text/markdown")})
    assert r.status_code == 200 and r.json()["chunks"] >= 1
    r = client.post("/ask", json={"question": "When is payment due after the invoice?"})
    body = r.json()
    assert body["sources"][0]["source"] == "billing_faq.md"
    assert "20 days" in body["answer"]


def test_off_topic_question_gets_no_answer():
    r = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r.json()["sources"] == [] and "don't know" in r.json()["answer"]


def test_rejects_unsupported_file():
    r = client.post("/documents", files={"file": ("x.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 400
