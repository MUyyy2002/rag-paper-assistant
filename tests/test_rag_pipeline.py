from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rag_paper_assistant.answerer import build_answer
from rag_paper_assistant.api import app
from rag_paper_assistant.retrieval import search_with_mode
from rag_paper_assistant.retriever import BM25Retriever, load_chunks
from rag_paper_assistant.vector_index import VectorRetriever, load_vector_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
VECTOR_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "vector_index.json"


def test_chunks_fixture_is_available() -> None:
    chunks = load_chunks(CHUNKS_PATH)

    assert len(chunks) >= 100
    assert chunks[0].chunk_id.startswith("p")
    assert chunks[0].page_number >= 1
    assert "Retrieval-Augmented Generation" in chunks[0].text


def test_problem_question_retrieves_intro_evidence() -> None:
    chunks = load_chunks(CHUNKS_PATH)
    results = BM25Retriever(chunks).search("这篇论文解决了什么问题？", top_k=5)
    combined_text = "\n".join(result.chunk.text for result in results)

    assert results
    assert any(result.chunk.page_number == 1 for result in results)
    assert "hallucination" in combined_text.lower() or "outdated knowledge" in combined_text.lower()


def test_vector_index_retrieves_intro_evidence() -> None:
    index = load_vector_index(VECTOR_INDEX_PATH)
    results = VectorRetriever(index).search("这篇论文解决了什么问题？", top_k=5)
    combined_text = "\n".join(result.chunk.text for result in results)

    assert len(index.chunks) >= 100
    assert results
    assert any(result.chunk.page_number == 1 for result in results)
    assert "hallucination" in combined_text.lower() or "outdated knowledge" in combined_text.lower()


def test_auto_retrieval_prefers_vector_when_index_exists() -> None:
    chunks = load_chunks(CHUNKS_PATH)
    results, retrieval_mode = search_with_mode(
        chunks,
        "这篇论文解决了什么问题？",
        top_k=5,
        mode="auto",
        vector_index_path=VECTOR_INDEX_PATH,
    )

    assert retrieval_mode == "vector"
    assert results


def test_vector_mode_falls_back_to_bm25_when_index_is_missing() -> None:
    chunks = load_chunks(CHUNKS_PATH)
    missing_index_path = PROJECT_ROOT / "data" / "processed" / "__missing_vector_index__.json"
    results, retrieval_mode = search_with_mode(
        chunks,
        "这篇论文解决了什么问题？",
        top_k=5,
        mode="vector",
        vector_index_path=missing_index_path,
    )

    assert retrieval_mode == "bm25_fallback"
    assert results


def test_offline_answer_keeps_citations() -> None:
    chunks = load_chunks(CHUNKS_PATH)
    results = BM25Retriever(chunks).search("它用了什么核心方法？", top_k=5)
    draft = build_answer("它用了什么核心方法？", results, evidence_limit=2)

    assert draft.answer_source == "offline"
    assert "Retrieval-Augmented Generation" in draft.answer
    assert "检索" in draft.answer
    assert len(draft.citations) == 2
    assert all(citation.page_number >= 1 for citation in draft.citations)


def test_llm_fallback_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chunks = load_chunks(CHUNKS_PATH)
    results = BM25Retriever(chunks).search("这篇论文解决了什么问题？", top_k=5)
    draft = build_answer("这篇论文解决了什么问题？", results, evidence_limit=2, use_llm=True)

    assert draft.answer_source == "offline_fallback"
    assert draft.fallback_reason == "OPENAI_API_KEY is not set"
    assert draft.answer
    assert len(draft.evidence) == 2


def test_api_health_and_ask(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["chunks_count"] >= 100
    assert health.json()["vector_index_exists"] is True

    response = client.post(
        "/ask",
        json={
            "question": "这篇论文解决了什么问题？",
            "top_k": 5,
            "evidence": 2,
            "use_llm": True,
            "retrieval_mode": "auto",
        },
    )
    data = response.json()

    assert response.status_code == 200
    assert data["answer_source"] == "offline_fallback"
    assert data["retrieval_mode"] == "vector"
    assert data["fallback_reason"] == "OPENAI_API_KEY is not set"
    assert len(data["citations"]) == 2
    assert len(data["evidence"]) == 2
