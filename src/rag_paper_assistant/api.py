from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_paper_assistant.answerer import build_answer
from rag_paper_assistant.retrieval import VALID_RETRIEVAL_MODES, search_with_mode
from rag_paper_assistant.retriever import load_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_VECTOR_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "vector_index.json"

app = FastAPI(
    title="RAG Paper Assistant",
    version="0.1.0",
    description="Ask questions about a paper with retrieved citations and evidence.",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about the paper")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    evidence: int = Field(3, ge=1, le=10, description="Number of evidence snippets to return")
    use_llm: bool = Field(False, description="Use OpenAI to generate the answer when OPENAI_API_KEY is set")
    model: str | None = Field(None, description="OpenAI model override for this request")
    retrieval_mode: str = Field("auto", description="Retrieval mode: auto, vector, or bm25")


class CitationResponse(BaseModel):
    chunk_id: str
    page_number: int
    score: float


class EvidenceResponse(BaseModel):
    citation: CitationResponse
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationResponse]
    evidence: list[EvidenceResponse]
    answer_source: str
    retrieval_mode: str
    model: str | None = None
    fallback_reason: str | None = None


def load_default_chunks():
    if not DEFAULT_CHUNKS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Chunks file not found: {DEFAULT_CHUNKS_PATH}",
        )
    return load_chunks(DEFAULT_CHUNKS_PATH)


@app.get("/health")
def health() -> dict[str, object]:
    chunks_exists = DEFAULT_CHUNKS_PATH.exists()
    chunk_count = 0
    if chunks_exists:
        chunk_count = len(load_chunks(DEFAULT_CHUNKS_PATH))
    return {
        "status": "ok" if chunks_exists else "missing_chunks",
        "chunks_path": str(DEFAULT_CHUNKS_PATH),
        "chunks_count": chunk_count,
        "vector_index_path": str(DEFAULT_VECTOR_INDEX_PATH),
        "vector_index_exists": DEFAULT_VECTOR_INDEX_PATH.exists(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if request.retrieval_mode not in VALID_RETRIEVAL_MODES:
        raise HTTPException(
            status_code=400,
            detail="retrieval_mode must be one of: auto, vector, bm25",
        )

    chunks = load_default_chunks()
    results, retrieval_mode = search_with_mode(
        chunks,
        request.question,
        top_k=request.top_k,
        mode=request.retrieval_mode,
        vector_index_path=DEFAULT_VECTOR_INDEX_PATH,
    )
    draft = build_answer(
        request.question,
        results,
        evidence_limit=request.evidence,
        use_llm=request.use_llm,
        model=request.model,
    )

    return AskResponse(
        question=draft.query,
        answer=draft.answer,
        citations=[
            CitationResponse(
                chunk_id=citation.chunk_id,
                page_number=citation.page_number,
                score=citation.score,
            )
            for citation in draft.citations
        ],
        evidence=[
            EvidenceResponse(
                citation=CitationResponse(
                    chunk_id=item.citation.chunk_id,
                    page_number=item.citation.page_number,
                    score=item.citation.score,
                ),
                text=item.text,
            )
            for item in draft.evidence
        ],
        answer_source=draft.answer_source,
        retrieval_mode=retrieval_mode,
        model=draft.model,
        fallback_reason=draft.fallback_reason,
    )
