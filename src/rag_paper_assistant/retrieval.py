from __future__ import annotations

from pathlib import Path

from rag_paper_assistant.retriever import BM25Retriever, ChunkRecord, SearchResult
from rag_paper_assistant.vector_index import VectorRetriever, load_vector_index


VALID_RETRIEVAL_MODES = {"auto", "vector", "bm25"}


def search_with_mode(
    chunks: list[ChunkRecord],
    query: str,
    top_k: int,
    mode: str = "auto",
    vector_index_path: str | Path | None = None,
) -> tuple[list[SearchResult], str]:
    if mode not in VALID_RETRIEVAL_MODES:
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    index_path = Path(vector_index_path) if vector_index_path is not None else None
    if mode in {"auto", "vector"} and index_path is not None and index_path.exists():
        results = VectorRetriever(load_vector_index(index_path)).search(query, top_k=top_k)
        if results:
            return results, "vector"

    if mode == "vector":
        fallback_mode = "bm25_fallback"
    elif mode == "auto":
        fallback_mode = "bm25_fallback" if index_path is not None else "bm25"
    else:
        fallback_mode = "bm25"
    return BM25Retriever(chunks).search(query, top_k=top_k), fallback_mode
