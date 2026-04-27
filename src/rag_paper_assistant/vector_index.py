from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from rag_paper_assistant.retriever import ChunkRecord, SearchResult, expand_query, load_chunks, tokenize

DEFAULT_DIMENSIONS = 1024
INDEX_VERSION = 1


SparseVector = dict[int, float]


@dataclass(frozen=True)
class VectorIndex:
    dimensions: int
    chunks: list[ChunkRecord]
    vectors: list[SparseVector]


def token_bucket(token: str, dimensions: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest[:4], byteorder="big") % dimensions
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return bucket, sign


def embed_text(text: str, dimensions: int = DEFAULT_DIMENSIONS) -> SparseVector:
    tokens = tokenize(text)
    if not tokens:
        return {}

    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1

    vector: SparseVector = {}
    for token, count in counts.items():
        bucket, sign = token_bucket(token, dimensions)
        value = sign * (1.0 + math.log(count))
        vector[bucket] = vector.get(bucket, 0.0) + value

    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return {}
    return {bucket: value / norm for bucket, value in vector.items()}


def embed_query(query: str, dimensions: int = DEFAULT_DIMENSIONS) -> SparseVector:
    return embed_text(expand_query(query), dimensions=dimensions)


def cosine_similarity(left: SparseVector, right: SparseVector) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(bucket, 0.0) for bucket, value in left.items())


def build_vector_index(chunks: list[ChunkRecord], dimensions: int = DEFAULT_DIMENSIONS) -> VectorIndex:
    return VectorIndex(
        dimensions=dimensions,
        chunks=chunks,
        vectors=[embed_text(chunk.text, dimensions=dimensions) for chunk in chunks],
    )


def save_vector_index(index: VectorIndex, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": INDEX_VERSION,
        "dimensions": index.dimensions,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "vector": {str(bucket): value for bucket, value in vector.items()},
            }
            for chunk, vector in zip(index.chunks, index.vectors)
        ],
    }
    output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_vector_index(path: str | Path) -> VectorIndex:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if int(data.get("version", 0)) != INDEX_VERSION:
        raise ValueError(f"Unsupported vector index version: {data.get('version')}")

    chunks: list[ChunkRecord] = []
    vectors: list[SparseVector] = []
    for item in data["chunks"]:
        chunks.append(
            ChunkRecord(
                chunk_id=str(item["chunk_id"]),
                page_number=int(item["page_number"]),
                text=str(item["text"]),
            )
        )
        vectors.append({int(bucket): float(value) for bucket, value in item["vector"].items()})
    return VectorIndex(dimensions=int(data["dimensions"]), chunks=chunks, vectors=vectors)


class VectorRetriever:
    def __init__(self, index: VectorIndex) -> None:
        self.index = index

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        query_vector = embed_query(query, dimensions=self.index.dimensions)
        if not query_vector:
            return []

        results: list[SearchResult] = []
        for chunk, vector in zip(self.index.chunks, self.index.vectors):
            score = cosine_similarity(query_vector, vector)
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score))
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]


def build_index_from_chunks_file(
    chunks_path: str | Path,
    dimensions: int = DEFAULT_DIMENSIONS,
) -> VectorIndex:
    return build_vector_index(load_chunks(chunks_path), dimensions=dimensions)
