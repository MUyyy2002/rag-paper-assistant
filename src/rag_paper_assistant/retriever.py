from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Iterable


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: ChunkRecord
    score: float


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this",
    "to", "was", "were", "with", "what", "which", "who", "how", "why", "does",
    "do", "did", "paper", "article", "survey",
}

QUESTION_HINTS = {
    "problem": "problem challenge limitation hallucination outdated knowledge untraceable domain-specific knowledge-intensive external knowledge",
    "method": "method framework retrieval generation augmentation indexing retrieve read naive advanced modular rag",
    "baseline": "experiment metric benchmark dataset evaluation baseline performance improve improvement",
    "limitation": "limitation limitations limited drawback weakness challenge challenges future research robustness evaluation retrieval quality generation quality faithfulness hallucination",
}

TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*|\d+(?:\.\d+)?")


def load_chunks(path: str | Path) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunks.append(
                ChunkRecord(
                    chunk_id=str(data["chunk_id"]),
                    page_number=int(data["page_number"]),
                    text=str(data["text"]),
                )
            )
    return chunks


def expand_query(query: str) -> str:
    expanded = [query]
    lowered = query.lower()
    if any(word in query for word in ("实验", "指标", "baseline", "提升", "评估")) or "baseline" in lowered:
        expanded.append(QUESTION_HINTS["baseline"])
        return " ".join(expanded)
    if any(word in query for word in ("局限", "不足", "未来", "限制")) or "limitation" in lowered:
        expanded.append(QUESTION_HINTS["limitation"])
        return " ".join(expanded)
    if any(word in query for word in ("解决", "问题", "痛点", "挑战")) or "problem" in lowered:
        expanded.append(QUESTION_HINTS["problem"])
    if any(word in query for word in ("方法", "核心", "框架", "流程")) or "method" in lowered:
        expanded.append(QUESTION_HINTS["method"])
    return " ".join(expanded)


def tokenize(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if token.lower() not in STOPWORDS and len(token) > 1
    ]


class BM25Retriever:
    def __init__(self, chunks: Iterable[ChunkRecord], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(chunk.text) for chunk in self.chunks]
        self.doc_lengths = [len(document) for document in self.documents]
        self.average_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.document_frequencies = self._build_document_frequencies()

    def _build_document_frequencies(self) -> dict[str, int]:
        frequencies: dict[str, int] = {}
        for document in self.documents:
            for token in set(document):
                frequencies[token] = frequencies.get(token, 0) + 1
        return frequencies

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not self.chunks:
            return []

        expanded_query = expand_query(query)
        query_tokens = tokenize(expanded_query)
        if not query_tokens:
            return []
        lowered_query = query.lower()
        is_limitation_query = (
            any(word in query for word in ("局限", "不足", "未来", "限制"))
            or "limitation" in lowered_query
        )

        results: list[SearchResult] = []
        total_documents = len(self.documents)
        for chunk, document, doc_length in zip(self.chunks, self.documents, self.doc_lengths):
            term_counts: dict[str, int] = {}
            for token in document:
                term_counts[token] = term_counts.get(token, 0) + 1

            score = 0.0
            for token in query_tokens:
                frequency = term_counts.get(token, 0)
                if frequency == 0:
                    continue
                document_frequency = self.document_frequencies.get(token, 0)
                idf = math.log(1 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5))
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * doc_length / max(self.average_doc_length, 1)
                )
                score += idf * (frequency * (self.k1 + 1)) / denominator

            if is_limitation_query:
                lowered_text = chunk.text.lower()
                if "limitations" in lowered_text or "limitation" in lowered_text:
                    score += 10.0
                if "challenge" in lowered_text or "challenges" in lowered_text:
                    score += 4.0

            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score))

        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]
