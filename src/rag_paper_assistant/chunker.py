from __future__ import annotations

from dataclasses import dataclass
import re

from rag_paper_assistant.pdf_loader import PageText


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    page_number: int
    text: str


def normalize_text(text: str) -> str:
    """Normalize PDF text into a compact single-line chunk source."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_pages_into_chunks(
    pages: list[PageText],
    max_chars: int = 900,
    overlap: int = 120,
) -> list[TextChunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0")
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")

    chunks: list[TextChunk] = []
    for page in pages:
        text = normalize_text(page.text)
        if not text:
            continue

        start = 0
        chunk_index = 1
        while start < len(text):
            hard_end = min(start + max_chars, len(text))
            end = hard_end
            if hard_end < len(text):
                soft_end = max(
                    text.rfind(". ", start, hard_end),
                    text.rfind("; ", start, hard_end),
                    text.rfind("。", start, hard_end),
                    text.rfind(" ", start, hard_end),
                )
                if soft_end > start + max_chars // 2:
                    end = soft_end + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=f"p{page.page_number:03d}-c{chunk_index:03d}",
                        page_number=page.page_number,
                        text=chunk_text,
                    )
                )
                chunk_index += 1

            if end >= len(text):
                break
            start = max(end - overlap, start + 1)

    return chunks
