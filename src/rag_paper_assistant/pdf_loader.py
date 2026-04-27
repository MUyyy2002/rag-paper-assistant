from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


def extract_pdf_pages(pdf_path: str | Path, max_pages: int | None = None) -> list[PageText]:
    """Extract page text from a PDF with 1-based page numbers."""
    path = Path(pdf_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")

    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is not installed. Run: python -m pip install -e ."
        ) from exc

    pages: list[PageText] = []
    with fitz.open(path) as document:
        limit = len(document) if max_pages is None else min(max_pages, len(document))
        for page_index in range(limit):
            page = document.load_page(page_index)
            text = page.get_text("text").strip()
            pages.append(PageText(page_number=page_index + 1, text=text))
    return pages
