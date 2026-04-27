from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from rag_paper_assistant.chunker import split_pages_into_chunks
from rag_paper_assistant.pdf_loader import extract_pdf_pages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a PDF and save page-aware text chunks as JSONL."
    )
    parser.add_argument("pdf", help="Path to one PDF paper")
    parser.add_argument(
        "--output",
        default="data/processed/chunks.jsonl",
        help="Output JSONL path, relative to the project root by default",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=900,
        help="Maximum characters per chunk, default: 900",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=120,
        help="Overlapping characters between adjacent chunks, default: 120",
    )
    return parser


def resolve_output(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def main() -> int:
    args = build_parser().parse_args()
    pages = extract_pdf_pages(args.pdf)
    chunks = split_pages_into_chunks(
        pages,
        max_chars=args.max_chars,
        overlap=args.overlap,
    )

    output = resolve_output(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(
                json.dumps(
                    {
                        "chunk_id": chunk.chunk_id,
                        "page_number": chunk.page_number,
                        "text": chunk.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"pages: {len(pages)}")
    print(f"chunks: {len(chunks)}")
    print(f"output: {output}")
    if chunks:
        print("first_chunk:")
        print(f"  id: {chunks[0].chunk_id}")
        print(f"  page: {chunks[0].page_number}")
        print(f"  text: {chunks[0].text[:300]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
