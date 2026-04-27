from __future__ import annotations

import argparse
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

from rag_paper_assistant.retriever import BM25Retriever, load_chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search page-aware chunks with a simple BM25 retriever."
    )
    parser.add_argument("query", help="Question or keywords to search")
    parser.add_argument(
        "--chunks",
        default="data/processed/chunks.jsonl",
        help="Path to chunks JSONL, relative to project root by default",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to return")
    parser.add_argument("--chars", type=int, default=700, help="Maximum characters per result")
    return parser


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def main() -> int:
    args = build_parser().parse_args()
    chunk_path = resolve_project_path(args.chunks)
    chunks = load_chunks(chunk_path)
    retriever = BM25Retriever(chunks)
    results = retriever.search(args.query, top_k=args.top_k)

    print(f"query: {args.query}")
    print(f"chunks: {len(chunks)}")
    print(f"results: {len(results)}")
    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        text = chunk.text[: args.chars]
        if len(chunk.text) > args.chars:
            text += "... [truncated]"
        print(f"\n[{index}] score={result.score:.4f} {chunk.chunk_id} page={chunk.page_number}")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
