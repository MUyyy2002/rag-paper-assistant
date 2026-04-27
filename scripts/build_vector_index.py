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

from rag_paper_assistant.vector_index import DEFAULT_DIMENSIONS, build_index_from_chunks_file, save_vector_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a local hashing vector index from chunks JSONL.")
    parser.add_argument(
        "--chunks",
        default="data/processed/chunks.jsonl",
        help="Chunks JSONL path, relative to project root by default",
    )
    parser.add_argument(
        "--output",
        default="data/processed/vector_index.json",
        help="Vector index output path, relative to project root by default",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=DEFAULT_DIMENSIONS,
        help=f"Hashing vector dimensions, default: {DEFAULT_DIMENSIONS}",
    )
    return parser


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def main() -> int:
    args = build_parser().parse_args()
    chunks_path = resolve_project_path(args.chunks)
    output_path = resolve_project_path(args.output)
    index = build_index_from_chunks_file(chunks_path, dimensions=args.dimensions)
    save_vector_index(index, output_path)
    non_empty = sum(1 for vector in index.vectors if vector)

    print(f"chunks: {len(index.chunks)}")
    print(f"vectors: {non_empty}")
    print(f"dimensions: {index.dimensions}")
    print(f"output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
