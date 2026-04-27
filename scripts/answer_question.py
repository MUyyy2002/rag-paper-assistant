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

from rag_paper_assistant.answerer import build_answer
from rag_paper_assistant.retrieval import VALID_RETRIEVAL_MODES, search_with_mode
from rag_paper_assistant.retriever import load_chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Answer a paper question with retrieved evidence and page citations."
    )
    parser.add_argument("query", help="Question to answer")
    parser.add_argument(
        "--chunks",
        default="data/processed/chunks.jsonl",
        help="Path to chunks JSONL, relative to project root by default",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--evidence", type=int, default=3, help="Number of evidence snippets to show")
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Generate the answer with OpenAI when OPENAI_API_KEY is set",
    )
    parser.add_argument("--model", default=None, help="OpenAI model to use when --use-llm is set")
    parser.add_argument(
        "--retrieval-mode",
        choices=sorted(VALID_RETRIEVAL_MODES),
        default="auto",
        help="Retrieval mode: auto, vector, or bm25",
    )
    parser.add_argument(
        "--vector-index",
        default="data/processed/vector_index.json",
        help="Vector index path, relative to project root by default",
    )
    return parser


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def main() -> int:
    args = build_parser().parse_args()
    chunk_path = resolve_project_path(args.chunks)
    vector_index_path = resolve_project_path(args.vector_index)
    chunks = load_chunks(chunk_path)
    results, retrieval_mode = search_with_mode(
        chunks,
        args.query,
        top_k=args.top_k,
        mode=args.retrieval_mode,
        vector_index_path=vector_index_path,
    )
    draft = build_answer(
        args.query,
        results,
        evidence_limit=args.evidence,
        use_llm=args.use_llm,
        model=args.model,
    )

    print(f"问题：{draft.query}")
    print("\n简短回答：")
    print(draft.answer)

    print("\n检索方式：")
    print(retrieval_mode)

    print("\n回答来源：")
    print(draft.answer_source)
    if draft.model:
        print(f"模型：{draft.model}")
    if draft.fallback_reason:
        print(f"回退原因：{draft.fallback_reason}")

    print("\n引用页码：")
    if draft.citations:
        for citation in draft.citations:
            print(
                f"- {citation.chunk_id}, page {citation.page_number}, "
                f"score={citation.score:.4f}"
            )
    else:
        print("- 未找到引用")

    print("\n原文证据：")
    if draft.evidence:
        for index, item in enumerate(draft.evidence, start=1):
            citation = item.citation
            print(f"\n[{index}] {citation.chunk_id} page={citation.page_number}")
            print(item.text)
    else:
        print("未找到可展示证据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
