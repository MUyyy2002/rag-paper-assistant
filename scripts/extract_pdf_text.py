from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_paper_assistant.pdf_loader import extract_pdf_pages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract text from the first pages of a research PDF."
    )
    parser.add_argument("pdf", help="Path to one PDF paper")
    parser.add_argument(
        "--pages",
        type=int,
        default=3,
        help="Number of pages to print, default: 3",
    )
    parser.add_argument(
        "--chars",
        type=int,
        default=1800,
        help="Maximum characters to print per page, default: 1800",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.pages <= 0:
        raise SystemExit("--pages must be greater than 0")
    if args.chars <= 0:
        raise SystemExit("--chars must be greater than 0")

    pages = extract_pdf_pages(args.pdf, max_pages=args.pages)
    for page in pages:
        print(f"\n===== Page {page.page_number} =====")
        text = page.text or "[No extractable text on this page]"
        print(text[: args.chars])
        if len(text) > args.chars:
            print("... [truncated]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
