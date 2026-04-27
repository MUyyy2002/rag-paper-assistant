from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "rag_paper_assistant.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
