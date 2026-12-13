"""Stage-1 Data Pipeline: 200-DPI VLM extraction, autoformalization, 4-gate filter, and stratified RLVR splits."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
HIGHMATH_ROOT = PACKAGE_DIR.parent
BOOK_TOC_PATH = PACKAGE_DIR / "book_toc.json"


def load_book_toc(toc_path: Path = BOOK_TOC_PATH) -> dict[str, Any]:
    """Load the Pei Zhuan, Fudan White Book, and extensible CMC table-of-contents metadata."""
    return json.loads(Path(toc_path).read_text(encoding="utf-8"))


def __getattr__(name: str) -> Any:
    if name in {"autoformalize", "extract_vlm", "filter_gates", "make_splits"}:
        return importlib.import_module(f"data.{name}")
    raise AttributeError(f"module 'data' has no attribute {name!r}")


__all__ = [
    "BOOK_TOC_PATH",
    "HIGHMATH_ROOT",
    "PACKAGE_DIR",
    "autoformalize",
    "extract_vlm",
    "filter_gates",
    "load_book_toc",
    "make_splits",
]
