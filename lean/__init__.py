"""Shared Lean 4 v4.9.0 parsing, persistent REPL verification, and Mathlib4 retrieval package."""

from __future__ import annotations

from lean.parser import (
    BANNED_RE,
    bind_and_validate_proof,
    ensure_header,
    extract_fenced_blocks,
    extract_gt_header,
    extract_last_lean_block,
    extract_theorem_signature,
    has_reasoning_trace,
    strip_comments,
)
from lean.repl import (
    DEFAULT_HEADER,
    PersistentLeanRepl,
    ReplPool,
    create_repl_http_server,
    default_worker_count,
    ensure_sorry_ending,
    make_trivial_probe,
    run_repl_http_server,
    strip_standard_imports,
)
from lean.retriever import (
    DEFAULT_INDEX_PATH,
    DEFAULT_MATHLIB4_ROOT,
    DEFAULT_MODULES,
    MathlibRetriever,
    build_declarations_index,
    parse_mathlib_file,
)

__all__ = [
    "BANNED_RE",
    "DEFAULT_HEADER",
    "DEFAULT_INDEX_PATH",
    "DEFAULT_MATHLIB4_ROOT",
    "DEFAULT_MODULES",
    "MathlibRetriever",
    "PersistentLeanRepl",
    "ReplPool",
    "bind_and_validate_proof",
    "build_declarations_index",
    "create_repl_http_server",
    "default_worker_count",
    "ensure_header",
    "ensure_sorry_ending",
    "extract_fenced_blocks",
    "extract_gt_header",
    "extract_last_lean_block",
    "extract_theorem_signature",
    "has_reasoning_trace",
    "make_trivial_probe",
    "parse_mathlib_file",
    "run_repl_http_server",
    "strip_comments",
    "strip_standard_imports",
]
