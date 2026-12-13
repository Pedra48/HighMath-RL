"""Stage-4 Unified Evaluation package for HighMath-RL (`val.jsonl` & `cmc` benchmarks).

Provides zero-GPU-import access to `pass_at_k`, fine-grained Lean 4 compiler error taxonomy,
chunked resumable generation, retriever-augmented prompting, and multi-round compiler-guided
self-correction evaluation.
"""

from __future__ import annotations

from eval.evaluate import (
    COMPILE_ERR_SUBBUCKETS,
    GOEDEL_PROVER_PROMPT,
    TAXONOMY_BUCKETS,
    build_eval_prompt,
    build_eval_repair_prompt,
    classify_compile_error,
    classify_result_bucket,
    detect_and_configure_blackwell_vllm,
    load_partial_generations,
    pass_at_k,
    run_chunked_generation,
    run_evaluation,
    summarize_verified_records,
    verify_single_sample,
)

__all__ = [
    "COMPILE_ERR_SUBBUCKETS",
    "GOEDEL_PROVER_PROMPT",
    "TAXONOMY_BUCKETS",
    "build_eval_prompt",
    "build_eval_repair_prompt",
    "classify_compile_error",
    "classify_result_bucket",
    "detect_and_configure_blackwell_vllm",
    "load_partial_generations",
    "pass_at_k",
    "run_chunked_generation",
    "run_evaluation",
    "summarize_verified_records",
    "verify_single_sample",
]
