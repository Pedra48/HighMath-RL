"""Goedel-Prover-V2 style single-round compiler-feedback RL task builder.

Constructs reasoning-preserving Lean 4 repair prompts from failed proof attempts +
exact Lean 4 `v4.9.0` compiler diagnostics (optionally augmented with `MathlibRetriever`
declarations) and mixes 50% whole-proof generation + 50% compiler-error repair prompts
into `veRL` / `RLVR-Library` training datasets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from pathlib import Path
import random
from typing import Any

from lean.parser import extract_last_lean_block

WHOLE_PROOF_PROMPT_TEMPLATE = """Complete the following Lean 4 (Mathlib4 v4.9.0) formal proof:

```lean4
{formal_statement}
```
{retrieved_section}
Before producing the final Lean 4 code, provide a clear proof plan outlining the key mathematical steps, intermediate lemmas, and tactic structure. Then output the complete self-contained formal proof inside a single ```lean4 code block."""

SELF_CORRECTION_PROMPT_TEMPLATE = """You are repairing a Lean 4 (Mathlib4 v4.9.0) formal proof that failed compiler verification.
{informal_section}
# Target Lean 4 Theorem (keep exact header, theorem name, and signature unchanged):
```lean4
{formal_statement}
```

# Previous Proof Attempt:
```lean4
{failed_code}
```

# Lean 4 v4.9.0 Compiler Error Feedback:
```text
{compiler_error}
```
{retrieved_section}
First diagnose the exact cause of the Lean 4 compiler error and outline a corrected proof plan (identifying the right Mathlib4 v4.9.0 lemma names, types, or tactic sequence). Then output the complete, self-contained repaired Lean 4 code inside a single ```lean4 code block."""


def _format_retrieved_hits(
    hits: Sequence[Mapping[str, Any]] | None,
    retriever: Any | None = None,
) -> str:
    if not hits:
        return ""
    if retriever is not None and hasattr(retriever, "format_for_prompt") and callable(retriever.format_for_prompt):
        formatted = str(retriever.format_for_prompt(list(hits))).strip()
    else:
        lines: list[str] = []
        for h in hits:
            kind = str(h.get("kind", "theorem")).strip()
            name = str(h.get("full_name", "")).strip()
            sig = str(h.get("signature", "")).strip()
            mod = str(h.get("module", "")).strip()
            entry = f"- {kind} {name} {sig}".strip()
            if mod:
                entry += f"  -- [{mod}]"
            lines.append(entry)
        formatted = "\n".join(lines).strip()
    if not formatted:
        return ""
    return f"\n# Relevant Mathlib4 v4.9.0 Declarations:\n{formatted}\n"


def _query_retriever_if_needed(
    query: str,
    *,
    retrieved_hits: Sequence[Mapping[str, Any]] | None,
    retriever: Any | None,
    top_k: int,
) -> Sequence[Mapping[str, Any]] | None:
    if retrieved_hits is not None:
        return retrieved_hits
    if retriever is not None and hasattr(retriever, "retrieve") and callable(retriever.retrieve):
        return list(retriever.retrieve(query, top_k=max(1, int(top_k))))
    return None


def build_self_correction_prompt(
    formal_statement: str,
    failed_proof: str,
    compiler_error: str,
    *,
    informal_statement: str = "",
    retrieved_hits: Sequence[Mapping[str, Any]] | None = None,
    retriever: Any | None = None,
    top_k: int = 10,
    max_error_chars: int = 1600,
    as_messages: bool = False,
) -> str | list[dict[str, str]]:
    """Build a Goedel-Prover-V2 style single-round Lean 4 compiler-feedback repair prompt."""
    stmt = str(formal_statement or "").strip()
    if not stmt:
        raise ValueError("formal_statement must be non-empty.")

    extracted = extract_last_lean_block(str(failed_proof or ""))
    failed_code = (extracted or str(failed_proof or "")).strip()
    if not failed_code:
        raise ValueError("failed_proof must be non-empty.")

    raw_err = str(compiler_error or "").strip() or "unknown Lean 4 compiler error"
    trimmed_err = (
        raw_err[: max(80, int(max_error_chars))] + "\n... [compiler error truncated]"
        if len(raw_err) > max(80, int(max_error_chars))
        else raw_err
    )

    hits = _query_retriever_if_needed(
        f"{informal_statement}\n{stmt}\n{trimmed_err}".strip(),
        retrieved_hits=retrieved_hits,
        retriever=retriever,
        top_k=top_k,
    )
    retrieved_section = _format_retrieved_hits(hits, retriever=retriever)
    informal_clean = str(informal_statement or "").strip()
    informal_section = f"\n# Informal Problem:\n{informal_clean}\n" if informal_clean else ""

    content = SELF_CORRECTION_PROMPT_TEMPLATE.format(
        informal_section=informal_section,
        formal_statement=stmt,
        failed_code=failed_code,
        compiler_error=trimmed_err,
        retrieved_section=retrieved_section,
    ).strip()

    if as_messages:
        return [{"role": "user", "content": content}]
    return content


def build_self_correction_messages(
    formal_statement: str,
    failed_proof: str,
    compiler_error: str,
    *,
    informal_statement: str = "",
    retrieved_hits: Sequence[Mapping[str, Any]] | None = None,
    retriever: Any | None = None,
    top_k: int = 10,
    max_error_chars: int = 1600,
) -> list[dict[str, str]]:
    """Return a chat-formatted `[{"role": "user", "content": ...}]` message list for veRL Parquet."""
    res = build_self_correction_prompt(
        formal_statement=formal_statement,
        failed_proof=failed_proof,
        compiler_error=compiler_error,
        informal_statement=informal_statement,
        retrieved_hits=retrieved_hits,
        retriever=retriever,
        top_k=top_k,
        max_error_chars=max_error_chars,
        as_messages=True,
    )
    assert isinstance(res, list)
    return res


def _extract_stmt_from_row(row: Mapping[str, Any]) -> str:
    rm = row.get("reward_model")
    if isinstance(rm, Mapping) and rm.get("ground_truth"):
        return str(rm["ground_truth"]).strip()
    for key in ("lean_code", "formal_statement", "ground_truth"):
        if row.get(key):
            return str(row[key]).strip()
    raise ValueError(f"Row is missing formal theorem statement (`lean_code` / `reward_model.ground_truth`): {dict(row)!r}")


def _normalize_whole_proof_row(
    row: Mapping[str, Any],
    idx: int,
    *,
    retriever: Any | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    stmt = _extract_stmt_from_row(row)
    extra_src = row.get("extra_info")
    extra: dict[str, Any] = copy.deepcopy(dict(extra_src)) if isinstance(extra_src, Mapping) else {}
    for k in ("id", "book", "chapter_id", "problem_num", "statement_zh", "statement_en", "proof_sketch_zh"):
        if k in row and k not in extra:
            extra[k] = row[k]
    extra["index"] = idx
    extra["task_type"] = "whole_proof"

    hits = _query_retriever_if_needed(
        f"{extra.get('statement_en', '')}\n{stmt}".strip(),
        retrieved_hits=row.get("retrieved_hits") if isinstance(row.get("retrieved_hits"), Sequence) else None,
        retriever=retriever,
        top_k=top_k,
    )
    retrieved_section = _format_retrieved_hits(hits, retriever=retriever)

    existing_prompt = row.get("prompt")
    if isinstance(existing_prompt, list) and existing_prompt and not retrieved_section:
        prompt_msgs = copy.deepcopy(existing_prompt)
    elif isinstance(existing_prompt, list) and existing_prompt and retrieved_section:
        prompt_msgs = copy.deepcopy(existing_prompt)
        last_msg = dict(prompt_msgs[-1])
        last_msg["content"] = f"{last_msg.get('content', '').rstrip()}\n{retrieved_section}".strip()
        prompt_msgs[-1] = last_msg
    else:
        prompt_msgs = [
            {
                "role": "user",
                "content": WHOLE_PROOF_PROMPT_TEMPLATE.format(
                    formal_statement=stmt,
                    retrieved_section=retrieved_section,
                ).strip(),
            }
        ]

    book = extra.get("book", "highmath")
    data_source = str(row.get("data_source") or f"highmath_lean4/{book}")
    return {
        "data_source": data_source,
        "prompt": prompt_msgs,
        "ability": str(row.get("ability") or "formal_math"),
        "reward_model": {"style": "lean4", "ground_truth": stmt},
        "extra_info": extra,
    }


def _normalize_correction_row(
    row: Mapping[str, Any],
    idx: int,
    *,
    retriever: Any | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    stmt = _extract_stmt_from_row(row)
    failed = (
        row.get("failed_proof")
        or row.get("candidate_code")
        or row.get("bound_code")
        or row.get("solution_str")
        or row.get("response")
        or ""
    )
    err = row.get("compiler_error") or row.get("error") or row.get("lean_error") or ""
    extra_src = row.get("extra_info")
    extra: dict[str, Any] = copy.deepcopy(dict(extra_src)) if isinstance(extra_src, Mapping) else {}
    for k in ("id", "book", "chapter_id", "problem_num", "statement_zh", "statement_en", "proof_sketch_zh"):
        if k in row and k not in extra:
            extra[k] = row[k]
    extra["index"] = idx
    extra["task_type"] = "self_correction"
    extra["compiler_error"] = str(err)[:500]

    informal = str(extra.get("statement_en") or extra.get("statement_zh") or "")
    explicit_hits = row.get("retrieved_hits") if isinstance(row.get("retrieved_hits"), Sequence) else None
    prompt_msgs = build_self_correction_messages(
        formal_statement=stmt,
        failed_proof=str(failed),
        compiler_error=str(err),
        informal_statement=informal,
        retrieved_hits=explicit_hits,
        retriever=retriever,
        top_k=top_k,
    )
    book = extra.get("book", "highmath")
    base_ds = str(row.get("data_source") or f"highmath_lean4/{book}")
    repair_ds = base_ds if base_ds.endswith("/repair") else f"{base_ds}/repair"
    return {
        "data_source": repair_ds,
        "prompt": prompt_msgs,
        "ability": "formal_math_repair",
        "reward_model": {"style": "lean4", "ground_truth": stmt},
        "extra_info": extra,
    }


def _sample_items(pool: Sequence[Mapping[str, Any]], count: int, rng: random.Random) -> list[Mapping[str, Any]]:
    if count <= 0:
        return []
    items = list(pool)
    if not items:
        raise ValueError("Cannot sample positive count from an empty candidate pool.")
    if count <= len(items):
        return rng.sample(items, count)
    out: list[Mapping[str, Any]] = []
    while len(out) < count:
        take = min(len(items), count - len(out))
        out.extend(rng.sample(items, take))
    return out


def mix_whole_and_correction_dataset(
    whole_proof_rows: Sequence[Mapping[str, Any]],
    correction_candidates: Sequence[Mapping[str, Any]],
    *,
    correction_ratio: float = 0.5,
    total_size: int | None = None,
    retriever: Any | None = None,
    top_k: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a mixed RL dataset (default 50% whole-proof + 50% compiler-error repair prompts)."""
    ratio = float(correction_ratio)
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"correction_ratio must be in [0.0, 1.0], got {ratio}")

    valid_corrections = [
        r
        for r in correction_candidates
        if not bool(r.get("is_correct") or r.get("ok"))
        and any(r.get(k) for k in ("failed_proof", "candidate_code", "bound_code", "solution_str", "response"))
    ]
    if ratio > 0.0 and not valid_corrections:
        raise ValueError("correction_candidates must contain at least one failed proof attempt when correction_ratio > 0.")
    if ratio < 1.0 and not whole_proof_rows:
        raise ValueError("whole_proof_rows must be non-empty when correction_ratio < 1.")

    if total_size is not None:
        if int(total_size) < 1:
            raise ValueError(f"total_size must be >= 1, got {total_size}")
        n_total = int(total_size)
        n_corr = int(round(n_total * ratio))
        n_whole = n_total - n_corr
    elif ratio == 0.0:
        n_whole, n_corr = len(whole_proof_rows), 0
    elif ratio == 1.0:
        n_whole, n_corr = 0, len(valid_corrections)
    else:
        n_whole = len(whole_proof_rows)
        n_corr = int(round(n_whole * ratio / (1.0 - ratio)))

    rng = random.Random(seed)
    chosen_whole = _sample_items(whole_proof_rows, n_whole, rng)
    chosen_corr = _sample_items(valid_corrections, n_corr, rng)

    combined: list[dict[str, Any]] = []
    for r in chosen_whole:
        combined.append(_normalize_whole_proof_row(r, 0, retriever=retriever, top_k=top_k))
    for r in chosen_corr:
        combined.append(_normalize_correction_row(r, 0, retriever=retriever, top_k=top_k))

    rng.shuffle(combined)
    for i, item in enumerate(combined):
        item["extra_info"]["index"] = i
    return combined


def save_mixed_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    parquet_path: str | Path | None = None,
    jsonl_path: str | Path | None = None,
) -> None:
    """Persist mixed whole-proof + self-correction rows to Parquet and/or JSONL."""
    import json

    records = [dict(r) for r in rows]
    if jsonl_path is not None:
        jp = Path(jsonl_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if parquet_path is not None:
        import pandas as pd

        pp = Path(parquet_path)
        pp.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_parquet(pp, index=False)
