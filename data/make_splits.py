#!/usr/bin/env python3
"""Stage-1D: Stratified chapter train/val split outputting JSONL and veRL / RLVR-Library Parquet."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
HIGHMATH_ROOT = PACKAGE_DIR.parent
DEFAULT_AUDITED_INPUT = HIGHMATH_ROOT / "datasets" / "audited" / "proofs_mvp_goedel_audited.jsonl"
DEFAULT_SPLITS_DIR = HIGHMATH_ROOT / "datasets" / "splits"

PROMPT_TEMPLATE_GOEDEL = """Complete the following Lean 4 code:

```lean4
{formal_statement}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""

PROMPT_TEMPLATE_COT_THINK = """Solve the following undergraduate mathematics proof problem in Lean 4 (Mathlib4 v4.9.0).

# Informal Problem:
{informal_statement}

# Formal Lean 4 Statement:
```lean4
{formal_statement}
```

First reason carefully step by step inside `<think>...</think>` to plan the mathematical proof and identify exact Mathlib4 lemmas, then output the complete, self-contained Lean 4 proof inside a single ```lean4 ... ``` block without `sorry`."""

PROMPT_TEMPLATE_KIMINA = """Think about and solve the following problem step by step in Lean 4.
# Problem:{informal_statement}
# Formal statement:
```lean4
{formal_statement}
```
"""

SUPPORTED_PROMPT_STYLES = ("goedel", "cot_think", "kimina")


def _compute_embeddings(
    texts: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[list[float]] | None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[make_splits] sentence-transformers not installed; skipping VIP embeddings.", flush=True)
        return None
    enc = SentenceTransformer(model_name, device="cpu")
    arr = enc.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return arr.astype("float32").tolist()


def build_prover_prompt_messages(row: dict[str, Any], style: str = "goedel") -> list[dict[str, str]]:
    """Build reasoning-preserving chat messages for `veRL` / `RLVR-Library` and `eval`."""
    if style not in SUPPORTED_PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt_style '{style}'; choose from {SUPPORTED_PROMPT_STYLES}")
    stmt = str(row["lean_code"]).strip()
    informal = str(row.get("statement_en", "")).strip()
    if style == "kimina":
        stmt_prompt = stmt.replace(":= by sorry", ":= by").replace(":= by\n  sorry", ":= by")
        return [
            {"role": "system", "content": "You are an expert in mathematics and proving theorems in Lean 4."},
            {
                "role": "user",
                "content": PROMPT_TEMPLATE_KIMINA.format(
                    informal_statement=informal,
                    formal_statement=stmt_prompt,
                ),
            },
        ]
    if style == "cot_think":
        domain = str(row.get("domain_hint", "")).strip()
        full_informal = f"{informal} ({domain})" if domain else informal
        return [
            {
                "role": "user",
                "content": PROMPT_TEMPLATE_COT_THINK.format(
                    informal_statement=full_informal,
                    formal_statement=stmt,
                ),
            }
        ]
    return [
        {
            "role": "user",
            "content": PROMPT_TEMPLATE_GOEDEL.format(formal_statement=stmt),
        }
    ]


def format_verl_row(
    row: dict[str, Any],
    idx: int,
    split: str,
    style: str = "goedel",
    embedding: list[float] | None = None,
) -> dict[str, Any]:
    """Format an audited Lean 4 item into a `veRL` / `RLVR-Library` Parquet record."""
    stmt = str(row["lean_code"]).strip()
    informal = str(row.get("statement_en", "")).strip()
    prompt_msgs = build_prover_prompt_messages(row, style=style)
    extra: dict[str, Any] = {
        "split": split,
        "index": idx,
        "id": row["id"],
        "book": row["book"],
        "chapter_id": row["chapter_id"],
        "problem_num": row.get("problem_num", ""),
        "statement_zh": row.get("statement_zh", ""),
        "statement_en": informal,
        "proof_sketch_zh": row.get("proof_sketch_zh", ""),
    }
    if embedding is not None:
        extra["embedding"] = [float(x) for x in embedding]
    return {
        "data_source": f"peizhuan_whitebook_lean4/{row['book']}",
        "prompt": prompt_msgs,
        "ability": "formal_math",
        "reward_model": {"style": "lean4", "ground_truth": stmt},
        "extra_info": extra,
    }


def stratified_chapter_split(
    rows: list[dict[str, Any]],
    *,
    val_ratio: float = 0.20,
    min_val_per_chapter: int = 2,
    require_audit_pass: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Deterministically split verified problems by `chapter_id` into `(train_raw, val_raw, per_chapter_stats)`."""
    eligible = [r for r in rows if r.get("verified_ready", True)]
    if require_audit_pass:
        eligible = [r for r in eligible if r.get("audit_verdict") in ("pass", "minor_fix")]

    by_ch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        by_ch[r["chapter_id"]].append(r)

    rng = random.Random(seed)
    train_raw: list[dict[str, Any]] = []
    val_raw: list[dict[str, Any]] = []
    per_ch_stats: dict[str, dict[str, int]] = {}

    for ch in sorted(by_ch.keys()):
        items = list(by_ch[ch])
        rng.shuffle(items)
        n = len(items)
        if n <= 2:
            n_val = 0
        else:
            n_val = max(min_val_per_chapter if n >= 4 else 1, int(round(n * val_ratio)))
            n_val = min(n_val, n - 1)
        val_part = items[:n_val]
        train_part = items[n_val:]
        val_raw.extend(val_part)
        train_raw.extend(train_part)
        per_ch_stats[ch] = {"total": n, "train": len(train_part), "val": len(val_part)}

    return train_raw, val_raw, per_ch_stats


def make_splits(
    input_path: Path = DEFAULT_AUDITED_INPUT,
    out_dir: Path = DEFAULT_SPLITS_DIR,
    *,
    val_ratio: float = 0.20,
    min_val_per_chapter: int = 2,
    require_audit_pass: bool = True,
    prompt_style: str = "goedel",
    with_embeddings: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Write stratified `train/val.{jsonl,parquet}` and `split_summary.json`."""
    import pandas as pd

    rows = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_raw, val_raw, per_ch_stats = stratified_chapter_split(
        rows,
        val_ratio=val_ratio,
        min_val_per_chapter=min_val_per_chapter,
        require_audit_pass=require_audit_pass,
        seed=seed,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_embs = (
        _compute_embeddings([r.get("statement_en", "") for r in train_raw])
        if with_embeddings
        else None
    )
    train_rows = [
        format_verl_row(r, i, "train", prompt_style, train_embs[i] if train_embs else None)
        for i, r in enumerate(train_raw)
    ]
    val_rows = [
        format_verl_row(r, i, "val", prompt_style, None)
        for i, r in enumerate(val_raw)
    ]

    pd.DataFrame(train_rows).to_parquet(out_dir / "train.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(out_dir / "val.parquet", index=False)

    for fname, raw_items in (("train.jsonl", train_raw), ("val.jsonl", val_raw)):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for r in raw_items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "input_total": len(rows),
        "eligible_verified": len(train_raw) + len(val_raw),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_by_book": {
            b: sum(1 for r in train_raw if r["book"] == b)
            for b in sorted({r["book"] for r in train_raw})
        },
        "val_by_book": {
            b: sum(1 for r in val_raw if r["book"] == b)
            for b in sorted({r["book"] for r in val_raw})
        },
        "prompt_style": prompt_style,
        "seed": seed,
        "per_chapter": per_ch_stats,
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Create stratified train/val JSONL & veRL Parquet splits.")
    p.add_argument("--input", default=str(DEFAULT_AUDITED_INPUT))
    p.add_argument("--out-dir", default=str(DEFAULT_SPLITS_DIR))
    p.add_argument("--val-ratio", type=float, default=0.20)
    p.add_argument("--min-val-per-chapter", type=int, default=2)
    p.add_argument("--no-require-audit-pass", action="store_true")
    p.add_argument("--prompt-style", choices=list(SUPPORTED_PROMPT_STYLES), default="goedel")
    p.add_argument("--with-embeddings", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    summary = make_splits(
        Path(args.input),
        Path(args.out_dir),
        val_ratio=args.val_ratio,
        min_val_per_chapter=args.min_val_per_chapter,
        require_audit_pass=not args.no_require_audit_pass,
        prompt_style=args.prompt_style,
        with_embeddings=args.with_embeddings,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
