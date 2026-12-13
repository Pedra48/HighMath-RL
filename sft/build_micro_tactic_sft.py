#!/usr/bin/env python3
"""Build & REPL-verify the Harness-aligned `Qwen3-Lean4` micro-tactic SFT dataset.

Consumes curated raw exemplar JSON files (e.g. `micro_tactic_analysis_raw.json`,
`micro_tactic_algebra_raw.json`), joins canonical records from `datasets/splits/train.jsonl`,
enforces strict anti-leakage and anti-cheat gates, optionally verifies every proof and
harvests real Lean 4 v4.9.0 compiler diagnostics via `PersistentLeanRepl`, and emits
Harness-aligned Turn-2 (`with_refs` + `no_refs`) and Turn-3 (`real_repair`) dialogues
grounded with real `MathlibRetriever` (BM25, top-15) signatures.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from lean.parser import bind_and_validate_proof, has_reasoning_trace, strip_comments  # noqa: E402
from lean.retriever import DEFAULT_INDEX_PATH, MathlibRetriever  # noqa: E402
from sft.build_large_scale_sft_v2 import (  # noqa: E402
    TURN2_WITH_REFS_TMPL,
    TURN3_WITH_REFS_TMPL,
    format_retrieved_hits_bullets,
)
from sft.build_nl_lean_sft import (  # noqa: E402
    TURN1_USER_TMPL,
    TURN2_USER_TMPL,
)

DEFAULT_TRAIN_JSONL = HIGHMATH_ROOT / "datasets" / "splits" / "train.jsonl"
DEFAULT_VAL_JSONL = HIGHMATH_ROOT / "datasets" / "splits" / "val.jsonl"
DEFAULT_OUTPUT_JSONL = HIGHMATH_ROOT / "datasets" / "sft_cot" / "qwen3_micro_tactic_sft.jsonl"

DRY_RUN_ERROR_PLACEHOLDER = "[DRY_RUN_ERROR]"

REQUIRED_RAW_FIELDS: tuple[str, ...] = (
    "id",
    "book",
    "chapter",
    "nl_proof_zh",
    "think_turn2_zh",
    "lean_proof_body",
    "tactic_tags",
    "broken_attempt_lean",
    "think_turn3_zh",
    "repair_pattern",
)

# `apply?` leaves metavariables / triggers `contains sorry` in Lean 4.9 REPL.
APPLY_Q_RE = re.compile(r"\bapply\?")

# Patterns forbidden inside `nl_proof_zh` to guarantee zero Lean-to-NL leakage / copy-shortcuts.
NL_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("code_fence", re.compile(r"```")),
    ("tactic_assign", re.compile(r":=\s*by\b")),
    ("import_mathlib", re.compile(r"\bimport\s+Mathlib\b")),
    ("theorem_kw", re.compile(r"\btheorem\s+")),
    ("exact_q", re.compile(r"\bexact\?")),
    ("apply_q", re.compile(r"\bapply\?")),
    ("aesop", re.compile(r"\baesop\b")),
    ("linarith", re.compile(r"\bn?linarith\b")),
    ("simp_all", re.compile(r"\bsimp_all\b")),
    ("field_simp", re.compile(r"\bfield_simp\b")),
    ("filter_tendsto", re.compile(r"\bFilter\.Tendsto\b")),
    ("lean_namespace_id", re.compile(r"\b(?:Set\.I[co][co]|Matrix\.[A-Za-z_]+|Submodule\.[A-Za-z_]+|LinearMap\.[A-Za-z_]+|Finset\.[A-Za-z_]+|Polynomial\.[A-Za-z_]+|Metric\.[A-Za-z_]+|intervalIntegral\.[A-Za-z_]+)\b")),
)


def _pct(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return float(s[idx])


def load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    """Load a JSONL dataset keyed by record `id`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required JSONL file not found: {p}")
    records: dict[str, dict[str, Any]] = {}
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        rid = str(obj.get("id", "")).strip()
        if not rid:
            raise ValueError(f"{p}:{line_no} missing non-empty 'id'")
        records[rid] = obj
    return records


def load_raw_exemplars(paths: list[Path]) -> list[dict[str, Any]]:
    """Load raw exemplar records from one or more JSON array (or JSONL) files."""
    if not paths:
        raise ValueError("No input raw exemplar files were provided.")
    all_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in paths:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"Raw exemplar file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON list in {path}")
            entries = parsed
        elif text.startswith("{"):
            # Could be a wrapper dict `{"items": [...]}` or JSONL lines
            try:
                obj = json.loads(text)
                if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                    entries = obj["items"]
                elif isinstance(obj, dict) and isinstance(obj.get("problems"), list):
                    entries = obj["problems"]
                else:
                    entries = [obj]
            except json.JSONDecodeError:
                entries = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        else:
            raise ValueError(f"Unrecognized JSON format in {path}")

        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"{path}[{idx}] must be a JSON object")
            rid = str(item.get("id", "")).strip()
            if not rid:
                raise ValueError(f"{path}[{idx}] missing non-empty 'id'")
            if rid in seen_ids:
                raise ValueError(f"Duplicate exemplar id {rid!r} across input files")
            seen_ids.add(rid)
            all_entries.append({**item, "_source_file": str(path)})
    return all_entries


def check_nl_leakage(nl_proof_zh: str) -> list[str]:
    """Return list of forbidden Lean/tactic leakage rule names found in `nl_proof_zh`."""
    text = str(nl_proof_zh or "")
    hits: list[str] = []
    for name, pat in NL_LEAKAGE_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def has_forbidden_apply_q(code: str) -> bool:
    """Return True iff non-comment Lean code invokes `apply?` (which triggers `contains sorry` in Lean 4.9)."""
    return bool(APPLY_Q_RE.search(strip_comments(str(code or ""))))


def validate_raw_entry_schema(entry: dict[str, Any]) -> list[str]:
    """Check required keys and basic non-emptiness for a raw micro-tactic entry."""
    errors: list[str] = []
    for key in REQUIRED_RAW_FIELDS:
        if key not in entry:
            errors.append(f"missing_field:{key}")
            continue
        val = entry[key]
        if key == "tactic_tags":
            if not isinstance(val, list) or not all(isinstance(t, str) and t.strip() for t in val):
                errors.append("invalid_field:tactic_tags")
        elif key in ("broken_attempt_lean", "think_turn3_zh", "repair_pattern"):
            if not isinstance(val, str):
                errors.append(f"invalid_field:{key}")
        else:
            if not isinstance(val, str) or not val.strip():
                errors.append(f"empty_field:{key}")
    return errors


def _format_think_lean_response(think_zh: str, lean_code: str) -> str:
    return f"<think>\n{think_zh.strip()}\n</think>\n\n```lean4\n{lean_code.strip()}\n```"


def _build_step2_refs(
    retriever: MathlibRetriever | None,
    *,
    lean_gt: str,
    statement_zh: str,
    nl_proof_zh: str,
    top_k: int,
) -> tuple[str, list[str]]:
    if retriever is None or top_k <= 0:
        return format_retrieved_hits_bullets([]), []
    # Exact query structure used by `eval/harness_qwen3_lean4.py` Step 2
    q_s2 = f"{lean_gt}\n{statement_zh}\n{nl_proof_zh[:1200]}"
    hits = retriever.retrieve(q_s2, top_k=top_k)
    return format_retrieved_hits_bullets(hits), [str(h.get("full_name", "")) for h in hits if h.get("full_name")]


def _build_step3_refs(
    retriever: MathlibRetriever | None,
    *,
    err_snip: str,
    lean_gt: str,
    statement_zh: str,
    nl_proof_zh: str,
    top_k: int,
) -> tuple[str, list[str]]:
    if retriever is None or top_k <= 0:
        return format_retrieved_hits_bullets([]), []
    # Exact query structure used by `eval/harness_qwen3_lean4.py` Step 3
    q_rep = f"{err_snip}\n{lean_gt}\n{statement_zh}\n{nl_proof_zh[:800]}"
    hits = retriever.retrieve(q_rep, top_k=top_k)
    return format_retrieved_hits_bullets(hits), [str(h.get("full_name", "")) for h in hits if h.get("full_name")]


def build_micro_tactic_sft(
    raw_entries: list[dict[str, Any]],
    *,
    train_by_id: dict[str, dict[str, Any]],
    val_ids: set[str],
    retriever: MathlibRetriever | None,
    output_jsonl: Path,
    verify_report_path: Path | None = None,
    mode: str = "dry_build",
    repl: Any | None = None,
    top_k: int = 15,
    lean_timeout: int = 45,
    max_proof_sec: float = 20.0,
    strict_max_proof_sec: bool = False,
    error_max_chars: int = 1500,
    min_cot_chars: int = 40,
    allow_partial: bool = False,
    seed: int = 42,
    shuffle: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate, optionally REPL-verify, and emit Harness-aligned micro-tactic SFT JSONL.

    Returns `(summary_dict, verify_report_dict)`.
    """
    if mode not in ("dry_build", "verify_repl"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'dry_build' or 'verify_repl'")
    if mode == "verify_repl" and repl is None:
        raise ValueError("A `repl` instance is required when mode='verify_repl'")

    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    report_path = (
        Path(verify_report_path)
        if verify_report_path is not None
        else output_jsonl.parent / "verify_report.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Gate 0 (NON-NEGOTIABLE, even with --allow-partial): ZERO val.jsonl leakage & strict train membership
    for entry in raw_entries:
        pid = str(entry.get("id", "")).strip()
        if pid in val_ids:
            raise ValueError(f"ZERO-LEAKAGE VIOLATION: problem {pid!r} is in val.jsonl!")
        if pid not in train_by_id:
            raise ValueError(f"Problem {pid!r} not found in train.jsonl (strictly train.jsonl IDs allowed).")

    dialogues: list[dict[str, Any]] = []
    report_items: list[dict[str, Any]] = []
    verified_problem_tags: Counter[str] = Counter()
    verified_problem_books: Counter[str] = Counter()
    verified_problem_chapters: Counter[str] = Counter()
    failed_problems: list[dict[str, Any]] = []

    for entry in raw_entries:
        pid = str(entry["id"]).strip()
        train_rec = train_by_id[pid]
        statement_zh = str(train_rec["statement_zh"]).strip()
        lean_gt = str(train_rec["lean_code"]).strip()
        book = str(train_rec.get("book") or entry.get("book", "unknown")).strip()
        chapter = str(train_rec.get("chapter_id") or entry.get("chapter", "unknown")).strip()

        item_report: dict[str, Any] = {
            "id": pid,
            "book": book,
            "chapter": chapter,
            "mode": mode,
            "ok": False,
            "static_ok": False,
            "elapsed_sec": 0.0,
            "exceeded_max_proof_sec": False,
            "err": "",
            "broken_status": "skipped",
            "broken_elapsed_sec": 0.0,
            "broken_err": "",
            "emitted_tasks": [],
        }

        # 1. Schema validation
        schema_errs = validate_raw_entry_schema(entry)
        if schema_errs:
            item_report["err"] = f"schema_error: {', '.join(schema_errs)}"
            report_items.append(item_report)
            failed_problems.append({"id": pid, "reason": item_report["err"]})
            continue

        nl_proof_zh = str(entry["nl_proof_zh"]).strip()
        think_t2 = str(entry["think_turn2_zh"]).strip()
        lean_proof_body = str(entry["lean_proof_body"]).strip()
        tactic_tags = [str(t).strip() for t in entry.get("tactic_tags", []) if str(t).strip()]
        broken_raw = str(entry.get("broken_attempt_lean") or "").strip()
        think_t3 = str(entry.get("think_turn3_zh") or "").strip()
        repair_pattern = str(entry.get("repair_pattern") or "").strip()

        # 2. Zero NL leakage gate
        nl_leaks = check_nl_leakage(nl_proof_zh)
        if nl_leaks:
            item_report["err"] = f"nl_leakage: {', '.join(nl_leaks)}"
            report_items.append(item_report)
            failed_problems.append({"id": pid, "reason": item_report["err"]})
            continue

        # 3. `apply?` ban (triggers `contains sorry` in Lean 4.9 REPL)
        if has_forbidden_apply_q(lean_proof_body):
            item_report["err"] = "forbidden_apply_question_mark"
            report_items.append(item_report)
            failed_problems.append({"id": pid, "reason": item_report["err"]})
            continue

        # 4. Anti-cheat & exact theorem signature binding
        bound_code, bind_reason = bind_and_validate_proof(lean_proof_body, lean_gt)
        if bind_reason != "ok" or bound_code is None:
            item_report["err"] = f"bind_failed:{bind_reason}"
            report_items.append(item_report)
            failed_problems.append({"id": pid, "reason": item_report["err"]})
            continue

        a2_response = _format_think_lean_response(think_t2, bound_code)
        if not has_reasoning_trace(a2_response, min_chars=min_cot_chars):
            item_report["err"] = f"turn2_missing_cot_min_{min_cot_chars}"
            report_items.append(item_report)
            failed_problems.append({"id": pid, "reason": item_report["err"]})
            continue

        # Pre-validate broken attempt structurally (if provided)
        broken_bound: str | None = None
        if broken_raw:
            if has_forbidden_apply_q(broken_raw):
                item_report["broken_status"] = "invalid_forbidden_apply_q"
            else:
                bb, bb_reason = bind_and_validate_proof(broken_raw, lean_gt)
                if bb_reason == "ok" and bb is not None:
                    broken_bound = bb
                else:
                    item_report["broken_status"] = f"invalid_bind:{bb_reason}"

        item_report["static_ok"] = True

        # 5. REPL verification (when mode == "verify_repl")
        real_broken_err: str | None = None
        if mode == "verify_repl":
            t0 = time.monotonic()
            proof_ok, proof_err = repl.check_statement(bound_code, allow_sorry=False, timeout=lean_timeout)
            elapsed = round(time.monotonic() - t0, 3)
            item_report["elapsed_sec"] = elapsed
            item_report["exceeded_max_proof_sec"] = bool(max_proof_sec > 0 and elapsed > max_proof_sec)

            if not proof_ok:
                item_report["ok"] = False
                item_report["err"] = str(proof_err).strip()[:error_max_chars]
                print(
                    f"[FAIL] {pid} ({elapsed:.2f}s): {item_report['err'][:180]}",
                    flush=True,
                )
                report_items.append(item_report)
                failed_problems.append({"id": pid, "reason": f"repl_failed: {item_report['err'][:200]}"})
                continue

            if item_report["exceeded_max_proof_sec"]:
                print(
                    f"[WARN] {pid} verified in {elapsed:.2f}s (> max_proof_sec={max_proof_sec:.1f}s)",
                    flush=True,
                )
                if strict_max_proof_sec:
                    item_report["ok"] = False
                    item_report["err"] = f"exceeded_max_proof_sec:{elapsed:.2f}s>{max_proof_sec:.1f}s"
                    report_items.append(item_report)
                    failed_problems.append({"id": pid, "reason": item_report["err"]})
                    continue
            else:
                print(f"[OK]   {pid} verified in {elapsed:.2f}s", flush=True)

            item_report["ok"] = True

            # Verify broken_attempt_lean fails REPL and capture genuine Lean 4.9 error
            if broken_bound is not None:
                tb0 = time.monotonic()
                b_ok, b_err = repl.check_statement(broken_bound, allow_sorry=False, timeout=lean_timeout)
                b_elapsed = round(time.monotonic() - tb0, 3)
                item_report["broken_elapsed_sec"] = b_elapsed
                if b_ok:
                    item_report["broken_status"] = "unexpectedly_compiled"
                    print(
                        f"[WARN] {pid} broken_attempt_lean unexpectedly compiled ({b_elapsed:.2f}s); skipping Turn-3.",
                        flush=True,
                    )
                else:
                    cleaned_err = str(b_err or "").strip()[:error_max_chars]
                    if cleaned_err:
                        real_broken_err = cleaned_err
                        item_report["broken_status"] = "failed_as_expected"
                        item_report["broken_err"] = cleaned_err
                    else:
                        item_report["broken_status"] = "empty_compiler_error"
        else:
            # dry_build mode
            item_report["ok"] = True
            if broken_bound is not None:
                real_broken_err = DRY_RUN_ERROR_PLACEHOLDER
                item_report["broken_status"] = "dry_run_placeholder"
                item_report["broken_err"] = DRY_RUN_ERROR_PLACEHOLDER

        # 6. Build Harness-aligned dialogues using real MathlibRetriever (NO oracle injection)
        u1 = TURN1_USER_TMPL.format(statement_zh=statement_zh)
        refs_s2, retrieved_s2_names = _build_step2_refs(
            retriever,
            lean_gt=lean_gt,
            statement_zh=statement_zh,
            nl_proof_zh=nl_proof_zh,
            top_k=top_k,
        )
        u2_with_refs = TURN2_WITH_REFS_TMPL.format(lean_statement=lean_gt, retrieved_refs=refs_s2)
        u2_no_refs = TURN2_USER_TMPL.format(lean_statement=lean_gt)

        # (1) turn2_with_refs (4-turn)
        dialogues.append(
            {
                "id": f"{pid}_t2_refs",
                "problem_id": pid,
                "task_type": "turn2_with_refs",
                "book": book,
                "chapter": chapter,
                "tactic_tags": tactic_tags,
                "retrieved_r0": retrieved_s2_names,
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": nl_proof_zh},
                    {"role": "user", "content": u2_with_refs},
                    {"role": "assistant", "content": a2_response},
                ],
            }
        )
        item_report["emitted_tasks"].append("turn2_with_refs")

        # (2) turn2_no_refs (4-turn)
        dialogues.append(
            {
                "id": f"{pid}_t2_norefs",
                "problem_id": pid,
                "task_type": "turn2_no_refs",
                "book": book,
                "chapter": chapter,
                "tactic_tags": tactic_tags,
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": nl_proof_zh},
                    {"role": "user", "content": u2_no_refs},
                    {"role": "assistant", "content": a2_response},
                ],
            }
        )
        item_report["emitted_tasks"].append("turn2_no_refs")

        # (3) turn3_real_repair (6-turn), whenever broken_attempt_lean failed with a real compiler error
        if broken_bound is not None and real_broken_err is not None and think_t3:
            a3_response = _format_think_lean_response(think_t3, bound_code)
            if has_reasoning_trace(a3_response, min_chars=min_cot_chars):
                refs_s3, retrieved_s3_names = _build_step3_refs(
                    retriever,
                    err_snip=real_broken_err,
                    lean_gt=lean_gt,
                    statement_zh=statement_zh,
                    nl_proof_zh=nl_proof_zh,
                    top_k=top_k,
                )
                u3_with_refs = TURN3_WITH_REFS_TMPL.format(
                    compiler_error=real_broken_err,
                    retrieved_refs=refs_s3,
                )
                dialogues.append(
                    {
                        "id": f"{pid}_t3_repair",
                        "problem_id": pid,
                        "task_type": "turn3_real_repair",
                        "book": book,
                        "chapter": chapter,
                        "tactic_tags": tactic_tags,
                        "repair_pattern": repair_pattern,
                        "retrieved_r1": retrieved_s3_names,
                        "messages": [
                            {"role": "user", "content": u1},
                            {"role": "assistant", "content": nl_proof_zh[:4000]},
                            {"role": "user", "content": u2_with_refs},
                            {"role": "assistant", "content": f"```lean4\n{broken_bound}\n```"},
                            {"role": "user", "content": u3_with_refs},
                            {"role": "assistant", "content": a3_response},
                        ],
                    }
                )
                item_report["emitted_tasks"].append("turn3_real_repair")
            else:
                item_report["broken_status"] = f"turn3_missing_cot_min_{min_cot_chars}"

        verified_problem_books[book] += 1
        verified_problem_chapters[chapter] += 1
        for tag in tactic_tags:
            verified_problem_tags[tag] += 1
        report_items.append(item_report)

    verify_report: dict[str, Any] = {
        "mode": mode,
        "total_problems": len(raw_entries),
        "verified_problems": len(raw_entries) - len(failed_problems),
        "failed_problems": len(failed_problems),
        "verified_pass_rate": round((len(raw_entries) - len(failed_problems)) / max(1, len(raw_entries)), 4),
        "max_proof_sec": max_proof_sec,
        "lean_timeout": lean_timeout,
        "items": report_items,
    }
    report_path.write_text(json.dumps(verify_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if failed_problems and not allow_partial:
        details = "; ".join(f"{f['id']}: {f['reason']}" for f in failed_problems[:8])
        raise RuntimeError(
            f"{len(failed_problems)}/{len(raw_entries)} exemplar(s) failed validation/verification "
            f"(see {report_path}): {details}"
        )

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(dialogues)

    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in dialogues:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    char_lens = [sum(len(m["content"]) for m in d["messages"]) for d in dialogues]
    by_task_chars: dict[str, dict[str, float | int]] = {}
    for task_name in sorted({d["task_type"] for d in dialogues}):
        tlens = [sum(len(m["content"]) for m in d["messages"]) for d in dialogues if d["task_type"] == task_name]
        by_task_chars[task_name] = {
            "count": len(tlens),
            "p50": round(_pct(tlens, 0.5), 1),
            "p90": round(_pct(tlens, 0.9), 1),
            "max": max(tlens) if tlens else 0,
        }

    summary: dict[str, Any] = {
        "mode": mode,
        "total_raw_problems": len(raw_entries),
        "verified_problems": verify_report["verified_problems"],
        "failed_problems": verify_report["failed_problems"],
        "verified_pass_rate": verify_report["verified_pass_rate"],
        "total_dialogues": len(dialogues),
        "by_task_type": dict(Counter(d["task_type"] for d in dialogues)),
        "by_book": dict(Counter(d["book"] for d in dialogues)),
        "problems_by_book": dict(verified_problem_books),
        "problems_by_chapter": dict(verified_problem_chapters),
        "tactic_tags_by_problem": dict(verified_problem_tags),
        "broken_status_counts": dict(Counter(it["broken_status"] for it in report_items)),
        "char_length_stats": {
            "p50": round(_pct(char_lens, 0.5), 1),
            "p90": round(_pct(char_lens, 0.9), 1),
            "max": max(char_lens) if char_lens else 0,
        },
        "char_length_by_task": by_task_chars,
        "retriever_top_k": top_k if retriever is not None else 0,
        "output_path": str(output_jsonl),
        "verify_report_path": str(report_path),
    }
    summary_path = output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary, verify_report


def _resolve_input_paths(inputs: list[str] | None, raw_dir: str | None) -> list[Path]:
    paths: list[Path] = []
    if inputs:
        for raw_p in inputs:
            p = Path(raw_p)
            if p.is_dir():
                matched = sorted(p.glob("micro_tactic_*_raw.json")) or sorted(p.glob("*.json"))
                paths.extend(matched)
            else:
                paths.append(p)
    if raw_dir:
        d = Path(raw_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"Raw directory not found: {d}")
        matched = sorted(d.glob("micro_tactic_*_raw.json")) or sorted(d.glob("*.json"))
        paths.extend(matched)
    # Preserve order while deduplicating resolved paths
    deduped: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            deduped.append(p)
    return deduped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build and optionally Lean 4.9 REPL-verify the Harness-aligned micro-tactic SFT dataset."
    )
    p.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="Raw exemplar JSON file(s), e.g. datasets/sft_cot/micro_tactic_{analysis,algebra}_raw.json",
    )
    p.add_argument(
        "--raw-dir",
        default=None,
        help="Optional directory containing `micro_tactic_*_raw.json` files.",
    )
    mode_group = p.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-build",
        action="store_true",
        help="Local static/retriever preview build (uses [DRY_RUN_ERROR] for Turn-3, no Lean REPL).",
    )
    mode_group.add_argument(
        "--verify-repl",
        action="store_true",
        help="Verify every proof in Lean 4 v4.9.0 PersistentLeanRepl and capture real Turn-3 compiler errors.",
    )
    p.add_argument("--train-jsonl", default=str(DEFAULT_TRAIN_JSONL))
    p.add_argument("--val-jsonl", default=str(DEFAULT_VAL_JSONL))
    p.add_argument("--retriever-index", default=str(DEFAULT_INDEX_PATH))
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--output", default=str(DEFAULT_OUTPUT_JSONL))
    p.add_argument("--verify-report", default=None, help="Optional path for verify_report.json")
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--lean-timeout", type=int, default=45)
    p.add_argument("--max-proof-sec", type=float, default=20.0)
    p.add_argument("--strict-max-proof-sec", action="store_true")
    p.add_argument("--error-max-chars", type=int, default=1500)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-shuffle", action="store_true")
    args = p.parse_args(argv)

    input_paths = _resolve_input_paths(args.inputs, args.raw_dir)
    if not input_paths:
        p.error("Provide --inputs <files...> or --raw-dir <dir> containing raw exemplar JSON files.")

    raw_entries = load_raw_exemplars(input_paths)
    train_by_id = load_jsonl_by_id(Path(args.train_jsonl))
    val_by_id = load_jsonl_by_id(Path(args.val_jsonl))

    retriever: MathlibRetriever | None = None
    if args.retriever_index and args.top_k > 0:
        idx_path = Path(args.retriever_index)
        if not idx_path.exists():
            raise FileNotFoundError(f"MathlibRetriever index not found: {idx_path}")
        retriever = MathlibRetriever.build_or_load(idx_path)

    mode = "verify_repl" if args.verify_repl else "dry_build"
    repl = None
    if mode == "verify_repl":
        from lean.repl import PersistentLeanRepl

        repl = PersistentLeanRepl(args.mathlib_dir, args.lake_bin, shard_id=0)

    try:
        summary, _ = build_micro_tactic_sft(
            raw_entries,
            train_by_id=train_by_id,
            val_ids=set(val_by_id.keys()),
            retriever=retriever,
            output_jsonl=Path(args.output),
            verify_report_path=Path(args.verify_report) if args.verify_report else None,
            mode=mode,
            repl=repl,
            top_k=args.top_k,
            lean_timeout=args.lean_timeout,
            max_proof_sec=args.max_proof_sec,
            strict_max_proof_sec=args.strict_max_proof_sec,
            error_max_chars=args.error_max_chars,
            allow_partial=args.allow_partial,
            seed=args.seed,
            shuffle=not args.no_shuffle,
        )
    finally:
        if repl is not None:
            repl.close()

    print("\n=== MICRO-TACTIC SFT BUILD SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
