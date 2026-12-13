#!/usr/bin/env python3
"""Stage-1C: Unified 4-Gate Autoformalization Filter.

Gate 1: Syntax, canonical Mathlib4 header normalization, and zero banned cheat tokens (`lean.parser`).
Gate 2: Lean 4 v4.9.0 + Mathlib4 v4.9.0 persistent REPL statement typecheck (`lean.repl`).
Gate 3: Non-triviality probe rejecting vacuous one-liner proofs (`trivial`/`rfl`/`simp`/`aesop`).
Gate 4: Concurrent MiniMax back-translation semantic equivalence audit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from data.extract_vlm import DEFAULT_CONFIG_PATH, chat_json, load_minimax_config
from lean.parser import (
    BANNED_RE,
    ensure_header,
    extract_last_lean_block,
    extract_theorem_signature,
    strip_comments,
)
from lean.repl import (
    PersistentLeanRepl,
    ensure_sorry_ending,
    make_trivial_probe,
    strip_standard_imports,
)

DEFAULT_LEAN_HEADER = (
    "import Mathlib\n"
    "import Aesop\n\n"
    "set_option maxHeartbeats 0\n\n"
    "open BigOperators Real Nat Topology Rat"
)

BACKTRANS_SYSTEM = """You are a strict mathematical referee auditing a Lean 4 autoformalization.
You will be given:
1. The original Chinese/English problem statement.
2. A candidate Lean 4 theorem statement.

First translate the Lean 4 statement literally back into natural language (ONLY what the Lean code actually says, without assuming the original problem's intent).
Then compare every hypothesis and the conclusion against the original problem:
- Are any hypotheses missing (making the theorem FALSE)?
- Are any hypotheses overly strong or trivialized (making the theorem TRIVIAL)?
- Are domains (ℝ vs ℂ, open vs closed interval, n ≥ 1, invertibility, continuity/differentiability) faithful?

Return ONLY valid JSON:
{
  "back_translation": "Literal English/Chinese reading of the Lean 4 code",
  "semantically_equivalent": true,
  "issues": ["list of any discrepancies, empty if equivalent"],
  "verdict": "pass" | "minor_fix" | "reject"
}"""


def _dedup_header_directives(code: str) -> str:
    """Remove duplicate consecutive `import`, `set_option`, and `open` directives."""
    seen: set[str] = set()
    kept: list[str] = []
    for ln in code.splitlines():
        s = ln.strip()
        if s.startswith(("import ", "set_option ", "open ")):
            if s in seen:
                continue
            seen.add(s)
        kept.append(ln)
    return "\n".join(kept).strip()


def gate1_syntax_and_anti_cheat(
    raw_text_or_code: str,
    *,
    expected_theorem_name: str | None = None,
    allow_trailing_sorry: bool = True,
    header: str = DEFAULT_LEAN_HEADER,
) -> tuple[bool, str, str]:
    """Gate 1: Extract Lean 4 statement, enforce clean header, and ban cheat tokens outside trailing stub.

    Returns `(passed, normalized_lean_code, reason)`.
    """
    text = str(raw_text_or_code or "").strip()
    if not text:
        return False, "", "empty_input"

    extracted = extract_last_lean_block(text)
    if (
        "```" not in text
        and "<think>" not in text
        and "</think>" not in text
        and text.startswith(("import ", "open ", "set_option ", "noncomputable ", "theorem ", "/-", "--"))
    ):
        candidate = text
    else:
        candidate = extracted

    if not candidate:
        return False, "", "no_lean_block"

    body, can_prewarm = strip_standard_imports(candidate)
    if not can_prewarm:
        return False, "", "non_standard_import"
    if not body.strip():
        return False, "", "empty_body"

    if allow_trailing_sorry:
        body = ensure_sorry_ending(body)

    sig_info = extract_theorem_signature(body)
    if sig_info is None:
        return False, "", "missing_theorem_signature"
    thm_name, _ = sig_info
    if expected_theorem_name and thm_name != expected_theorem_name:
        return False, "", f"theorem_name_mismatch:{thm_name}!={expected_theorem_name}"

    clean = strip_comments(body)
    if ":=" not in clean:
        return False, "", "missing_assign"

    if not allow_trailing_sorry:
        m = BANNED_RE.search(clean)
        if m is not None:
            return False, "", f"banned_token:{m.group(0)}"
    else:
        lhs, rhs = clean.rsplit(":=", 1)
        m_lhs = BANNED_RE.search(lhs)
        if m_lhs is not None:
            return False, "", f"banned_token:{m_lhs.group(0)}"

        rhs_tail = rhs.strip()
        if rhs_tail == "by":
            rhs_tail = ""
        elif rhs_tail.startswith("by") and len(rhs_tail) > 2 and rhs_tail[2].isspace():
            rhs_tail = rhs_tail[2:].strip()

        if rhs_tail != "sorry":
            m_rhs = BANNED_RE.search(rhs)
            if m_rhs is not None:
                return False, "", f"banned_token:{m_rhs.group(0)}"
            return False, "", "missing_sorry_stub"

    normalized = _dedup_header_directives(ensure_header(body, header))
    return True, normalized, "ok"


def gate2_repl_typecheck(
    lean_code: str,
    repl: Any,
    *,
    timeout: int = 35,
) -> tuple[bool, str]:
    """Gate 2: Typecheck the theorem declaration in Lean 4 v4.9.0 REPL (`allow_sorry=True`)."""
    ok, err = repl.check_statement(lean_code, allow_sorry=True, timeout=timeout)
    return bool(ok), ("" if ok else str(err)[:1200])


def gate3_nontriviality_probe(
    lean_code: str,
    repl: Any,
    *,
    timeout: int = 15,
    header: str = DEFAULT_LEAN_HEADER,
) -> tuple[bool, str]:
    """Gate 3: Reject vacuous/trivialized statements solvable by a 1-line `trivial/rfl/simp/aesop` probe.

    Returns `(passed, reason)` where `passed=True` means the statement is NON-TRIVIAL.
    """
    body, can_prewarm = strip_standard_imports(lean_code)
    if not can_prewarm or not body.strip():
        return False, "invalid_body_for_probe"
    probed_body = make_trivial_probe(body)
    if probed_body.strip() == body.strip():
        return False, "probe_unchanged_missing_sorry"
    probe_code = _dedup_header_directives(ensure_header(probed_body, header))
    solved_trivially, _ = repl.check_statement(probe_code, allow_sorry=False, timeout=timeout)
    if solved_trivially:
        return False, "trivial_one_liner"
    return True, "ok"


def gate4_backtranslate_audit(
    row: dict[str, Any],
    cfg: dict[str, str],
    *,
    model: str | None = None,
    accepted_verdicts: tuple[str, ...] = ("pass", "minor_fix"),
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Gate 4: Audit semantic equivalence between the Lean 4 statement and original problem via back-translation."""
    out = dict(row)
    if not row.get("verified_ready", True):
        out["audit_verdict"] = "skipped_uncompiled"
        out["semantically_equivalent"] = False
        out["gate4_ok"] = False
        out["passed_all_4_gates"] = False
        return out

    bt_prompt = (
        f"Original Chinese statement:\n{row.get('statement_zh', '')}\n\n"
        f"Original English statement:\n{row.get('statement_en', '')}\n"
        f"Domain hint: {row.get('domain_hint', '')}\n\n"
        f"Compiled Lean 4 statement:\n```lean4\n{row.get('lean_code', '')}\n```"
    )
    invoke = chat_fn or chat_json
    try:
        bt, _ = invoke(cfg, BACKTRANS_SYSTEM, bt_prompt, model=model, effort="low", max_tokens=4096)
        verdict = str(bt.get("verdict", "reject")).strip()
        out["back_translation"] = str(bt.get("back_translation", "")).strip()
        out["semantically_equivalent"] = bool(bt.get("semantically_equivalent", False))
        out["audit_verdict"] = verdict
        out["audit_issues"] = list(bt.get("issues") or [])
        out["gate4_ok"] = verdict in accepted_verdicts
    except Exception as exc:
        out["audit_verdict"] = "error"
        out["audit_error"] = str(exc)
        out["semantically_equivalent"] = False
        out["gate4_ok"] = False

    out["passed_all_4_gates"] = bool(out.get("verified_ready", True) and out.get("gate4_ok", False))
    return out


def evaluate_candidate_gates_1_to_3(
    raw_text_or_code: str,
    repl: Any,
    *,
    expected_theorem_name: str | None = None,
    timeout: int = 35,
) -> dict[str, Any]:
    """Run Gates 1–3 sequentially on a single autoformalization candidate."""
    g1_ok, norm_code, g1_reason = gate1_syntax_and_anti_cheat(
        raw_text_or_code,
        expected_theorem_name=expected_theorem_name,
        allow_trailing_sorry=True,
    )
    if not g1_ok:
        return {
            "lean_code": norm_code,
            "gate1_ok": False,
            "gate1_reason": g1_reason,
            "compile_ok": False,
            "compile_error": g1_reason,
            "is_trivial": False,
            "gate3_ok": False,
            "verified_ready": False,
        }

    g2_ok, g2_err = gate2_repl_typecheck(norm_code, repl, timeout=timeout)
    if not g2_ok:
        return {
            "lean_code": norm_code,
            "gate1_ok": True,
            "gate1_reason": "ok",
            "compile_ok": False,
            "compile_error": g2_err[:500],
            "is_trivial": False,
            "gate3_ok": False,
            "verified_ready": False,
        }

    g3_ok, g3_reason = gate3_nontriviality_probe(norm_code, repl, timeout=min(15, timeout))
    return {
        "lean_code": norm_code,
        "gate1_ok": True,
        "gate1_reason": "ok",
        "compile_ok": True,
        "compile_error": "",
        "is_trivial": not g3_ok,
        "gate3_ok": g3_ok,
        "gate3_reason": g3_reason,
        "verified_ready": g3_ok,
    }


def filter_problem_record(
    row: dict[str, Any],
    repl: Any,
    *,
    cfg: dict[str, str] | None = None,
    run_gate4: bool = True,
    judge_model: str | None = None,
    timeout: int = 35,
    expected_theorem_name: str | None = None,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Filter a problem record (with `candidates` list or single `lean_code`) through all 4 Gates."""
    raw_cands = row.get("candidates")
    if isinstance(raw_cands, list) and raw_cands:
        cand_texts = [
            c.get("lean_code", "") if isinstance(c, dict) else str(c)
            for c in raw_cands
        ]
    else:
        cand_texts = [str(row.get("lean_code", ""))]

    checked: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    first_compiled: dict[str, Any] | None = None

    for idx, ctext in enumerate(cand_texts):
        res = evaluate_candidate_gates_1_to_3(
            ctext,
            repl,
            expected_theorem_name=expected_theorem_name,
            timeout=timeout,
        )
        res["cand_idx"] = idx
        checked.append(res)
        if res["compile_ok"] and first_compiled is None:
            first_compiled = res
        if res["verified_ready"]:
            best = res
            break

    chosen = best or first_compiled or (checked[0] if checked else None)
    rec: dict[str, Any] = {
        "id": row["id"],
        "book": row["book"],
        "chapter_id": row["chapter_id"],
        "problem_num": row.get("problem_num", ""),
        "statement_zh": row["statement_zh"],
        "statement_en": row["statement_en"],
        "domain_hint": row.get("domain_hint", ""),
        "proof_sketch_zh": row.get("proof_sketch_zh", ""),
        "model_id": row.get("model_id", ""),
        "gate1_ok": bool(chosen["gate1_ok"]) if chosen else False,
        "gate1_reason": str(chosen["gate1_reason"]) if chosen else "no_candidates",
        "compile_ok": bool(chosen["compile_ok"]) if chosen else False,
        "is_trivial": bool(chosen["is_trivial"]) if chosen else False,
        "verified_ready": best is not None,
        "lean_code": (
            chosen["lean_code"]
            if (chosen and chosen["lean_code"])
            else (cand_texts[0] if cand_texts else "")
        ),
        "compile_error": "" if (chosen and chosen["compile_ok"]) else (chosen["compile_error"] if chosen else "no_candidates"),
        "num_candidates_checked": len(checked),
    }

    if run_gate4:
        if cfg is None:
            raise ValueError("MiniMax config `cfg` is required when `run_gate4=True`.")
        rec = gate4_backtranslate_audit(rec, cfg, model=judge_model, chat_fn=chat_fn)
    else:
        rec["passed_all_4_gates"] = False
    return rec


def _verify_repl_shard(args: tuple[int, list[dict[str, Any]], str, str, int]) -> list[dict[str, Any]]:
    shard_id, items, mathlib_dir, lake_bin, timeout = args
    time.sleep(shard_id * 1.5)
    repl = PersistentLeanRepl(mathlib_dir, lake_bin, shard_id=shard_id)
    out_rows: list[dict[str, Any]] = []
    try:
        for row in items:
            out_rows.append(
                filter_problem_record(
                    row,
                    repl,
                    run_gate4=False,
                    timeout=timeout,
                )
            )
    finally:
        repl.close()
    return out_rows


def run_gate4_batch_audit(
    rows: list[dict[str, Any]],
    cfg: dict[str, str],
    *,
    workers: int = 10,
    model: str | None = None,
    output_path: Path | None = None,
    only_keep_passed: bool = False,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Run concurrent resumable Gate-4 back-translation semantic equivalence audit."""
    done: dict[str, dict[str, Any]] = {}
    if output_path is not None and Path(output_path).exists() and not only_keep_passed:
        for line in Path(output_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("audit_verdict") not in (None, "error"):
                    done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    results: dict[str, dict[str, Any]] = dict(done)
    lock = threading.Lock()

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [
                pool.submit(gate4_backtranslate_audit, r, cfg, model=model, chat_fn=chat_fn)
                for r in todo
            ]
            for fut in as_completed(futs):
                res = fut.result()
                with lock:
                    results[res["id"]] = res

    ordered = [results[r["id"]] for r in rows if r["id"] in results]
    if only_keep_passed:
        ordered = [r for r in ordered if r.get("passed_all_4_gates")]

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for r in ordered:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return ordered


def summarize_4gate_results(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Gate 1–4 funnel summary statistics across books and chapters."""
    n_total = len(all_rows)
    n_comp = sum(1 for r in all_rows if r.get("compile_ok"))
    n_triv = sum(1 for r in all_rows if r.get("compile_ok") and r.get("is_trivial"))
    n_ready = sum(1 for r in all_rows if r.get("verified_ready"))
    n_audited = sum(
        1
        for r in all_rows
        if r.get("verified_ready") and r.get("audit_verdict") in ("pass", "minor_fix")
    )
    verdicts = dict(Counter(r.get("audit_verdict", "unaudited") for r in all_rows))

    by_book: dict[str, dict[str, int]] = {}
    for b in sorted({r["book"] for r in all_rows}):
        sub = [r for r in all_rows if r["book"] == b]
        by_book[b] = {
            "total": len(sub),
            "compile_ok": sum(1 for r in sub if r.get("compile_ok")),
            "verified_ready": sum(1 for r in sub if r.get("verified_ready")),
            "audited_verified": sum(
                1 for r in sub if r.get("verified_ready") and r.get("audit_verdict") in ("pass", "minor_fix")
            ),
        }

    by_ch: dict[str, dict[str, int]] = {}
    for ch in sorted({r["chapter_id"] for r in all_rows}):
        sub = [r for r in all_rows if r["chapter_id"] == ch]
        by_ch[ch] = {
            "total": len(sub),
            "compile_ok": sum(1 for r in sub if r.get("compile_ok")),
            "verified_ready": sum(1 for r in sub if r.get("verified_ready")),
            "audited_verified": sum(
                1 for r in sub if r.get("verified_ready") and r.get("audit_verdict") in ("pass", "minor_fix")
            ),
        }

    return {
        "total": n_total,
        "compile_ok": n_comp,
        "compile_rate": round(n_comp / max(1, n_total), 4),
        "trivial_filtered": n_triv,
        "verified_ready": n_ready,
        "ready_rate": round(n_ready / max(1, n_total), 4),
        "audited_verified": n_audited,
        "audited_rate": round(n_audited / max(1, n_total), 4),
        "gate4_verdicts": verdicts,
        "by_book": by_book,
        "by_chapter": by_ch,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Run the 4-Gate Lean 4 v4.9.0 Autoformalization Filter.")
    p.add_argument("--input", required=True, help="Candidates JSONL or pre-compiled verified JSONL.")
    p.add_argument("--output", required=True, help="Output audited JSONL path.")
    p.add_argument("--summary", default=None, help="Optional output summary JSON path.")
    p.add_argument("--skip-repl", action="store_true", help="Skip Gates 1-3 REPL check and run Gate 4 audit only.")
    p.add_argument("--skip-gate4", action="store_true", help="Run Gates 1-3 only without Gate 4 MiniMax audit.")
    p.add_argument("--keep-all-rows", action="store_true", help="Write rejected/uncompiled rows instead of only 4-gate verified rows.")
    p.add_argument("--mathlib-dir", default="/content/lean49_env/mathlib4")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--lean-workers", type=int, default=2)
    p.add_argument("--lean-timeout", type=int, default=35)
    p.add_argument("--audit-workers", type=int, default=10)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--judge-model", default=None)
    args = p.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if args.skip_repl:
        verified_rows = rows
    else:
        n_workers = max(1, min(args.lean_workers or (os.cpu_count() or 2), len(rows)))
        shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, r in enumerate(rows):
            shards[i % n_workers].append(r)
        collected: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(_verify_repl_shard, (sid, sh, args.mathlib_dir, args.lake_bin, args.lean_timeout))
                for sid, sh in enumerate(shards)
                if sh
            ]
            for fut in as_completed(futs):
                collected.extend(fut.result())
        by_id = {r["id"]: r for r in collected}
        verified_rows = [by_id[r["id"]] for r in rows if r["id"] in by_id]

    if not args.skip_gate4:
        cfg = load_minimax_config(Path(args.config))
        audited_all = run_gate4_batch_audit(
            verified_rows,
            cfg,
            workers=args.audit_workers,
            model=args.judge_model,
            output_path=None,
            only_keep_passed=False,
        )
    else:
        audited_all = verified_rows

    summary = summarize_4gate_results(audited_all)
    to_write = (
        audited_all
        if (args.keep_all_rows or args.skip_gate4)
        else [
            r
            for r in audited_all
            if r.get("verified_ready") and r.get("audit_verdict") in ("pass", "minor_fix")
        ]
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in to_write:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_path = Path(args.summary) if args.summary else out_path.with_name("proofs_mvp_goedel_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
