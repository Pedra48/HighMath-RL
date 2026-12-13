#!/usr/bin/env python3
"""Stage-1B: Goedel-Formalizer-V2 official prompt exporter and MiniMax formalizer fallback."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import threading
from typing import Any, Callable

from data.extract_vlm import DEFAULT_CONFIG_PATH, chat_json, load_minimax_config
from lean.parser import extract_last_lean_block
from lean.repl import ensure_sorry_ending

MATHLIB4_CHEATSHEET = """Lean 4 / Mathlib4 (v4.9.0) Undergraduate Analysis & Linear Algebra Quick Reference:
- Always start with `import Mathlib` and `open BigOperators Real Nat Topology Rat` (plus `open scoped Matrix Filter` as needed).
- Real / Complex numbers: `ℝ`, `ℂ`, `ℕ`, `ℤ`. Avoid natural number subtraction `a - b` when `a < b` is possible; cast to `ℤ` or `ℝ`.
- Matrices (`Matrix (Fin n) (Fin n) ℝ` or `ℂ`, ALWAYS pass TWO index types!):
  - NEVER write type equality like `(hK : K = ℝ ∨ K = ℂ)`! Formalize over `ℝ` (`ℂ` when complex roots/conjugates are needed) OR generically over `{K : Type*} [Field K]` / `[CommRing K]`.
  - `A.det`, `A.trace`, `A.rank`, `A.adjugate` (`Matrix.adjugate`), `Aᵀ` (`Matrix.transpose`), `Aᴴ` (`Matrix.conjTranspose`), `IsUnit A`, `IsUnit A.det`, `A * B`, `1`, `Matrix.IsSymm A`, `Matrix.PosDef A`, `Matrix.PosSemidef A`, `Matrix.mem_orthogonalGroup_iff`.
  - Characteristic/minimal polynomial: `A.charpoly`, `minpoly ℝ A`, `Polynomial.IsRoot`.
- Vector spaces & Linear maps:
  - `[AddCommGroup V] [Module K V] [FiniteDimensional K V]`
  - `Module.finrank K V`, `LinearMap.ker f`, `LinearMap.range f`, `Submodule.span K s`, `IsCompl U W` (`U ⊔ W = ⊤ ∧ U ⊓ W = ⊥`).
  - Eigenvalues: `Module.End.HasEigenvalue f μ`, `Module.End.eigenspace f μ`.
- Polynomials (`Polynomial K` or `K[X]` with `open Polynomial`):
  - `p.natDegree`, `p.eval x`, `p.IsRoot x`, `Irreducible p`, `IsCoprime p q`, `p ∣ q`.
- Sequences, Limits & Series:
  - `Filter.Tendsto u Filter.atTop (nhds L)`
  - `Filter.Tendsto f (nhdsWithin x (Set.Ioi x)) (nhds L)` (right limit)
  - `CauchySeq u`, `Monotone u`, `Antitone u`, `BddAbove (Set.range u)`, `Summable a`, `HasSum a s`, `tsum a` (`∑' n, a n`).
  - `Filter.limsup u Filter.atTop`, `Filter.liminf u Filter.atTop`.
- Continuity & Differentiability:
  - `ContinuousOn f (Set.Icc a b)`, `UniformContinuousOn f s`, `DifferentiableOn ℝ f (Set.Ioo a b)`
  - `HasDerivAt f f' x`, `deriv f x`, `iteratedDeriv n f x`, `ConvexOn ℝ s f`.
- Integration:
  - `IntervalIntegrable f MeasureTheory.volume a b`, `∫ x in a..b, f x` (interval integral).
- Rules:
  - Output ONLY a single theorem block ending with `:= by sorry` (plus minimal `import` / `open` lines).
  - Never invent non-existent Mathlib identifiers; keep notation standard, explicit, and faithful to ALL hypotheses!"""

FORMALIZE_SYSTEM = f"""You are an expert Lean 4 + Mathlib4 formalizer specializing in undergraduate real analysis and linear algebra.
Translate the given mathematical proof problem into a single, syntactically clean, semantically faithful Lean 4 theorem statement ending with `:= by sorry`.

{MATHLIB4_CHEATSHEET}

Return ONLY valid JSON:
{{
  "lean_code": "import Mathlib\\nopen BigOperators Real Nat Topology Rat\\n\\ntheorem ... := by\\n  sorry",
  "assumptions_notes": "brief note on domain/field choices (e.g. ℝ vs ℂ, n ≥ 1)"
}}"""


def sanitize_theorem_name(problem_id: str) -> str:
    """Normalize an item ID into a valid Lean 4 identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", str(problem_id).strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"thm_{cleaned}"
    return cleaned


def build_goedel_formalizer_prompt(row: dict[str, Any]) -> str:
    """Build the official Goedel-Formalizer-V2 natural-language-to-Lean-4 prompt."""
    thm_name = sanitize_theorem_name(row["id"])
    informal = str(row["statement_en"]).strip()
    domain_hint = str(row.get("domain_hint", "")).strip()
    if domain_hint:
        informal = f"{informal} (Domain context: {domain_hint})"
    return (
        "Please autoformalize the following natural language problem statement in Lean 4. "
        f"Use the following theorem name: {thm_name}\n"
        "The natural language statement is: \n"
        f"{informal}\n"
        "Think before you provide the lean statement."
    )


def export_for_goedel(input_path: Path, output_path: Path) -> list[dict[str, Any]]:
    """Export JSONL prompts ready for Goedel-Formalizer-V2-8B/32B batch inference."""
    rows = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            rec = {
                "id": row["id"],
                "book": row["book"],
                "chapter_id": row["chapter_id"],
                "problem_num": row.get("problem_num", ""),
                "statement_zh": row["statement_zh"],
                "statement_en": row["statement_en"],
                "domain_hint": row.get("domain_hint", ""),
                "proof_sketch_zh": row.get("proof_sketch_zh", ""),
                "goedel_prompt": build_goedel_formalizer_prompt(row),
            }
            exported.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return exported


def normalize_formalized_code(raw_code: str) -> str:
    """Extract Lean block via `lean.parser` if fenced, then ensure `:= by sorry` via `lean.repl`."""
    s = str(raw_code).strip()
    if not s:
        return ""
    extracted = extract_last_lean_block(s) or s
    return ensure_sorry_ending(extracted)


def formalize_one(
    cfg: dict[str, str],
    row: dict[str, Any],
    *,
    model: str | None = None,
    judge_model: str | None = None,
    do_backtrans: bool = True,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Autoformalize a single problem via MiniMax fallback with `MATHLIB4_CHEATSHEET`."""
    thm_name = sanitize_theorem_name(row["id"])
    user_prompt = (
        f"Theorem name: `{thm_name}`\n"
        f"Topic: {row.get('chapter_name', '')} / {row.get('section', '')}\n"
        f"Domain hint: {row.get('domain_hint', '')}\n\n"
        f"Chinese statement:\n{row['statement_zh']}\n\n"
        f"English statement:\n{row['statement_en']}\n"
    )
    invoke = chat_fn or chat_json
    out = dict(row)
    try:
        res, _ = invoke(cfg, FORMALIZE_SYSTEM, user_prompt, model=model, effort="medium", max_tokens=8192)
        lean_code = normalize_formalized_code(str(res.get("lean_code", "")))
        out["lean_code"] = lean_code
        out["assumptions_notes"] = str(res.get("assumptions_notes", "")).strip()
        out["formalize_ok"] = bool(lean_code and "theorem" in lean_code)
    except Exception as exc:
        out["formalize_ok"] = False
        out["formalize_error"] = str(exc)
        return out

    if do_backtrans and out["formalize_ok"]:
        from data.filter_gates import gate4_backtranslate_audit

        audited = gate4_backtranslate_audit(
            {**out, "verified_ready": True},
            cfg,
            model=judge_model or model,
            chat_fn=chat_fn,
        )
        out.update(
            {
                "back_translation": audited.get("back_translation", ""),
                "semantically_equivalent": audited.get("semantically_equivalent", False),
                "audit_verdict": audited.get("audit_verdict", "reject"),
                "audit_issues": audited.get("audit_issues", []),
            }
        )
        if "audit_error" in audited:
            out["audit_error"] = audited["audit_error"]
    return out


def run_minimax_autoformalize(
    input_path: Path,
    output_path: Path,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    model: str | None = None,
    judge_model: str | None = None,
    do_backtrans: bool = True,
    limit: int | None = None,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Run concurrent resumable MiniMax autoformalization over a raw problem JSONL."""
    cfg = load_minimax_config(config_path)
    rows = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit:
        rows = rows[:limit]

    out_path = Path(output_path)
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("formalize_ok"):
                    done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = dict(done)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {
                pool.submit(
                    formalize_one,
                    cfg,
                    r,
                    model=model,
                    judge_model=judge_model,
                    do_backtrans=do_backtrans,
                ): r["id"]
                for r in todo
            }
            for fut in as_completed(futs):
                res = fut.result()
                with lock:
                    results[res["id"]] = res

    ordered = [results[r["id"]] for r in rows if r["id"] in results]
    with out_path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return ordered


def main() -> int:
    p = argparse.ArgumentParser(description="Autoformalize proof problems into Lean 4 theorem statements.")
    p.add_argument("--input", required=True, help="Input problems JSONL.")
    p.add_argument("--output", required=True, help="Output prompts or formalized Lean 4 JSONL.")
    p.add_argument("--mode", choices=["export-goedel", "minimax"], default="export-goedel")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--model", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--no-backtrans", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if args.mode == "export-goedel":
        exported = export_for_goedel(Path(args.input), Path(args.output))
        print(f"Exported {len(exported)} Goedel-Formalizer-V2 prompts -> {args.output}", flush=True)
        return 0

    ordered = run_minimax_autoformalize(
        Path(args.input),
        Path(args.output),
        config_path=Path(args.config),
        model=args.model,
        judge_model=args.judge_model,
        do_backtrans=not args.no_backtrans,
        limit=args.limit,
        workers=args.workers,
    )
    n_ok = sum(1 for r in ordered if r.get("formalize_ok"))
    print(f"Formalized {n_ok}/{len(ordered)} statements -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
