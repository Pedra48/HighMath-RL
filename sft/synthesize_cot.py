#!/usr/bin/env python3
"""CoT Proof Distillation Pipeline with MathlibRetriever & Compiler-Guided Self-Correction.

Bridges natural-language undergraduate math reasoning (problem statement + textbook proof sketch +
retrieved real Mathlib4 v4.9.0 signatures) to 100% REPL-verified Lean 4 proofs while strictly
enforcing `has_reasoning_trace` on every emitted trajectory.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from lean.parser import bind_and_validate_proof, extract_last_lean_block, has_reasoning_trace
from sft.dataset import GOEDEL_COT_USER_PROMPT, THINK_COT_USER_PROMPT, apply_chat_preserving_cot

DEFAULT_RETRIEVER_INDEX = (
    Path(__file__).resolve().parent.parent / "datasets" / "mathlib4_index" / "declarations.jsonl"
)

_UNKNOWN_ID_RE = re.compile(
    r"(?:unknown (?:identifier|constant|namespace)|invalid field)\s+'([^']+)'",
    flags=re.IGNORECASE,
)


def extract_error_identifiers(compiler_error: str) -> list[str]:
    """Extract hallucinated or missing identifier names from a Lean 4 compiler error message."""
    seen: list[str] = []
    for match in _UNKNOWN_ID_RE.finditer(compiler_error or ""):
        ident = match.group(1).strip()
        if ident and ident not in seen:
            seen.append(ident)
    return seen


def build_retriever_query(problem: dict[str, Any], compiler_error: str = "") -> str:
    """Construct a hybrid Lean + natural-language query for `MathlibRetriever`."""
    parts = [
        str(problem.get("lean_code", "")).strip(),
        str(problem.get("statement_en", "")).strip(),
        str(problem.get("statement_zh", "")).strip(),
        str(problem.get("domain_hint", "")).strip(),
    ]
    err_ids = extract_error_identifiers(compiler_error)
    if err_ids:
        # Repeat error identifiers so BM25 boosts close real Mathlib4 v4.9.0 matches
        parts.append(" ".join(err_ids * 2))
    return "\n".join(p for p in parts if p)


def build_student_cot_prompt(
    lean_code: str,
    *,
    cot_format: str = "proof_plan",
    retrieved_context: str = "",
) -> str:
    """Build the clean inference-aligned user prompt saved in CoT-SFT `messages[0]`.

    Never leaks textbook `proof_sketch_zh` into the student prompt so train and eval match.
    """
    stmt = lean_code.strip()
    if cot_format == "think":
        base = THINK_COT_USER_PROMPT.format(formal_statement=stmt)
    elif cot_format == "proof_plan":
        base = GOEDEL_COT_USER_PROMPT.format(formal_statement=stmt)
    else:
        raise ValueError(f"Unsupported cot_format={cot_format!r}; expected 'proof_plan' or 'think'.")

    if retrieved_context.strip():
        return (
            f"{base}\n\n"
            "Relevant verified Mathlib4 (v4.9.0) declarations you may use if helpful:\n"
            f"{retrieved_context.strip()}"
        )
    return base


def build_distillation_prompt(
    problem: dict[str, Any],
    *,
    cot_format: str = "proof_plan",
    retrieved_context: str = "",
) -> str:
    """Build the Round-0 teacher prompt combining NL statement, optional sketch, and Mathlib4 hits."""
    lean_code = str(problem["lean_code"]).strip()
    stmt_zh = str(problem.get("statement_zh", "")).strip()
    stmt_en = str(problem.get("statement_en", "")).strip()
    sketch_zh = str(problem.get("proof_sketch_zh", "")).strip()

    if cot_format == "think":
        format_instr = (
            "1. Inside `<think>...</think>`, write a rigorous, self-contained mathematical proof plan "
            "mapping each informal step to exact Lean 4 / Mathlib4 v4.9.0 tactics and lemma names.\n"
            "2. After `</think>`, output ONE complete ```lean4 code block proving the exact theorem "
            "without `sorry`, `admit`, or `axiom`."
        )
    elif cot_format == "proof_plan":
        format_instr = (
            "1. Begin with a detailed `### Proof Plan` section explaining the mathematical strategy, "
            "intermediate `have` subgoals, and exact Mathlib4 v4.9.0 lemmas/tactics.\n"
            "2. Then output ONE complete ```lean4 code block proving the exact theorem without "
            "`sorry`, `admit`, or `axiom`."
        )
    else:
        raise ValueError(f"Unsupported cot_format={cot_format!r}; expected 'proof_plan' or 'think'.")

    sections: list[str] = [
        "You are an expert Lean 4 (v4.9.0) + Mathlib4 theorem prover distilling a verified "
        "reasoning-and-proof trajectory.",
        f"Target Formal Statement (preserve the EXACT theorem name, binders, and signature):\n```lean4\n{lean_code}\n```",
    ]
    if stmt_zh:
        sections.append(f"Original Problem Statement (Chinese):\n{stmt_zh}")
    if stmt_en:
        sections.append(f"Problem Statement (English):\n{stmt_en}")
    if sketch_zh:
        sections.append(
            "Mathematical Proof Idea (internalize this reasoning naturally into your own self-contained "
            "proof plan; NEVER mention 'the hint' or 'the textbook sketch'):\n"
            f"{sketch_zh}"
        )
    if retrieved_context.strip():
        sections.append(
            "Verified Mathlib4 v4.9.0 Declarations (real identifiers from the active v4.9.0 index — "
            "do NOT invent non-existent lemma names):\n"
            f"{retrieved_context.strip()}"
        )
    sections.append(
        "Output Requirements:\n"
        f"{format_instr}\n"
        "3. Keep all `import` / `set_option` / `open` header lines from the formal statement intact."
    )
    return "\n\n".join(sections)


def build_self_correction_prompt(
    problem: dict[str, Any],
    *,
    previous_attempt: str,
    compiler_error: str,
    cot_format: str = "proof_plan",
    retrieved_context: str = "",
) -> str:
    """Build a Compiler-Guided Self-Correction prompt feeding Lean 4 errors + retrieved signatures."""
    lean_code = str(problem["lean_code"]).strip()
    prev_code = extract_last_lean_block(previous_attempt) or previous_attempt[-4000:]
    sketch_zh = str(problem.get("proof_sketch_zh", "")).strip()

    if cot_format == "think":
        format_instr = (
            "Output a COMPLETE, standalone response starting with `<think>...</think>` (presenting the "
            "corrected full proof reasoning cleanly as a standalone derivation) followed by ONE complete "
            "```lean4 code block with zero `sorry`."
        )
    else:
        format_instr = (
            "Output a COMPLETE, standalone response starting with `### Proof Plan` (presenting the "
            "corrected full mathematical plan and subgoals cleanly) followed by ONE complete "
            "```lean4 code block with zero `sorry`."
        )

    sections: list[str] = [
        "Your previous Lean 4 (Mathlib4 v4.9.0) proof attempt failed verification with a compiler error. "
        "Diagnose the exact Lean 4 compiler message and repair the proof.",
        f"Target Formal Statement (MUST keep exact theorem name and signature):\n```lean4\n{lean_code}\n```",
    ]
    if sketch_zh:
        sections.append(
            "Underlying Mathematical Strategy (internalize naturally without mentioning a hint):\n"
            f"{sketch_zh}"
        )
    sections.append(f"Previous Failed Lean 4 Code:\n```lean4\n{prev_code.strip()}\n```")
    sections.append(f"Lean 4 v4.9.0 Compiler Error:\n```\n{compiler_error.strip()[:1500]}\n```")
    if retrieved_context.strip():
        sections.append(
            "Verified Mathlib4 v4.9.0 Declarations (use real v4.9.0 signatures instead of hallucinated names):\n"
            f"{retrieved_context.strip()}"
        )
    sections.append(f"Repair Instructions:\n{format_instr}")
    return "\n\n".join(sections)


def _splice_verified_code(response_text: str, bound_code: str) -> str:
    """Ensure the final ```lean4 block in `response_text` carries header-complete `bound_code`."""
    raw_code = extract_last_lean_block(response_text)
    if raw_code and raw_code in response_text:
        idx = response_text.rfind(raw_code)
        return response_text[:idx] + bound_code + response_text[idx + len(raw_code) :]
    return f"{response_text.rstrip()}\n\n```lean4\n{bound_code}\n```"


class OpenAICompatibleBackend:
    """Concurrent OpenAI-compatible `/chat/completions` client with zero hardcoded secrets."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        timeout: int = 180,
        max_workers: int = 8,
    ) -> None:
        if not base_url or not api_key or not model:
            raise ValueError(
                "OpenAICompatibleBackend requires explicit base_url, api_key, and model "
                "(via --api-config JSON or OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL env vars)."
            )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = int(timeout)
        self.max_workers = max(1, int(max_workers))

    @classmethod
    def from_env_or_config(
        cls,
        config_path: Path | None = None,
        *,
        model_override: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        timeout: int = 180,
        max_workers: int = 8,
    ) -> "OpenAICompatibleBackend":
        cfg: dict[str, Any] = {}
        if config_path is not None:
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        base_url = str(os.environ.get("OPENAI_BASE_URL") or cfg.get("base_url") or "").strip()
        api_key = str(os.environ.get("OPENAI_API_KEY") or cfg.get("api_key") or "").strip()
        model = str(model_override or os.environ.get("OPENAI_MODEL") or cfg.get("model") or "").strip()
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_workers=max_workers,
        )

    def _call_single(self, prompt: str) -> str:
        import requests

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        content = str(choice.get("content") or "")
        reasoning = str(choice.get("reasoning_content") or "").strip()
        if reasoning and "<think>" not in content:
            return f"<think>\n{reasoning}\n</think>\n\n{content.lstrip()}"
        return content

    def generate_batch(self, prompts: list[str], n: int = 1) -> list[list[str]]:
        if not prompts or n <= 0:
            return [[] for _ in prompts]
        tasks: list[tuple[int, int, str]] = [
            (p_idx, s_idx, prompt)
            for p_idx, prompt in enumerate(prompts)
            for s_idx in range(n)
        ]
        results: list[list[str]] = [["" for _ in range(n)] for _ in prompts]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks))) as pool:
            fut_map = {pool.submit(self._call_single, prompt): (p_idx, s_idx) for p_idx, s_idx, prompt in tasks}
            for fut in as_completed(fut_map):
                p_idx, s_idx = fut_map[fut]
                try:
                    results[p_idx][s_idx] = fut.result()
                except Exception as exc:
                    print(f"[Distill API] Request ({p_idx}, {s_idx}) failed: {exc}", flush=True)
                    results[p_idx][s_idx] = ""
        return results


class VLLMBackend:
    """High-throughput local/Colab vLLM teacher generator with Blackwell `sm_120` auto-detection."""

    def __init__(
        self,
        *,
        model_id: str,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        max_model_len: int = 12288,
        gpu_mem: float = 0.90,
    ) -> None:
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model_id = model_id
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

        is_blackwell = False
        if torch.cuda.is_available():
            major = int(torch.cuda.get_device_properties(0).major)
            if major >= 10:
                is_blackwell = True
                os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "dtype": "bfloat16",
            "gpu_memory_utilization": gpu_mem,
            "max_model_len": max_model_len,
            "trust_remote_code": True,
        }
        if is_blackwell:
            try:
                from vllm.config import AttentionConfig

                llm_kwargs["attention_config"] = AttentionConfig(backend="TRITON_ATTN")
            except Exception:
                pass
        self.llm = LLM(**llm_kwargs)

    def generate_batch(self, prompts: list[str], n: int = 1) -> list[list[str]]:
        from vllm import SamplingParams

        if not prompts or n <= 0:
            return [[] for _ in prompts]
        formatted = [
            apply_chat_preserving_cot(
                self.tokenizer,
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        sp = SamplingParams(n=n, temperature=self.temperature, top_p=0.95, max_tokens=self.max_tokens)
        outputs = self.llm.generate(formatted, sp)
        return [[o.text for o in out.outputs] for out in outputs]

    def close(self) -> None:
        import gc

        if hasattr(self, "llm"):
            del self.llm
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def synthesize_cot_dataset(
    problems: list[dict[str, Any]],
    *,
    backend: Any,
    repl: Any,
    out_jsonl: Path,
    retriever: Any | None = None,
    top_k: int = 15,
    cot_format: str = "proof_plan",
    n_candidates: int = 4,
    max_rounds: int = 2,
    max_verified_per_problem: int = 2,
    min_cot_chars: int = 40,
    lean_timeout: int = 45,
    include_retrieved_in_student_prompt: bool = False,
    teacher_model_label: str = "teacher",
    resume: bool = True,
) -> dict[str, Any]:
    """Run multi-round CoT distillation + Lean 4 REPL verification + compiler-guided self-correction.

    Emits ONLY trajectories that:
      1. Pass `lean.parser.bind_and_validate_proof` (exact theorem signature & anti-cheat).
      2. Pass `repl.check_statement(..., allow_sorry=False)` in Lean 4 v4.9.0.
      3. Pass `lean.parser.has_reasoning_trace(..., min_chars=min_cot_chars)`.
    """
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    verified_counts: Counter[str] = Counter()
    existing_records: list[dict[str, Any]] = []
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                rec = json.loads(line_s)
            except json.JSONDecodeError:
                continue
            existing_records.append(rec)
            verified_counts[str(rec.get("id", ""))] += 1
    else:
        out_jsonl.write_text("", encoding="utf-8")

    pending_problems = [
        p for p in problems if verified_counts[str(p["id"])] < max_verified_per_problem
    ]

    stats_by_round: dict[str, dict[str, int]] = {}
    rejection_reasons: Counter[str] = Counter()
    emitted_records: list[dict[str, Any]] = list(existing_records)
    t0 = time.time()

    # Pre-retrieve Round-0 Mathlib4 v4.9.0 context per pending problem
    base_hits_by_id: dict[str, list[dict[str, Any]]] = {}
    base_ctx_by_id: dict[str, str] = {}
    for prob in pending_problems:
        pid = str(prob["id"])
        if retriever is not None and top_k > 0:
            q = build_retriever_query(prob)
            hits = retriever.retrieve(q, top_k=top_k)
            base_hits_by_id[pid] = hits
            base_ctx_by_id[pid] = retriever.format_for_prompt(hits)
        else:
            base_hits_by_id[pid] = []
            base_ctx_by_id[pid] = ""

    # Track compile_err candidates eligible for self-correction: list of (prob, prev_text, compiler_err)
    repair_queue: list[tuple[dict[str, Any], str, str]] = []

    def _verify_and_record(
        prob: dict[str, Any],
        cand_text: str,
        round_idx: int,
        round_counter: Counter[str],
    ) -> tuple[bool, str, str]:
        pid = str(prob["id"])
        if verified_counts[pid] >= max_verified_per_problem:
            return False, "quota_reached", ""
        if not cand_text or not cand_text.strip():
            round_counter["empty_response"] += 1
            rejection_reasons["empty_response"] += 1
            return False, "empty_response", ""

        bound_code, parse_reason = bind_and_validate_proof(cand_text, str(prob["lean_code"]))
        if parse_reason != "ok" or bound_code is None:
            round_counter[parse_reason] += 1
            rejection_reasons[parse_reason] += 1
            return False, parse_reason, ""

        ok, err = repl.check_statement(bound_code, allow_sorry=False, timeout=lean_timeout)
        if not ok:
            round_counter["compile_err"] += 1
            rejection_reasons["compile_err"] += 1
            return False, "compile_err", err

        final_assistant = _splice_verified_code(cand_text, bound_code)
        if not has_reasoning_trace(final_assistant, min_chars=min_cot_chars):
            round_counter["missing_cot"] += 1
            rejection_reasons["missing_cot"] += 1
            return False, "missing_cot", ""

        student_ctx = base_ctx_by_id.get(pid, "") if include_retrieved_in_student_prompt else ""
        student_prompt = build_student_cot_prompt(
            str(prob["lean_code"]),
            cot_format=cot_format,
            retrieved_context=student_ctx,
        )
        record = {
            "id": pid,
            "book": prob.get("book", "unknown"),
            "chapter_id": prob.get("chapter_id", "unknown"),
            "problem_num": prob.get("problem_num", ""),
            "statement_zh": prob.get("statement_zh", ""),
            "lean_code": prob["lean_code"],
            "verified_proof_code": bound_code,
            "cot_format": cot_format,
            "round_solved": round_idx,
            "teacher_model": teacher_model_label,
            "retrieved_lemmas": [h.get("full_name", "") for h in base_hits_by_id.get(pid, []) if h.get("full_name")],
            "messages": [
                {"role": "user", "content": student_prompt},
                {"role": "assistant", "content": final_assistant},
            ],
        }
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        verified_counts[pid] += 1
        emitted_records.append(record)
        round_counter["verified_cot"] += 1
        return True, "verified_cot", ""

    # --- Round 0: Initial Teacher Distillation ---
    if pending_problems:
        r0_prompts = [
            build_distillation_prompt(
                prob,
                cot_format=cot_format,
                retrieved_context=base_ctx_by_id[str(prob["id"])],
            )
            for prob in pending_problems
        ]
        r0_batches = backend.generate_batch(r0_prompts, n=n_candidates)
        r0_counts: Counter[str] = Counter()
        for prob, cands in zip(pending_problems, r0_batches):
            pid = str(prob["id"])
            for cand_text in cands:
                if verified_counts[pid] >= max_verified_per_problem:
                    break
                ok, reason, err = _verify_and_record(prob, cand_text, 0, r0_counts)
                if not ok and reason == "compile_err":
                    repair_queue.append((prob, cand_text, err))
        stats_by_round["round_0"] = dict(r0_counts)

    # --- Rounds 1..max_rounds: Compiler-Guided Self-Correction ---
    for r_idx in range(1, max_rounds + 1):
        active_repairs = [
            (prob, prev_text, err)
            for prob, prev_text, err in repair_queue
            if verified_counts[str(prob["id"])] < max_verified_per_problem
        ]
        if not active_repairs:
            break

        repair_prompts: list[str] = []
        for prob, prev_text, err in active_repairs:
            pid = str(prob["id"])
            ctx = base_ctx_by_id.get(pid, "")
            if retriever is not None and top_k > 0 and extract_error_identifiers(err):
                hits = retriever.retrieve(build_retriever_query(prob, compiler_error=err), top_k=top_k)
                ctx = retriever.format_for_prompt(hits)
            repair_prompts.append(
                build_self_correction_prompt(
                    prob,
                    previous_attempt=prev_text,
                    compiler_error=err,
                    cot_format=cot_format,
                    retrieved_context=ctx,
                )
            )

        repair_batches = backend.generate_batch(repair_prompts, n=1)
        next_queue: list[tuple[dict[str, Any], str, str]] = []
        r_counts: Counter[str] = Counter()

        for (prob, _, _), cands in zip(active_repairs, repair_batches):
            pid = str(prob["id"])
            if verified_counts[pid] >= max_verified_per_problem or not cands:
                continue
            rep_text = cands[0]
            ok, reason, new_err = _verify_and_record(prob, rep_text, r_idx, r_counts)
            if not ok and reason == "compile_err":
                next_queue.append((prob, rep_text, new_err))

        stats_by_round[f"round_{r_idx}"] = dict(r_counts)
        repair_queue = next_queue

    solved_problem_ids = sorted(pid for pid, cnt in verified_counts.items() if cnt > 0)
    summary = {
        "total_problems": len(problems),
        "solved_problems": len(solved_problem_ids),
        "solve_rate": round(len(solved_problem_ids) / max(1, len(problems)), 4),
        "emitted_trajectories": len(emitted_records),
        "cot_format": cot_format,
        "max_rounds": max_rounds,
        "n_candidates": n_candidates,
        "top_k_retriever": top_k if retriever is not None else 0,
        "elapsed_seconds": round(time.time() - t0, 1),
        "stats_by_round": stats_by_round,
        "rejection_reasons": dict(rejection_reasons),
        "solved_ids": solved_problem_ids,
    }
    summary_path = out_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Synthesize 100%-verified Reasoning-Preserving CoT-SFT trajectories in Lean 4 v4.9.0."
    )
    p.add_argument("--input", required=True, help="Input problems JSONL (e.g. datasets/splits/train.jsonl)")
    p.add_argument("--output", required=True, help="Output verified CoT-SFT JSONL (e.g. datasets/sft_cot/train_cot.jsonl)")
    p.add_argument("--backend", choices=["api", "vllm"], default="api")
    p.add_argument("--api-config", default=None, help="Optional JSON config with base_url, api_key, model")
    p.add_argument("--model", default=None, help="Model ID for vLLM or override for API backend")
    p.add_argument("--cot-format", choices=["proof_plan", "think"], default="proof_plan")
    p.add_argument("--n-candidates", type=int, default=4)
    p.add_argument("--max-rounds", type=int, default=2, help="Compiler-guided self-correction rounds")
    p.add_argument("--max-per-problem", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--use-retriever", action="store_true", default=True)
    p.add_argument("--no-retriever", dest="use_retriever", action="store_false")
    p.add_argument("--retriever-index", default=str(DEFAULT_RETRIEVER_INDEX))
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--include-retrieved-in-student", action="store_true")
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--lean-timeout", type=int, default=45)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args(argv)

    from lean.repl import PersistentLeanRepl
    from lean.retriever import MathlibRetriever

    problems = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    retriever = None
    if args.use_retriever:
        idx_path = Path(args.retriever_index)
        if idx_path.exists():
            retriever = MathlibRetriever.build_or_load(idx_path)
        else:
            print(f"[Distill] Warning: retriever index not found at {idx_path}; proceeding without retriever.", flush=True)

    if args.backend == "vllm":
        model_id = args.model or "Goedel-LM/Goedel-Prover-V2-8B"
        backend: Any = VLLMBackend(
            model_id=model_id,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        teacher_label = model_id
    else:
        cfg_path = Path(args.api_config) if args.api_config else None
        backend = OpenAICompatibleBackend.from_env_or_config(
            cfg_path,
            model_override=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        teacher_label = backend.model

    repl = PersistentLeanRepl(args.mathlib_dir, args.lake_bin, shard_id=0)
    try:
        summary = synthesize_cot_dataset(
            problems,
            backend=backend,
            repl=repl,
            out_jsonl=Path(args.output),
            retriever=retriever,
            top_k=args.top_k,
            cot_format=args.cot_format,
            n_candidates=args.n_candidates,
            max_rounds=args.max_rounds,
            max_verified_per_problem=args.max_per_problem,
            lean_timeout=args.lean_timeout,
            include_retrieved_in_student_prompt=args.include_retrieved_in_student,
            teacher_model_label=teacher_label,
            resume=not args.no_resume,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    finally:
        repl.close()
        if hasattr(backend, "close"):
            backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
