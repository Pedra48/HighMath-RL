#!/usr/bin/env python3
"""Zero-Retriever Single-Model + Compiler-Feedback Harness Benchmark for Pre-Trained Lean 4 v4.9.0 Provers.

Evaluates open-source whole-proof Lean 4 v4.9.0 models on `datasets/splits/val.jsonl` (45 held-out
Pei Zhuan + White Book pure proof problems) with zero external retriever:
  - `deepseek-ai/DeepSeek-Prover-V2-7B`
  - `AI-MO/Kimina-Prover-Distill-8B`
  - `Goedel-LM/Goedel-Prover-V2-8B`

Each model solves problems completely standalone:
  1. Round 0: Generates natural-language / `<think>` mathematical proof plan + full Lean 4 v4.9.0 code.
  2. Rounds 1..K: Receives exact Lean 4 v4.9.0 REPL compiler diagnostics on failed attempts and repairs
     its own proof without `sorry` or `admit`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from eval.harness_qwen3_lean4 import _summarize_round, _verify_batch_repl  # noqa: E402
from lean.parser import extract_last_lean_block  # noqa: E402

COT_PLAN_PROMPT_TMPL = """Complete the following Lean 4 code:

```lean4
{formal_with_comment}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""

KIMINA_USER_TMPL = """Think about and solve the following problem step by step in Lean 4.
# Problem: {statement_zh}
# Formal statement:
```lean4
{formal_statement}
```
"""

REPAIR_USER_TMPL = """The previous Lean 4 proof attempt failed verification in Lean 4 (v4.9.0 + Mathlib4) with the following compiler error:
```text
{compiler_error}
```

Carefully analyze the compiler error, fix any invalid lemma names, binder/quantifier introductions, or tactic type mismatches (prove intermediate steps explicitly with `have` when needed, keep the exact original `theorem` signature, and never use `sorry` or `admit`), then provide a revised proof plan and complete Lean 4 code block."""

DEFAULT_MODEL_SPECS: list[dict[str, str]] = [
    {
        "slug": "deepseek_prover_v2_7b",
        "model_id": "deepseek-ai/DeepSeek-Prover-V2-7B",
        "label": "DeepSeek-Prover-V2-7B",
        "style": "cot_plan",
        "stage_marker": "__DS_PROVER_V2_DONE__",
    },
    {
        "slug": "kimina_prover_distill_8b",
        "model_id": "AI-MO/Kimina-Prover-Distill-8B",
        "label": "Kimina-Prover-Distill-8B",
        "style": "kimina",
        "stage_marker": "__KIMINA_8B_DONE__",
    },
    {
        "slug": "goedel_prover_v2_8b",
        "model_id": "Goedel-LM/Goedel-Prover-V2-8B",
        "label": "Goedel-Prover-V2-8B",
        "style": "cot_plan",
        "stage_marker": "__GOEDEL_V2_DONE__",
    },
]


def _attach_problem_doc_comment(lean_code: str, statement_zh: str) -> str:
    """Insert `/-- <problem> -/` immediately above `theorem ...` while keeping headers intact."""
    clean_zh = str(statement_zh or "").replace("-/", "- /").strip()
    if not clean_zh:
        return lean_code.strip()
    m = re.search(r"(?m)^theorem\s+", lean_code)
    if not m:
        return f"/-- {clean_zh} -/\n{lean_code.strip()}"
    pos = m.start()
    return f"{lean_code[:pos]}/-- {clean_zh} -/\n{lean_code[pos:].strip()}"


def _build_initial_messages(style: str, row: dict[str, Any]) -> list[dict[str, str]]:
    lean_gt = row["lean_code"].strip()
    stmt_zh = str(row.get("statement_zh", "")).strip()
    if style == "kimina":
        return [
            {"role": "system", "content": "You are an expert in mathematics and Lean 4."},
            {
                "role": "user",
                "content": KIMINA_USER_TMPL.format(statement_zh=stmt_zh, formal_statement=lean_gt),
            },
        ]
    formal_with_doc = _attach_problem_doc_comment(lean_gt, stmt_zh)
    return [
        {
            "role": "user",
            "content": COT_PLAN_PROMPT_TMPL.format(formal_with_comment=formal_with_doc),
        }
    ]


def _render_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def evaluate_single_prover(
    *,
    spec: dict[str, str],
    rows: list[dict[str, Any]],
    out_dir: Path,
    n_samples: int,
    max_tokens: int,
    repair_rounds: int,
    temperature: float,
    mathlib_dir: str,
    lake_bin: str,
    lean_workers: int,
    lean_timeout: int,
) -> dict[str, Any]:
    import torch

    is_blackwell = False
    if torch.cuda.is_available():
        major = int(torch.cuda.get_device_properties(0).major)
        if major >= 10:
            is_blackwell = True
            os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
            print(f"[Bench] Blackwell sm_{major}x detected -> forcing TRITON_ATTN", flush=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    model_id = spec["model_id"]
    label = spec["label"]
    slug = spec["slug"]
    style = spec["style"]

    t_start = time.time()
    print(f"\n==================== EVALUATING {label} ({model_id}) ====================", flush=True)
    hf_cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    hf_max_pos = int(getattr(hf_cfg, "max_position_embeddings", 32768) or 32768)
    max_model_len = min(hf_max_pos, max_tokens + 8192)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    llm_kwargs: dict[str, Any] = dict(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=max_model_len,
        max_num_seqs=32,
        enforce_eager=True,
        trust_remote_code=True,
    )
    if is_blackwell:
        try:
            from vllm.config import AttentionConfig

            llm_kwargs["attention_config"] = AttentionConfig(backend="TRITON_ATTN")
        except Exception:
            pass

    llm = LLM(**llm_kwargs)
    trajectories: list[dict[str, Any]] = []
    round_summaries: list[dict[str, Any]] = []

    try:
        # ==================== ROUND 0: Initial CoT + Lean 4 Generation ====================
        r0_prompts = [_render_chat(tokenizer, _build_initial_messages(style, r)) for r in rows]
        sp0 = SamplingParams(n=n_samples, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        print(
            f"[{label} Round 0] Generating {len(rows)} x {n_samples} CoT + Lean 4 proofs (max_tokens={max_tokens})...",
            flush=True,
        )
        t_r0 = time.time()
        r0_outs = llm.generate(r0_prompts, sp0)
        print(f"[{label} Round 0] Generation done in {time.time() - t_r0:.1f}s; running Lean 4 v4.9.0 REPL...", flush=True)

        r0_cands: list[dict[str, Any]] = []
        for row, out in zip(rows, r0_outs):
            init_msgs = _build_initial_messages(style, row)
            for s_idx, o in enumerate(out.outputs):
                tr_idx = len(trajectories)
                trajectories.append(
                    {
                        "traj_idx": tr_idx,
                        "problem_id": row["id"],
                        "book": row["book"],
                        "chapter_id": row["chapter_id"],
                        "sample_idx": s_idx,
                        "init_msgs": init_msgs,
                        "lean_gt": row["lean_code"].strip(),
                        "solved_by_round": None,
                        "winning_proof": "",
                        "history": [],
                        "_latest_text": o.text,
                        "_latest_tokens": len(o.token_ids),
                        "_latest_fin": str(o.finish_reason),
                    }
                )
                r0_cands.append({"idx": tr_idx, "text": o.text, "ground_truth": row["lean_code"].strip()})

        r0_ver = _verify_batch_repl(
            r0_cands,
            mathlib_dir=mathlib_dir,
            lake_bin=lake_bin,
            n_workers=lean_workers,
            timeout=lean_timeout,
        )
        for tr, vr in zip(trajectories, r0_ver):
            code_blk = extract_last_lean_block(tr["_latest_text"]) or tr["_latest_text"][-1800:]
            tr["last_code_attempt"] = f"```lean4\n{code_blk[:3600]}\n```"
            tr["last_err"] = vr["err"]
            tr["history"].append(
                {
                    "round": 0,
                    "ok": vr["ok"],
                    "reason": vr["reason"],
                    "subreason": vr["subreason"],
                    "num_tokens": tr["_latest_tokens"],
                    "finish_reason": tr["_latest_fin"],
                    "err": vr["err"],
                }
            )
            if vr["ok"]:
                tr["solved_by_round"] = 0
                tr["winning_proof"] = vr["proof_code"]

        s0 = _summarize_round(rows, trajectories, 0, n_samples)
        round_summaries.append(s0)
        print(
            f"[{label} Round 0] Solved {s0['overall']['solved_any']}/{len(rows)} "
            f"(Pass@1={s0['overall']['pass@1']:.2%}, Pass@4={s0['overall']['pass@4']:.2%}) "
            f"| IDs={s0['overall']['solved_ids']}",
            flush=True,
        )

        # ==================== ROUNDS 1..K: Compiler-Guided Self-Repair ====================
        sp_rep = SamplingParams(n=1, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        for r_idx in range(1, repair_rounds + 1):
            unresolved = [tr for tr in trajectories if tr["solved_by_round"] is None]
            if not unresolved:
                round_summaries.append(_summarize_round(rows, trajectories, r_idx, n_samples))
                continue

            print(
                f"[{label} Round {r_idx}] Repairing {len(unresolved)} failed trajectories with Lean 4 compiler diagnostics...",
                flush=True,
            )
            rep_prompts: list[str] = []
            for tr in unresolved:
                msgs = list(tr["init_msgs"]) + [
                    {"role": "assistant", "content": tr["last_code_attempt"]},
                    {"role": "user", "content": REPAIR_USER_TMPL.format(compiler_error=tr["last_err"][:700])},
                ]
                rep_prompts.append(_render_chat(tokenizer, msgs))

            rep_outs = llm.generate(rep_prompts, sp_rep)
            rep_cands = []
            for tr, out in zip(unresolved, rep_outs):
                o = out.outputs[0]
                tr["_latest_text"] = o.text
                tr["_latest_tokens"] = len(o.token_ids)
                tr["_latest_fin"] = str(o.finish_reason)
                rep_cands.append({"idx": tr["traj_idx"], "text": o.text, "ground_truth": tr["lean_gt"]})

            rep_ver = _verify_batch_repl(
                rep_cands,
                mathlib_dir=mathlib_dir,
                lake_bin=lake_bin,
                n_workers=lean_workers,
                timeout=lean_timeout,
            )
            for tr, vr in zip(unresolved, rep_ver):
                code_blk = extract_last_lean_block(tr["_latest_text"]) or tr["_latest_text"][-1800:]
                tr["last_code_attempt"] = f"```lean4\n{code_blk[:3600]}\n```"
                tr["last_err"] = vr["err"]
                tr["history"].append(
                    {
                        "round": r_idx,
                        "ok": vr["ok"],
                        "reason": vr["reason"],
                        "subreason": vr["subreason"],
                        "num_tokens": tr["_latest_tokens"],
                        "finish_reason": tr["_latest_fin"],
                        "err": vr["err"],
                    }
                )
                if vr["ok"]:
                    tr["solved_by_round"] = r_idx
                    tr["winning_proof"] = vr["proof_code"]

            sr = _summarize_round(rows, trajectories, r_idx, n_samples)
            round_summaries.append(sr)
            print(
                f"[{label} Round {r_idx}] Cumulative Solved {sr['overall']['solved_any']}/{len(rows)} "
                f"(Pass@1={sr['overall']['pass@1']:.2%}, Pass@4={sr['overall']['pass@4']:.2%}) "
                f"| IDs={sr['overall']['solved_ids']}",
                flush=True,
            )
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(2.0)

    traj_path = out_dir / f"{slug}_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as ft:
        for tr in trajectories:
            clean_tr = {k: v for k, v in tr.items() if not k.startswith("_") and k != "init_msgs"}
            ft.write(json.dumps(clean_tr, ensure_ascii=False) + "\n")

    summary = {
        "slug": slug,
        "model_id": model_id,
        "model": label,
        "retriever_enabled": False,
        "n_samples": n_samples,
        "max_tokens": max_tokens,
        "repair_rounds": repair_rounds,
        "total_seconds": round(time.time() - t_start, 1),
        "rounds": {f"round_{s['round']}": s for s in round_summaries},
        "final": round_summaries[-1],
    }
    (out_dir / f"{slug}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(spec["stage_marker"], flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark pre-trained Lean 4 v4.9.0 provers without retriever.")
    p.add_argument("--input", required=True, help="datasets/splits/val.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--models",
        default="deepseek_prover_v2_7b,kimina_prover_distill_8b,goedel_prover_v2_8b",
        help="Comma-separated model slugs from DEFAULT_MODEL_SPECS",
    )
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--repair-rounds", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--lean-workers", type=int, default=4)
    p.add_argument("--lean-timeout", type=int, default=45)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]

    wanted_list = [m.strip() for m in args.models.split(",") if m.strip()]
    by_slug = {s["slug"]: s for s in DEFAULT_MODEL_SPECS}
    specs = [by_slug[m] for m in wanted_list if m in by_slug]
    if not specs:
        raise ValueError(f"No matching model specs for --models={args.models!r}")

    lb_path = out_dir / "leaderboard_summary.json"
    if lb_path.exists():
        try:
            leaderboard = json.loads(lb_path.read_text(encoding="utf-8"))
        except Exception:
            leaderboard = {"benchmark_problems": len(rows), "n_samples": args.n_samples, "models": {}}
    else:
        leaderboard = {"benchmark_problems": len(rows), "n_samples": args.n_samples, "models": {}}
    for spec in specs:
        res = evaluate_single_prover(
            spec=spec,
            rows=rows,
            out_dir=out_dir,
            n_samples=args.n_samples,
            max_tokens=args.max_tokens,
            repair_rounds=args.repair_rounds,
            temperature=args.temperature,
            mathlib_dir=args.mathlib_dir,
            lake_bin=args.lake_bin,
            lean_workers=args.lean_workers,
            lean_timeout=args.lean_timeout,
        )
        leaderboard["models"][spec["slug"]] = {
            "model": spec["label"],
            "model_id": spec["model_id"],
            "r0_solved": res["rounds"]["round_0"]["overall"]["solved_any"],
            "r0_pass@1": res["rounds"]["round_0"]["overall"]["pass@1"],
            "r0_pass@4": res["rounds"]["round_0"]["overall"]["pass@4"],
            "final_solved": res["final"]["overall"]["solved_any"],
            "final_pass@1": res["final"]["overall"]["pass@1"],
            "final_pass@4": res["final"]["overall"]["pass@4"],
            "peizhuan_solved": res["final"]["by_book"]["peizhuan"]["solved_any"],
            "whitebook_solved": res["final"]["by_book"]["whitebook"]["solved_any"],
            "truncated_rate": res["final"]["overall"]["truncated_rate"],
            "solved_ids": res["final"]["overall"]["solved_ids"],
            "total_seconds": res["total_seconds"],
        }
        (out_dir / "leaderboard_summary.json").write_text(
            json.dumps(leaderboard, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("\n=== PRE-TRAINED LEAN 4 PROVERS ZERO-RETRIEVER LEADERBOARD ===", flush=True)
    print(json.dumps(leaderboard, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
