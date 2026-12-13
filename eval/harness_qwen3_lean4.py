#!/usr/bin/env python3
"""Single-Model `Qwen3-Lean4` 3-Step Inference & Verification Harness.

Executes the unified single-model reasoning-and-formalization loop on held-out benchmarks
(`datasets/splits/val.jsonl` or `datasets/cmc/`):
  Step 1: `Qwen3-Lean4` reads the math problem and generates a natural-language proof (`n` trajectories).
  Step 2: The SAME `Qwen3-Lean4` model translates its own natural-language proof into Lean 4 v4.9.0.
  Step 3: Lean 4 v4.9.0 + Mathlib4 REPL judges correctness; for failed trajectories, feeds the
          exact compiler diagnostic back to the SAME `Qwen3-Lean4` model for `K` repair rounds,
          reporting cumulative `Pass@1 / Pass@4` across Round 0 (1-shot) .. Round K.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import queue
import sys
import time
from typing import Any

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from eval.evaluate import _pct, classify_compile_error, pass_at_k  # noqa: E402
from lean.parser import bind_and_validate_proof, extract_last_lean_block  # noqa: E402
from lean.repl import PersistentLeanRepl, ReplPool  # noqa: E402
from lean.retriever import MathlibRetriever  # noqa: E402
from sft.build_large_scale_sft_v2 import (  # noqa: E402
    TURN2_WITH_REFS_TMPL,
    TURN3_WITH_REFS_TMPL,
    format_retrieved_hits_bullets,
)
from sft.build_nl_lean_sft import TURN1_USER_TMPL, TURN2_USER_TMPL, TURN3_USER_TMPL  # noqa: E402


def _render_thinking_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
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


def _extract_nl_proof_from_step1(text: str) -> tuple[str, bool]:
    """Extract clean post-`</think>` natural-language proof (with graceful fallback if truncated)."""
    s = str(text or "").strip()
    if "</think>" in s:
        after = s.split("</think>", 1)[1].strip()
        if len(after) >= 30:
            return after, True
    # Fallback: strip leading `<think>` tag and keep the last 1800 chars of mathematical reasoning
    cleaned = s.replace("<think>", "").replace("</think>", "").strip()
    return cleaned[-1800:], False


def _format_last_code_attempt(
    text: str,
    *,
    prompt_opened_think: bool = False,
    max_chars: int = 3000,
) -> str:
    """Format the previous Lean 4 code attempt cleanly without wrapping non-code prose or slicing mid-fence."""
    code_blk = extract_last_lean_block(text, prompt_opened_think=prompt_opened_think).strip()
    if code_blk:
        if len(code_blk) > max_chars:
            code_blk = code_blk[:max_chars].rstrip() + "\n-- [truncated]"
        return f"```lean4\n{code_blk}\n```"
    return "（上一轮未输出完整的 Lean 4 代码块，可能因思考过程过长而被截断。）"


def _create_parallel_repl_pool(
    n_workers: int,
    mathlib_dir: str,
    lake_bin: str,
    *,
    repl_factory: Any = PersistentLeanRepl,
) -> ReplPool:
    """Boot `n_workers` persistent Lean 4 REPL workers concurrently (no `fork` after CUDA init)."""
    n_eff = max(1, int(n_workers))
    pool = ReplPool.__new__(ReplPool)
    pool.pool = queue.Queue()

    def _boot(sid: int) -> Any:
        if sid > 0:
            time.sleep(sid * 1.2)
        return repl_factory(mathlib_dir, lake_bin, shard_id=sid)

    print(
        f"[Harness REPL] Pre-warming {n_eff} persistent Lean 4.9 REPL worker(s) from {mathlib_dir}...",
        flush=True,
    )
    started: list[Any] = []
    try:
        with ThreadPoolExecutor(max_workers=n_eff) as ex:
            futs = [ex.submit(_boot, sid) for sid in range(n_eff)]
            for fut in as_completed(futs):
                w = fut.result()
                started.append(w)
                pool.pool.put(w)
    except Exception:
        for w in started:
            try:
                w.close()
            except Exception:
                pass
        raise
    print(f"[Harness REPL] All {n_eff} persistent REPL worker(s) ready.", flush=True)
    return pool


def _verify_single_candidate(
    item: dict[str, Any],
    repl_pool: ReplPool,
    timeout: int,
) -> dict[str, Any]:
    txt = item["text"]
    gt = item["ground_truth"]
    opened_think = bool(item.get("prompt_opened_think", False))
    bound, reason = bind_and_validate_proof(txt, gt, prompt_opened_think=opened_think)
    if reason != "ok" or bound is None:
        return {
            "idx": item["idx"],
            "ok": False,
            "reason": reason,
            "subreason": reason,
            "err": _format_structural_error(reason),
            "proof_code": "",
        }
    res = repl_pool.verify(bound, allow_sorry=False, timeout=timeout)
    ok = bool(res.get("ok"))
    err = str(res.get("error", ""))
    return {
        "idx": item["idx"],
        "ok": ok,
        "reason": "proved" if ok else "compile_err",
        "subreason": "proved" if ok else classify_compile_error(err),
        "err": "" if ok else err[:1500],
        "proof_code": bound if ok else "",
    }


def _verify_batch_repl(
    candidates: list[dict[str, Any]],
    *,
    mathlib_dir: str,
    lake_bin: str,
    n_workers: int,
    timeout: int,
    repl_pool: ReplPool | None = None,
) -> list[dict[str, Any]]:
    """Verify a list of `{'idx', 'text', 'ground_truth', ...}` via a persistent `ReplPool` (no CUDA+fork)."""
    if not candidates:
        return []
    eff_workers = max(1, min(n_workers, len(candidates)))
    owns_pool = repl_pool is None
    active_pool = repl_pool or _create_parallel_repl_pool(eff_workers, mathlib_dir, lake_bin)

    out_all: list[dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = [
                ex.submit(_verify_single_candidate, item, active_pool, timeout)
                for item in candidates
            ]
            for fut in as_completed(futs):
                out_all.append(fut.result())
    finally:
        if owns_pool:
            active_pool.close()

    by_idx = {r["idx"]: r for r in out_all}
    return [by_idx[c["idx"]] for c in candidates]


def _format_structural_error(reason: str) -> str:
    if reason == "no_code_block":
        return "未输出完整的 ```lean4 ... ``` 代码块（可能思考过长被截断），请简明思考后直接给出完整 Lean 4 代码。"
    if reason == "banned_token":
        return "代码中包含被禁止的 `sorry` / `admit` / `axiom` 占位符，请补全所有子目标的真实 tactic 证明。"
    if reason == "sig_mismatch":
        return "输出的 theorem 名称或类型签名与原题不一致，请严格保留原题完整 theorem 声明与题头。"
    return f"代码结构校验未通过: {reason}"


def _summarize_round(
    rows: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    round_idx: int,
    n_samples: int,
) -> dict[str, Any]:
    by_prob: dict[str, list[dict[str, Any]]] = {r["id"]: [] for r in rows}
    for tr in trajectories:
        by_prob[tr["problem_id"]].append(tr)

    def _agg(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub_rows:
            return {}
        n_probs = len(sub_rows)
        cs = []
        subreasons: Counter[str] = Counter()
        trunc_cnt = 0
        ok_lens: list[int] = []
        fail_lens: list[int] = []
        solved_ids: list[str] = []

        for r in sub_rows:
            trs = by_prob[r["id"]]
            c = sum(1 for t in trs if t["solved_by_round"] is not None and t["solved_by_round"] <= round_idx)
            cs.append(c)
            if c > 0:
                solved_ids.append(r["id"])
            for t in trs:
                snap = t["history"][min(round_idx, len(t["history"]) - 1)]
                is_ok = t["solved_by_round"] is not None and t["solved_by_round"] <= round_idx
                subreasons["proved" if is_ok else snap["subreason"]] += 1
                if snap["finish_reason"] == "length":
                    trunc_cnt += 1
                if is_ok:
                    ok_lens.append(int(snap["num_tokens"]))
                else:
                    fail_lens.append(int(snap["num_tokens"]))

        return {
            "problems": n_probs,
            "solved_any": len(solved_ids),
            "pass@1": round(sum(pass_at_k(n_samples, c, 1) for c in cs) / n_probs, 4),
            "pass@4": round(sum(pass_at_k(n_samples, c, min(4, n_samples)) for c in cs) / n_probs, 4),
            "truncated_rate": round(trunc_cnt / max(1, n_probs * n_samples), 4),
            "taxonomy": dict(subreasons),
            "proved_len_p50_p90_max": [
                round(_pct(ok_lens, 0.5), 1),
                round(_pct(ok_lens, 0.9), 1),
                max(ok_lens) if ok_lens else 0,
            ],
            "failed_len_p50_p90_max": [
                round(_pct(fail_lens, 0.5), 1),
                round(_pct(fail_lens, 0.9), 1),
                max(fail_lens) if fail_lens else 0,
            ],
            "solved_ids": solved_ids,
        }

    return {
        "round": round_idx,
        "overall": _agg(rows),
        "by_book": {
            b: _agg([r for r in rows if r["book"] == b]) for b in sorted({r["book"] for r in rows})
        },
    }


def run_harness(
    *,
    input_jsonl: Path,
    out_dir: Path,
    model_path: str,
    model_label: str,
    n_samples: int,
    step1_max_tokens: int,
    step2_max_tokens: int,
    repair_rounds: int,
    temperature: float,
    mathlib_dir: str,
    lake_bin: str,
    lean_workers: int,
    lean_timeout: int,
    retriever_index: str | None = None,
    retriever_top_k: int = 15,
) -> dict[str, Any]:
    import torch

    is_blackwell = False
    if torch.cuda.is_available():
        major = int(torch.cuda.get_device_properties(0).major)
        if major >= 10:
            is_blackwell = True
            os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
            print(f"[Harness] Blackwell sm_{major}x detected -> forcing TRITON_ATTN", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    retriever: MathlibRetriever | None = None
    if retriever_index and retriever_top_k > 0 and Path(retriever_index).exists():
        t_ret = time.time()
        retriever = MathlibRetriever.build_or_load(Path(retriever_index))
        print(
            f"[Harness] Loaded MathlibRetriever ({retriever.n_docs} v4.9.0 declarations, top_k={retriever_top_k}) "
            f"in {time.time() - t_ret:.2f}s",
            flush=True,
        )

    max_model_len = max(16384, max(step1_max_tokens, step2_max_tokens) + 10240)
    # Leave comfortable CPU/GPU headroom so 4 Lean REPL workers run side-by-side cleanly during repair rounds
    llm_kwargs: dict[str, Any] = dict(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=max_model_len,
        trust_remote_code=True,
    )
    if is_blackwell:
        try:
            from vllm.config import AttentionConfig

            llm_kwargs["attention_config"] = AttentionConfig(backend="TRITON_ATTN")
        except Exception:
            pass

    print(
        f"[Harness] Loading single unified model `{model_label}` from {model_path} "
        f"(n={n_samples}, step1_tok={step1_max_tokens}, step2_tok={step2_max_tokens}, repair_rounds={repair_rounds})...",
        flush=True,
    )
    t_start = time.time()
    llm = LLM(**llm_kwargs)
    repl_pool: ReplPool | None = None

    try:
        # ==================== STEP 1: Natural-Language Mathematical Reasoning ====================
        print(f"[Harness Step 1] Generating {len(rows)} x {n_samples} Natural-Language Proofs...", flush=True)
        t1 = time.time()
        step1_prompts = [
            _render_thinking_chat(tokenizer, [{"role": "user", "content": TURN1_USER_TMPL.format(statement_zh=r["statement_zh"])}])
            for r in rows
        ]
        sp1 = SamplingParams(n=n_samples, temperature=temperature, top_p=0.95, max_tokens=step1_max_tokens)
        step1_outs = llm.generate(step1_prompts, sp1)

        trajectories: list[dict[str, Any]] = []
        step1_path = out_dir / "harness_step1_nl.jsonl"
        with step1_path.open("w", encoding="utf-8") as f1:
            for row, out in zip(rows, step1_outs):
                u1_msg = TURN1_USER_TMPL.format(statement_zh=row["statement_zh"])
                nl_records = []
                for s_idx, o in enumerate(out.outputs):
                    nl_clean, fin_think = _extract_nl_proof_from_step1(o.text)
                    tr_idx = len(trajectories)
                    trajectories.append(
                        {
                            "traj_idx": tr_idx,
                            "problem_id": row["id"],
                            "book": row["book"],
                            "chapter_id": row["chapter_id"],
                            "sample_idx": s_idx,
                            "statement_zh": row["statement_zh"],
                            "u1": u1_msg,
                            "nl_raw_tokens": len(o.token_ids),
                            "nl_finished_think": fin_think,
                            "nl_proof": nl_clean,
                            "lean_gt": row["lean_code"].strip(),
                            "solved_by_round": None,
                            "winning_proof": "",
                            "history": [],
                        }
                    )
                    nl_records.append(
                        {
                            "sample_idx": s_idx,
                            "num_tokens": len(o.token_ids),
                            "finished_think": fin_think,
                            "nl_proof": nl_clean,
                        }
                    )
                f1.write(json.dumps({"id": row["id"], "book": row["book"], "nl_samples": nl_records}, ensure_ascii=False) + "\n")
        fin_nl_rate = sum(1 for t in trajectories if t["nl_finished_think"]) / max(1, len(trajectories))
        print(
            f"[Harness Step 1] Done in {time.time() - t1:.1f}s | finished_think_rate={fin_nl_rate:.1%}",
            flush=True,
        )
        print("__HARNESS_STEP1_DONE__", flush=True)

        # ==================== STEP 2: Self-Translate NL Proof -> Lean 4 (Round 0) ====================
        print(
            f"[Harness Step 2] Translating {len(trajectories)} NL proofs into Lean 4 v4.9.0 "
            f"(retriever={'ON' if retriever else 'OFF'})...",
            flush=True,
        )
        t2 = time.time()
        step2_prompts = []
        for tr in trajectories:
            if retriever is not None:
                q_s2 = f"{tr['lean_gt']}\n{tr['statement_zh']}\n{tr['nl_proof'][:1200]}"
                hits_s2 = retriever.retrieve(q_s2, top_k=retriever_top_k)
                refs_s2 = format_retrieved_hits_bullets(hits_s2)
                tr["retrieved_r0"] = [h["full_name"] for h in hits_s2]
                u2_msg = TURN2_WITH_REFS_TMPL.format(lean_statement=tr["lean_gt"], retrieved_refs=refs_s2)
            else:
                u2_msg = TURN2_USER_TMPL.format(lean_statement=tr["lean_gt"])
            msgs = [
                {"role": "user", "content": tr["u1"]},
                {"role": "assistant", "content": tr["nl_proof"][:6000]},
                {"role": "user", "content": u2_msg},
            ]
            tr["u2"] = u2_msg
            rendered_s2 = _render_thinking_chat(tokenizer, msgs)
            tr["_latest_opened_think"] = rendered_s2.rstrip().endswith("<think>")
            step2_prompts.append(rendered_s2)

        sp2 = SamplingParams(n=1, temperature=temperature, top_p=0.95, max_tokens=step2_max_tokens)
        step2_outs = llm.generate(step2_prompts, sp2)
        print(f"[Harness Step 2] Round-0 Lean 4 translation finished in {time.time() - t2:.1f}s", flush=True)

        # ==================== STEP 3: Lean 4 Compiler Judgement & Self-Repair Loop ====================
        r0_cands = []
        for tr, out in zip(trajectories, step2_outs):
            o = out.outputs[0]
            tr["_latest_text"] = o.text
            tr["_latest_tokens"] = len(o.token_ids)
            tr["_latest_fin"] = str(o.finish_reason)
            r0_cands.append(
                {
                    "idx": tr["traj_idx"],
                    "text": o.text,
                    "ground_truth": tr["lean_gt"],
                    "prompt_opened_think": tr["_latest_opened_think"],
                }
            )

        print(f"[Harness Step 3] Verifying Round 0 ({len(r0_cands)} proofs) via persistent Lean 4 v4.9.0 REPL pool...", flush=True)
        repl_pool = _create_parallel_repl_pool(max(1, min(lean_workers, len(r0_cands))), mathlib_dir, lake_bin)
        r0_ver = _verify_batch_repl(
            r0_cands,
            mathlib_dir=mathlib_dir,
            lake_bin=lake_bin,
            n_workers=lean_workers,
            timeout=lean_timeout,
            repl_pool=repl_pool,
        )
        for tr, vr in zip(trajectories, r0_ver):
            tr["last_code_attempt"] = _format_last_code_attempt(
                tr["_latest_text"],
                prompt_opened_think=tr["_latest_opened_think"],
            )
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

        round_summaries = [_summarize_round(rows, trajectories, 0, n_samples)]
        print(
            f"[Harness Round 0] Solved {round_summaries[0]['overall']['solved_any']}/{len(rows)} "
            f"(Pass@4={round_summaries[0]['overall']['pass@4']:.2%})",
            flush=True,
        )

        # Iterative Compiler-Guided Self-Correction Rounds using the SAME Qwen3-Lean4 model
        for r_idx in range(1, repair_rounds + 1):
            unresolved = [tr for tr in trajectories if tr["solved_by_round"] is None]
            if not unresolved:
                round_summaries.append(_summarize_round(rows, trajectories, r_idx, n_samples))
                continue

            print(
                f"[Harness Round {r_idx}] Feeding Lean 4 diagnostics back to `{model_label}` "
                f"for {len(unresolved)} unresolved trajectories...",
                flush=True,
            )
            repair_prompts = []
            for tr in unresolved:
                err_snip = tr["last_err"][:1500]
                if retriever is not None:
                    q_rep = f"{err_snip}\n{tr['lean_gt']}\n{tr['statement_zh']}\n{tr['nl_proof'][:800]}"
                    hits_rep = retriever.retrieve(q_rep, top_k=retriever_top_k)
                    refs_rep = format_retrieved_hits_bullets(hits_rep)
                    u3_msg = TURN3_WITH_REFS_TMPL.format(compiler_error=err_snip, retrieved_refs=refs_rep)
                else:
                    u3_msg = TURN3_USER_TMPL.format(compiler_error=err_snip)
                msgs = [
                    {"role": "user", "content": tr["u1"]},
                    {"role": "assistant", "content": tr["nl_proof"][:4000]},
                    {"role": "user", "content": tr["u2"]},
                    {"role": "assistant", "content": tr["last_code_attempt"]},
                    {"role": "user", "content": u3_msg},
                ]
                rendered_rep = _render_thinking_chat(tokenizer, msgs)
                tr["_latest_opened_think"] = rendered_rep.rstrip().endswith("<think>")
                repair_prompts.append(rendered_rep)

            rep_outs = llm.generate(repair_prompts, sp2)
            rep_cands = []
            for tr, out in zip(unresolved, rep_outs):
                o = out.outputs[0]
                tr["_latest_text"] = o.text
                tr["_latest_tokens"] = len(o.token_ids)
                tr["_latest_fin"] = str(o.finish_reason)
                rep_cands.append(
                    {
                        "idx": tr["traj_idx"],
                        "text": o.text,
                        "ground_truth": tr["lean_gt"],
                        "prompt_opened_think": tr["_latest_opened_think"],
                    }
                )

            rep_ver = _verify_batch_repl(
                rep_cands,
                mathlib_dir=mathlib_dir,
                lake_bin=lake_bin,
                n_workers=lean_workers,
                timeout=lean_timeout,
                repl_pool=repl_pool,
            )
            for tr, vr in zip(unresolved, rep_ver):
                tr["last_code_attempt"] = _format_last_code_attempt(
                    tr["_latest_text"],
                    prompt_opened_think=tr["_latest_opened_think"],
                )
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

            r_sum = _summarize_round(rows, trajectories, r_idx, n_samples)
            round_summaries.append(r_sum)
            print(
                f"[Harness Round {r_idx}] Cumulative Solved {r_sum['overall']['solved_any']}/{len(rows)} "
                f"(Pass@4={r_sum['overall']['pass@4']:.2%})",
                flush=True,
            )

    finally:
        if repl_pool is not None:
            repl_pool.close()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save detailed trajectories & final summary
    traj_path = out_dir / "harness_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as ft:
        for tr in trajectories:
            clean_tr = {k: v for k, v in tr.items() if not k.startswith("_")}
            ft.write(json.dumps(clean_tr, ensure_ascii=False) + "\n")

    final_summary = {
        "model": model_label,
        "n_samples": n_samples,
        "step1_max_tokens": step1_max_tokens,
        "step2_max_tokens": step2_max_tokens,
        "repair_rounds": repair_rounds,
        "retriever_enabled": retriever is not None,
        "retriever_top_k": retriever_top_k if retriever is not None else 0,
        "step1_finished_think_rate": round(fin_nl_rate, 4),
        "total_seconds": round(time.time() - t_start, 1),
        "rounds": {f"round_{s['round']}": s for s in round_summaries},
        "final": round_summaries[-1],
    }
    (out_dir / "harness_summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== QWEN3-LEAN4 HARNESS SUMMARY ===", flush=True)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2), flush=True)
    return final_summary


def main() -> int:
    p = argparse.ArgumentParser(description="Run single-model Qwen3-Lean4 3-step harness evaluation.")
    p.add_argument("--input", required=True, help="datasets/splits/val.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-path", required=True, help="Merged Qwen3-Lean4 model directory or HF ID")
    p.add_argument("--model-label", default="Qwen3-8B-Lean4")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--step1-max-tokens", type=int, default=6144)
    p.add_argument("--step2-max-tokens", type=int, default=6144)
    p.add_argument("--repair-rounds", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--lean-workers", type=int, default=4)
    p.add_argument("--lean-timeout", type=int, default=45)
    p.add_argument("--retriever-index", default="", help="Optional Mathlib4 declarations.jsonl path for Top-K grounding")
    p.add_argument("--retriever-top-k", type=int, default=15)
    args = p.parse_args()

    run_harness(
        input_jsonl=Path(args.input),
        out_dir=Path(args.out_dir),
        model_path=args.model_path,
        model_label=args.model_label,
        n_samples=args.n_samples,
        step1_max_tokens=args.step1_max_tokens,
        step2_max_tokens=args.step2_max_tokens,
        repair_rounds=args.repair_rounds,
        temperature=args.temperature,
        mathlib_dir=args.mathlib_dir,
        lake_bin=args.lake_bin,
        lean_workers=args.lean_workers,
        lean_timeout=args.lean_timeout,
        retriever_index=args.retriever_index or None,
        retriever_top_k=args.retriever_top_k,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
