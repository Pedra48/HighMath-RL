#!/usr/bin/env python3
"""Controlled 3-Way Diagnostic Ablation (Experiments A / B / C) on Qwen3-8B (Thinking ON).

Runs all three conditions in a SINGLE vLLM load on one GPU, checkpointing each condition
immediately to disk, then verifies Conditions B & C against strict Lean 4 v4.9.0 + Mathlib4 REPL:

  - Exp A: Math problem only (statement_zh) -> Natural-language proof
  - Exp B: Math problem + Lean 4 statement -> Independent Lean 4 formal proof
  - Exp C: Math problem + Lean 4 statement + Textbook proof sketch -> Guided Lean 4 formal proof
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from eval.evaluate import _pct, classify_compile_error, pass_at_k  # noqa: E402
from lean.parser import bind_and_validate_proof, has_reasoning_trace  # noqa: E402
from lean.repl import PersistentLeanRepl  # noqa: E402

PROMPT_EXP_A = """请用严谨、完整的数学语言证明下面这道大学数学命题。要求写出每一步关键推导、引理依据与边界条件验证，不得跳步或仅写结论。

【题目】
{statement_zh}"""

PROMPT_EXP_B = """请为下面这道大学数学命题写出可在 Lean 4 (v4.9.0 + Mathlib4) 中完整编译通过的形式化证明。

【数学原题】
{statement_zh}

【待补全的 Lean 4 定理声明】
```lean4
{lean_code}
```

请先在思考过程中完整推演数学证明路径与对应的 Mathlib4 引理拆解，最后在一个 ```lean4 ... ``` 代码块中输出完整的 Lean 4 代码（保留原有 import / set_option / open 题头与完全一致的 theorem 签名，严禁使用 `sorry` 或 `admit`）。"""

PROMPT_EXP_C = """请根据教材给出的参考证明思路，将下面这道大学数学命题形式化为可在 Lean 4 (v4.9.0 + Mathlib4) 中完整编译通过的证明。

【数学原题】
{statement_zh}

【教材参考证明思路】
{proof_sketch_zh}

【待补全的 Lean 4 定理声明】
```lean4
{lean_code}
```

请结合上述教材证明思路规划对应的 Mathlib4 引理与 `have` 中间步骤拆解，最后在一个 ```lean4 ... ``` 代码块中输出完整的 Lean 4 代码（保留原有 import / set_option / open 题头与完全一致的 theorem 签名，严禁使用 `sorry` 或 `admit`）。"""


def format_thinking_prompt(tokenizer: Any, user_content: str) -> str:
    """Render chat prompt with Qwen3 native Thinking explicitly ENABLED."""
    msgs = [{"role": "user", "content": user_content}]
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_prompt_for_exp(exp: str, row: dict[str, Any]) -> str:
    stmt_zh = str(row.get("statement_zh", "")).strip()
    lean_code = str(row.get("lean_code", "")).strip()
    sketch_zh = str(row.get("proof_sketch_zh", "")).strip()
    if exp == "A":
        return PROMPT_EXP_A.format(statement_zh=stmt_zh)
    if exp == "B":
        return PROMPT_EXP_B.format(statement_zh=stmt_zh, lean_code=lean_code)
    if exp == "C":
        sketch_block = sketch_zh if sketch_zh else "（注：本题原书未附解答提示，请自行推导证明思路。）"
        return PROMPT_EXP_C.format(statement_zh=stmt_zh, proof_sketch_zh=sketch_block, lean_code=lean_code)
    raise ValueError(f"Unknown experiment code: {exp!r}")


def run_vllm_three_conditions(
    rows: list[dict[str, Any]],
    *,
    model_id: str,
    out_dir: Path,
    n_samples: int,
    max_tokens: int,
    temperature: float,
    chunk_size: int,
) -> dict[str, Path]:
    import torch

    is_blackwell = False
    if torch.cuda.is_available():
        major = int(torch.cuda.get_device_properties(0).major)
        if major >= 10:
            is_blackwell = True
            os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
            print(f"[ABC vLLM] Blackwell sm_{major}x detected -> forcing TRITON_ATTN", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    max_model_len = max_tokens + 2048

    llm_kwargs: dict[str, Any] = dict(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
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
        f"[ABC vLLM] Loading {model_id} ONCE for Exp A/B/C "
        f"(n={n_samples}, max_tokens={max_tokens}, temp={temperature}, thinking=ON)...",
        flush=True,
    )
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(n=n_samples, temperature=temperature, top_p=0.95, max_tokens=max_tokens)

    gen_paths: dict[str, Path] = {}
    try:
        for exp in ("A", "B", "C"):
            out_path = out_dir / f"exp_{exp.lower()}_generations.jsonl"
            gen_paths[exp] = out_path

            done_ids: set[str] = set()
            if out_path.exists():
                for ln in out_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        try:
                            rec = json.loads(ln)
                            if len(rec.get("samples", [])) == n_samples:
                                done_ids.add(rec["id"])
                        except Exception:
                            pass

            pending = [r for r in rows if r["id"] not in done_ids]
            print(
                f"[ABC vLLM] === Exp {exp} === total={len(rows)}, resumed={len(done_ids)}, pending={len(pending)}",
                flush=True,
            )
            t0 = time.time()
            with out_path.open("a", encoding="utf-8") as f:
                for start in range(0, len(pending), chunk_size):
                    chunk = pending[start : start + chunk_size]
                    prompts = [format_thinking_prompt(tokenizer, build_prompt_for_exp(exp, r)) for r in chunk]
                    outputs = llm.generate(prompts, sp)
                    for row, prompt_str, out in zip(chunk, prompts, outputs):
                        opened_think = prompt_str.rstrip().endswith("<think>")
                        samples = [
                            {
                                "text": o.text,
                                "num_tokens": len(o.token_ids),
                                "finish_reason": str(o.finish_reason),
                                "prompt_opened_think": opened_think,
                                "has_end_think": ("</think>" in o.text) if (opened_think or "<think>" in o.text) else True,
                                "has_cot": has_reasoning_trace(
                                    ("<think>\n" + o.text) if opened_think and not o.text.lstrip().startswith("<think>") else o.text
                                ),
                            }
                            for o in out.outputs
                        ]
                        rec = {
                            "exp": exp,
                            "id": row["id"],
                            "book": row["book"],
                            "chapter_id": row["chapter_id"],
                            "problem_num": row.get("problem_num", ""),
                            "statement_zh": row.get("statement_zh", ""),
                            "proof_sketch_zh": row.get("proof_sketch_zh", ""),
                            "has_sketch": bool(str(row.get("proof_sketch_zh", "")).strip()),
                            "lean_code": row["lean_code"],
                            "model_id": model_id,
                            "max_tokens": max_tokens,
                            "samples": samples,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    done_now = len(done_ids) + min(start + chunk_size, len(pending))
                    print(
                        f"[ABC vLLM] Exp {exp}: {done_now}/{len(rows)} problems saved ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
            print(f"__EXP_{exp}_GEN_DONE__", flush=True)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return gen_paths


def _verify_lean_shard(args: tuple[int, list[dict[str, Any]], str, str, int]) -> list[dict[str, Any]]:
    shard_id, items, mathlib_dir, lake_bin, timeout = args
    time.sleep(shard_id * 1.5)
    repl = PersistentLeanRepl(mathlib_dir, lake_bin, shard_id=shard_id)
    verified: list[dict[str, Any]] = []
    try:
        for idx, row in enumerate(items, start=1):
            gt = row["lean_code"]
            res_list: list[dict[str, Any]] = []
            for s in row["samples"]:
                txt = s["text"]
                ntok = int(s["num_tokens"])
                fin = s["finish_reason"]
                has_end_think = bool(s.get("has_end_think", "</think>" in txt))
                bound, reason = bind_and_validate_proof(txt, gt)
                if reason != "ok" or bound is None:
                    res_list.append(
                        {
                            "ok": False,
                            "reason": reason,
                            "subreason": reason,
                            "num_tokens": ntok,
                            "finish_reason": fin,
                            "has_end_think": has_end_think,
                            "err": "",
                            "proof_code": "",
                        }
                    )
                    continue
                ok, err = repl.check_statement(bound, allow_sorry=False, timeout=timeout)
                sub = "proved" if ok else classify_compile_error(err)
                res_list.append(
                    {
                        "ok": ok,
                        "reason": "proved" if ok else "compile_err",
                        "subreason": sub,
                        "num_tokens": ntok,
                        "finish_reason": fin,
                        "has_end_think": has_end_think,
                        "err": "" if ok else err[:350],
                        "proof_code": bound if ok else "",
                    }
                )
            verified.append({**{k: v for k, v in row.items() if k != "samples"}, "results": res_list})
            if idx % 3 == 0 or idx == len(items):
                print(f"[ABC Lean shard {shard_id}] {idx}/{len(items)} problems checked", flush=True)
    finally:
        repl.close()
    return verified


def summarize_lean_condition(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        n_probs = len(sub)
        n = len(sub[0]["results"])
        cs = [sum(1 for x in r["results"] if x["ok"]) for r in sub]
        reasons = Counter(x["reason"] for r in sub for x in r["results"])
        subreasons = Counter(x["subreason"] for r in sub for x in r["results"])
        trunc = sum(1 for r in sub for x in r["results"] if x["finish_reason"] == "length")
        finished_think = sum(1 for r in sub for x in r["results"] if x.get("has_end_think"))
        ok_lens = [x["num_tokens"] for r in sub for x in r["results"] if x["ok"]]
        fail_lens = [x["num_tokens"] for r in sub for x in r["results"] if not x["ok"]]
        return {
            "problems": n_probs,
            "solved_any": sum(1 for c in cs if c > 0),
            "pass@1": round(sum(pass_at_k(n, c, 1) for c in cs) / n_probs, 4),
            "pass@4": round(sum(pass_at_k(n, c, min(4, n)) for c in cs) / n_probs, 4),
            "truncated_rate": round(trunc / max(1, n_probs * n), 4),
            "finished_think_rate": round(finished_think / max(1, n_probs * n), 4),
            "reasons": dict(reasons),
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
            "solved_ids": [r["id"] for r in sub if any(x["ok"] for x in r["results"])],
        }

    return {
        "overall_45": _agg(records),
        "sketch_subset_43": _agg([r for r in records if r.get("has_sketch", True)]),
        "by_book": {
            b: _agg([r for r in records if r["book"] == b]) for b in sorted({r["book"] for r in records})
        },
    }


def verify_lean_conditions(
    out_dir: Path,
    *,
    mathlib_dir: str,
    lake_bin: str,
    lean_workers: int,
    lean_timeout: int,
) -> dict[str, Any]:
    cpu_cnt = os.cpu_count() or 8
    avail_gb = 32.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as mf:
            for ln in mf:
                if ln.startswith("MemAvailable:"):
                    avail_gb = int(ln.split()[1]) / (1024 * 1024)
                    break
    except Exception:
        pass
    n_workers = lean_workers or max(2, min(6, cpu_cnt, int(avail_gb // 6.5)))

    summaries: dict[str, Any] = {}
    for exp in ("B", "C"):
        gen_path = out_dir / f"exp_{exp.lower()}_generations.jsonl"
        records = [json.loads(ln) for ln in gen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eff_workers = min(n_workers, len(records))
        shards: list[list[dict[str, Any]]] = [[] for _ in range(eff_workers)]
        for i, rec in enumerate(records):
            shards[i % eff_workers].append(rec)

        print(f"[ABC Lean] Verifying Exp {exp} ({len(records)} problems) with {eff_workers} workers...", flush=True)
        t0 = time.time()
        verified: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(_verify_lean_shard, (sid, sh, mathlib_dir, lake_bin, lean_timeout))
                for sid, sh in enumerate(shards)
                if sh
            ]
            for fut in as_completed(futs):
                verified.extend(fut.result())

        by_id = {r["id"]: r for r in verified}
        ordered = [by_id[r["id"]] for r in records if r["id"] in by_id]
        ver_path = out_dir / f"exp_{exp.lower()}_verified.jsonl"
        with ver_path.open("w", encoding="utf-8") as f:
            for r in ordered:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        cond_sum = summarize_lean_condition(ordered)
        cond_sum["verify_seconds"] = round(time.time() - t0, 1)
        summaries[f"exp_{exp}"] = cond_sum
        print(f"[ABC Lean] Exp {exp} summary: solved={cond_sum['overall_45']['solved_any']}/45", flush=True)

    sum_path = out_dir / "lean_bc_summary.json"
    sum_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LEAN B vs C SUMMARY ===", flush=True)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)
    return summaries


def main() -> int:
    p = argparse.ArgumentParser(description="Run controlled Exp A / B / C ablation on Qwen3-8B (Thinking ON).")
    p.add_argument("--input", required=True, help="Path to datasets/splits/val.jsonl")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=12288)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--chunk-size", type=int, default=9)
    p.add_argument("--skip-gen", action="store_true")
    p.add_argument("--only-gen", action="store_true")
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--lean-workers", type=int, default=6)
    p.add_argument("--lean-timeout", type=int, default=45)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]

    if not args.skip_gen:
        run_vllm_three_conditions(
            rows,
            model_id=args.model,
            out_dir=out_dir,
            n_samples=args.n_samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            chunk_size=args.chunk_size,
        )
    if args.only_gen:
        return 0

    verify_lean_conditions(
        out_dir,
        mathlib_dir=args.mathlib_dir,
        lake_bin=args.lake_bin,
        lean_workers=args.lean_workers,
        lean_timeout=args.lean_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
