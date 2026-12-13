#!/usr/bin/env python3
"""Stage-4 Unified Lean 4 v4.9.0 Prover Evaluator (`datasets/splits/val.jsonl` & `datasets/cmc/`).

Upgrades over Phase-1 `eval_prover_colab.py`:
  1. Chunked vLLM generation (`--chunk-size 9`) appending + `fsync`ing `eval_generations.jsonl`
     after every chunk and resuming seamlessly from partial runs.
  2. Automatic Blackwell `sm_120` (`major >= 10`) `AttentionConfig(backend="TRITON_ATTN")` setup.
  3. Optional `--use-retriever --top-k 15` injecting verified `MathlibRetriever` `v4.9.0` signatures.
  4. Optional `--self-correct-rounds K` running K iterative rounds of Lean 4 REPL verification ->
     compiler diagnostic + retrieved declarations -> vLLM repair, reporting cumulative `Pass@1/4/8`
     across Round `0..K`.
  5. Fine-grained 11-bucket error taxonomy (`proved`, `no_code_block`, `banned_token`, `sig_mismatch`,
     plus 7 `compile_err` sub-buckets: `unknown_lemma`, `unsolved_goals`, `type_mismatch`,
     `invalid_field`, `tactic_failed`, `arith_tactic`, `timeout`) and P50/P90/Max token lengths.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any, Callable

from lean.parser import bind_and_validate_proof, extract_last_lean_block
from sft.dataset import apply_chat_preserving_cot
from sft.synthesize_cot import DEFAULT_RETRIEVER_INDEX, build_retriever_query, extract_error_identifiers

GOEDEL_PROVER_PROMPT = """Complete the following Lean 4 code:

```lean4
{formal_statement}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""

COMPILE_ERR_SUBBUCKETS: tuple[str, ...] = (
    "unknown_lemma",
    "unsolved_goals",
    "type_mismatch",
    "invalid_field",
    "tactic_failed",
    "arith_tactic",
    "timeout",
)

TAXONOMY_BUCKETS: tuple[str, ...] = (
    "proved",
    "no_code_block",
    "banned_token",
    "sig_mismatch",
) + COMPILE_ERR_SUBBUCKETS


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator `1 - C(n - c, k) / C(n, k)` (Chen et al., 2021)."""
    if n <= 0 or c <= 0 or k <= 0:
        return 0.0
    eff_k = min(k, n)
    if n - c < eff_k:
        return 1.0
    return 1.0 - math.comb(n - c, eff_k) / math.comb(n, eff_k)


def _pct(vals: list[int], q: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, max(0, int(round((len(sv) - 1) * q))))
    return float(sv[idx])


def classify_compile_error(err: str) -> str:
    """Classify a Lean 4 `v4.9.0` compiler error into one of the 7 fine-grained diagnostic sub-buckets."""
    e = (err or "").lower()
    if not e:
        return "tactic_failed"
    if "timeout" in e or "maxheartbeats" in e or "deterministic timeout" in e:
        return "timeout"
    if (
        "unknown identifier" in e
        or "unknown constant" in e
        or "unknown namespace" in e
        or "unknown tactic" in e
    ):
        return "unknown_lemma"
    if "invalid field" in e or "invalid projection" in e:
        return "invalid_field"
    if any(
        kw in e
        for kw in (
            "linarith",
            "nlinarith",
            "omega",
            "positivity",
            "polyrith",
            "norm_num",
            "ring_nf",
            "tactic 'ring'",
            "field_simp",
        )
    ):
        return "arith_tactic"
    if "type mismatch" in e or "function expected" in e or "failed to synthesize" in e:
        return "type_mismatch"
    if any(
        kw in e
        for kw in (
            "tactic '",
            "made no progress",
            "failed to unify",
            "rewrite",
            "no goals to be solved",
            "rcases",
            "induction",
        )
    ):
        return "tactic_failed"
    if "unsolved goals" in e or "contains sorry" in e:
        return "unsolved_goals"
    return "tactic_failed"


def classify_result_bucket(reason: str, err: str = "") -> str:
    """Map a sample verification outcome (`reason`, `err`) into the 11-bucket error taxonomy."""
    if reason in ("proved", "no_code_block", "banned_token", "sig_mismatch"):
        return reason
    return classify_compile_error(err)


def build_eval_prompt(row: dict[str, Any], retrieved_context: str = "") -> str:
    """Build Round-0 evaluation prompt, optionally augmented with `MathlibRetriever` signatures."""
    base = GOEDEL_PROVER_PROMPT.format(formal_statement=str(row["lean_code"]).strip())
    if retrieved_context.strip():
        return (
            f"{base}\n\n"
            "Verified Mathlib4 (v4.9.0) declarations from the active library (use exact names if relevant):\n"
            f"{retrieved_context.strip()}"
        )
    return base


def build_eval_repair_prompt(
    row: dict[str, Any],
    *,
    previous_text: str,
    failure_reason: str,
    compiler_error: str,
    retrieved_context: str = "",
) -> str:
    """Build Round-`r` compiler-guided self-correction prompt for a failed evaluation trajectory."""
    stmt = str(row["lean_code"]).strip()
    prev_code = extract_last_lean_block(previous_text) or previous_text[-3500:]

    if failure_reason == "compile_err":
        diag = f"Lean 4 v4.9.0 compiler error:\n```\n{compiler_error.strip()[:1500]}\n```"
    elif failure_reason == "sig_mismatch":
        diag = (
            "Verification error: theorem name or signature did not match the target formal statement. "
            "You MUST preserve the exact `theorem ...` declaration from the prompt."
        )
    elif failure_reason == "banned_token":
        diag = (
            "Verification error: the proof contained a forbidden placeholder (`sorry`, `admit`, or `axiom`). "
            "Provide a complete formal proof closing all subgoals."
        )
    else:
        diag = (
            "Verification error: previous output was truncated before emitting a complete ```lean4 ... ``` "
            "proof block. Keep your proof plan concise and focused, then emit the complete Lean 4 proof block."
        )

    parts = [
        "Your previous Lean 4 (Mathlib4 v4.9.0) proof attempt failed verification. "
        "Analyze the diagnostic feedback below, briefly outline the corrected proof plan, "
        "and output a complete repaired ```lean4 code block without `sorry`.",
        f"Target Formal Statement:\n```lean4\n{stmt}\n```",
    ]
    if prev_code.strip():
        parts.append(f"Previous Attempt:\n```lean4\n{prev_code.strip()}\n```")
    parts.append(diag)
    if retrieved_context.strip():
        parts.append(
            "Verified Mathlib4 (v4.9.0) Declarations:\n"
            f"{retrieved_context.strip()}"
        )
    return "\n\n".join(parts)


def detect_and_configure_blackwell_vllm(
    llm_kwargs: dict[str, Any],
    *,
    torch_mod: Any = None,
    attention_config_cls: Any = None,
) -> bool:
    """Auto-detect NVIDIA Blackwell (`sm_100`/`sm_120`, `major >= 10`) and configure `TRITON_ATTN`."""
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            return False

    if not torch_mod.cuda.is_available():
        return False

    major = int(torch_mod.cuda.get_device_properties(0).major)
    if major < 10:
        return False

    os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
    print(f"[Eval vLLM] Blackwell sm_{major}x detected -> forcing TRITON_ATTN", flush=True)

    if attention_config_cls is None:
        try:
            from vllm.config import AttentionConfig as attention_config_cls
        except Exception:
            attention_config_cls = None

    if attention_config_cls is not None:
        try:
            llm_kwargs["attention_config"] = attention_config_cls(backend="TRITON_ATTN")
        except Exception:
            pass
    return True


def _auto_vllm_profile() -> tuple[int, int, float, bool]:
    """Return `(max_model_len, max_tokens, gpu_mem, enforce_eager)` tuned to detected GPU VRAM."""
    try:
        import torch

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb >= 70.0:
                return (16384, 12288, 0.90, False)
            if vram_gb >= 35.0:
                return (14336, 12288, 0.90, False)
            return (9216, 8192, 0.92, True)
    except Exception:
        pass
    return (12288, 10240, 0.90, False)


def load_partial_generations(
    gen_path: Path,
    expected_n_samples: int,
    *,
    id_field: str = "id",
) -> dict[str, dict[str, Any]]:
    """Load completed generation records from `gen_path`, cleaning up any truncated crash tail."""
    gen_path = Path(gen_path)
    if not gen_path.exists():
        return {}

    raw_lines = gen_path.read_text(encoding="utf-8").splitlines()
    valid_lines: list[str] = []
    completed: dict[str, dict[str, Any]] = {}
    had_corrupt_line = False

    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            had_corrupt_line = True
            continue
        samples = rec.get("samples")
        key = str(rec.get(id_field, ""))
        if key and isinstance(samples, list) and len(samples) >= expected_n_samples:
            completed[key] = rec
            valid_lines.append(json.dumps(rec, ensure_ascii=False))
        else:
            had_corrupt_line = True

    if had_corrupt_line:
        gen_path.write_text(
            ("\n".join(valid_lines) + "\n") if valid_lines else "",
            encoding="utf-8",
        )
    return completed


def _make_vllm_batch_generator(
    *,
    model_id: str,
    max_tokens: int,
    max_model_len: int,
    gpu_mem: float,
    enforce_eager: bool,
    temperature: float,
) -> tuple[Callable[[list[str], int], list[list[dict[str, Any]]]], Callable[[], None]]:
    """Create a `(generate_fn, close_fn)` pair backed by `vllm.LLM`."""
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "gpu_memory_utilization": gpu_mem,
        "max_model_len": max_model_len,
        "enforce_eager": enforce_eager,
        "trust_remote_code": True,
    }
    detect_and_configure_blackwell_vllm(llm_kwargs, torch_mod=torch)
    print(
        f"[Eval vLLM] Loading {model_id} (max_tokens={max_tokens}, "
        f"max_model_len={max_model_len}, eager={enforce_eager})...",
        flush=True,
    )
    llm = LLM(**llm_kwargs)

    def _generate(user_prompts: list[str], n_samples: int) -> list[list[dict[str, Any]]]:
        chat_prompts = [
            apply_chat_preserving_cot(
                tokenizer,
                [{"role": "user", "content": up}],
                add_generation_prompt=True,
            )
            for up in user_prompts
        ]
        sp = SamplingParams(
            n=n_samples,
            temperature=temperature,
            top_p=0.95,
            max_tokens=max_tokens,
        )
        outputs = llm.generate(chat_prompts, sp)
        batch_samples: list[list[dict[str, Any]]] = []
        for out in outputs:
            batch_samples.append(
                [
                    {
                        "text": o.text,
                        "num_tokens": len(o.token_ids),
                        "finish_reason": str(o.finish_reason),
                    }
                    for o in out.outputs
                ]
            )
        return batch_samples

    def _close() -> None:
        nonlocal llm
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _generate, _close


def run_chunked_generation(
    rows: list[dict[str, Any]],
    *,
    model_id: str,
    n_samples: int,
    max_tokens: int,
    max_model_len: int,
    gpu_mem: float = 0.90,
    enforce_eager: bool = False,
    temperature: float = 0.6,
    out_gen_path: Path,
    chunk_size: int = 9,
    retriever: Any | None = None,
    top_k: int = 15,
    generator_fn: Callable[[list[str], int], list[list[dict[str, Any]]]] | None = None,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Generate `n_samples` per problem in chunks of `chunk_size`, flushing + resuming cleanly."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    out_gen_path = Path(out_gen_path)
    out_gen_path.parent.mkdir(parents=True, exist_ok=True)

    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_gen_path.exists():
        completed_by_id = load_partial_generations(out_gen_path, expected_n_samples=n_samples)
    elif out_gen_path.exists():
        out_gen_path.write_text("", encoding="utf-8")

    pending_rows = [r for r in rows if str(r["id"]) not in completed_by_id]
    if not pending_rows:
        print(
            f"[Eval vLLM] Resume found all {len(rows)}/{len(rows)} problems in {out_gen_path}; skipping generation.",
            flush=True,
        )
        return [completed_by_id[str(r["id"])] for r in rows]

    if completed_by_id:
        print(
            f"[Eval vLLM] Resuming generation: {len(completed_by_id)}/{len(rows)} cached, "
            f"{len(pending_rows)} pending (chunk_size={chunk_size}).",
            flush=True,
        )

    close_fn: Callable[[], None] | None = None
    active_gen = generator_fn
    if active_gen is None:
        active_gen, close_fn = _make_vllm_batch_generator(
            model_id=model_id,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_mem=gpu_mem,
            enforce_eager=enforce_eager,
            temperature=temperature,
        )

    t0 = time.time()
    total_chunks = math.ceil(len(pending_rows) / chunk_size)
    try:
        for c_idx, start in enumerate(range(0, len(pending_rows), chunk_size), start=1):
            chunk_rows = pending_rows[start : start + chunk_size]
            chunk_prompts: list[str] = []
            chunk_lemmas: list[list[str]] = []

            for row in chunk_rows:
                if retriever is not None and top_k > 0:
                    hits = retriever.retrieve(build_retriever_query(row), top_k=top_k)
                    ctx = retriever.format_for_prompt(hits)
                    lemmas = [str(h.get("full_name", "")) for h in hits if h.get("full_name")]
                else:
                    ctx = ""
                    lemmas = []
                chunk_prompts.append(build_eval_prompt(row, retrieved_context=ctx))
                chunk_lemmas.append(lemmas)

            chunk_outputs = active_gen(chunk_prompts, n_samples)
            with out_gen_path.open("a", encoding="utf-8") as f:
                for row, samples, lemmas in zip(chunk_rows, chunk_outputs, chunk_lemmas):
                    rec = {
                        "id": row["id"],
                        "book": row.get("book", "cmc"),
                        "chapter_id": row.get("chapter_id", "unknown"),
                        "problem_num": row.get("problem_num", ""),
                        "statement_zh": row.get("statement_zh", ""),
                        "lean_code": row["lean_code"],
                        "model_id": model_id,
                        "max_tokens": max_tokens,
                        "retrieved_lemmas": lemmas,
                        "samples": samples,
                    }
                    completed_by_id[str(row["id"])] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

            print(
                f"[Eval vLLM] Flushed chunk {c_idx}/{total_chunks} "
                f"({len(completed_by_id)}/{len(rows)} problems total, {time.time() - t0:.1f}s)",
                flush=True,
            )
    finally:
        if close_fn is not None:
            close_fn()

    return [completed_by_id[str(r["id"])] for r in rows if str(r["id"]) in completed_by_id]


def verify_single_sample(
    sample: dict[str, Any],
    ground_truth: str,
    repl: Any,
    *,
    timeout: int = 45,
) -> dict[str, Any]:
    """Verify one generated trajectory via `lean.parser.bind_and_validate_proof` + `repl`."""
    text = str(sample.get("text", ""))
    ntok = int(sample.get("num_tokens", 0))
    fin = str(sample.get("finish_reason", "stop"))

    bound_code, parse_reason = bind_and_validate_proof(text, ground_truth)
    if parse_reason != "ok" or bound_code is None:
        return {
            "ok": False,
            "reason": parse_reason,
            "error_bucket": classify_result_bucket(parse_reason),
            "num_tokens": ntok,
            "finish_reason": fin,
            "err": "",
            "proof_code": "",
        }

    ok, err = repl.check_statement(bound_code, allow_sorry=False, timeout=timeout)
    reason = "proved" if ok else "compile_err"
    bucket = classify_result_bucket(reason, err)
    return {
        "ok": bool(ok),
        "reason": reason,
        "error_bucket": bucket,
        "num_tokens": ntok,
        "finish_reason": fin,
        "err": "" if ok else str(err)[:500],
        "proof_code": bound_code if ok else "",
    }


def _verify_shard_worker(args: tuple[int, list[dict[str, Any]], str, str, int]) -> list[dict[str, Any]]:
    from lean.repl import PersistentLeanRepl

    shard_id, items, mathlib_dir, lake_bin, timeout = args
    if shard_id > 0:
        time.sleep(shard_id * 1.2)
    repl = PersistentLeanRepl(mathlib_dir, lake_bin, shard_id=shard_id)
    results: list[dict[str, Any]] = []
    try:
        for idx, row in enumerate(items, start=1):
            gt = str(row["lean_code"])
            sample_res = [
                verify_single_sample(s, gt, repl, timeout=timeout)
                for s in row["samples"]
            ]
            results.append({**{k: v for k, v in row.items() if k != "samples"}, "results": sample_res})
            if idx % 3 == 0 or idx == len(items):
                print(f"[Eval REPL shard {shard_id}] {idx}/{len(items)} items checked", flush=True)
    finally:
        repl.close()
    return results


def _verify_records_batch(
    records: list[dict[str, Any]],
    *,
    repl: Any | None = None,
    mathlib_dir: str = "/content/lean49_env/project",
    lake_bin: str = "lake",
    lean_workers: int = 0,
    lean_timeout: int = 45,
) -> list[dict[str, Any]]:
    """Verify a list of `{id, lean_code, samples}` records either via injected `repl` or parallel shards."""
    if not records:
        return []

    if repl is not None:
        verified_local: list[dict[str, Any]] = []
        for row in records:
            gt = str(row["lean_code"])
            s_res = [verify_single_sample(s, gt, repl, timeout=lean_timeout) for s in row["samples"]]
            verified_local.append({**{k: v for k, v in row.items() if k != "samples"}, "results": s_res})
        return verified_local

    cpu_cnt = os.cpu_count() or 4
    avail_gb = 32.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as mf:
            for ln in mf:
                if ln.startswith("MemAvailable:"):
                    avail_gb = int(ln.split()[1]) / (1024 * 1024)
                    break
    except Exception:
        pass

    n_workers = lean_workers or max(1, min(8, cpu_cnt, int(max(1.0, avail_gb // 6.5))))
    n_workers = min(n_workers, len(records))
    if n_workers <= 1:
        return _verify_shard_worker((0, records, mathlib_dir, lake_bin, lean_timeout))

    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, r in enumerate(records):
        shards[i % n_workers].append(r)

    print(
        f"[Eval REPL] Verifying {len(records)} records across {n_workers} workers (MemAvail={avail_gb:.1f}GB)...",
        flush=True,
    )
    verified: list[dict[str, Any]] = []
    # Use spawn context so a previously initialized GPU driver in parent process never deadlocks on fork
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        futs = [
            pool.submit(_verify_shard_worker, (sid, sh, mathlib_dir, lake_bin, lean_timeout))
            for sid, sh in enumerate(shards)
            if sh
        ]
        for fut in as_completed(futs):
            verified.extend(fut.result())

    by_id = {str(r["id"]): r for r in verified}
    return [by_id[str(r["id"])] for r in records if str(r["id"]) in by_id]


def summarize_verified_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Pass@1/4/8, 11-bucket error taxonomy, and P50/P90/Max token lengths."""
    if not records:
        return {}

    n_probs = len(records)
    cs: list[int] = []
    ns: list[int] = []
    reasons: Counter[str] = Counter()
    compile_subbuckets: Counter[str] = Counter()
    taxonomy: Counter[str] = Counter()
    trunc_cnt = 0
    total_samples = 0
    ok_lens: list[int] = []
    fail_lens: list[int] = []
    all_lens: list[int] = []

    for r in records:
        res_list = r.get("results", [])
        n_i = len(res_list)
        c_i = sum(1 for x in res_list if x.get("ok"))
        ns.append(n_i)
        cs.append(c_i)
        for x in res_list:
            total_samples += 1
            reason = str(x.get("reason", "compile_err"))
            err = str(x.get("err", ""))
            bucket = str(x.get("error_bucket") or classify_result_bucket(reason, err))
            reasons[reason] += 1
            taxonomy[bucket] += 1
            if reason == "compile_err":
                compile_subbuckets[bucket] += 1
            if str(x.get("finish_reason", "")) == "length":
                trunc_cnt += 1
            ntok = int(x.get("num_tokens", 0))
            all_lens.append(ntok)
            if x.get("ok"):
                ok_lens.append(ntok)
            else:
                fail_lens.append(ntok)

    p1 = sum(pass_at_k(n_i, c_i, 1) for n_i, c_i in zip(ns, cs)) / n_probs
    p4 = sum(pass_at_k(n_i, c_i, min(4, n_i)) for n_i, c_i in zip(ns, cs)) / n_probs
    p8 = sum(pass_at_k(n_i, c_i, min(8, n_i)) for n_i, c_i in zip(ns, cs)) / n_probs

    return {
        "problems": n_probs,
        "total_samples": total_samples,
        "solved_any": sum(1 for c_i in cs if c_i > 0),
        "pass@1": round(p1, 4),
        "pass@4": round(p4, 4),
        "pass@8": round(p8, 4),
        "truncated_rate": round(trunc_cnt / max(1, total_samples), 4),
        "reasons": dict(reasons),
        "compile_err_subbuckets": {
            b: compile_subbuckets[b] for b in COMPILE_ERR_SUBBUCKETS if compile_subbuckets[b] > 0
        },
        "error_taxonomy": {b: taxonomy[b] for b in TAXONOMY_BUCKETS if taxonomy[b] > 0},
        "all_len_p50_p90_max": [
            round(_pct(all_lens, 0.5), 1),
            round(_pct(all_lens, 0.9), 1),
            max(all_lens) if all_lens else 0,
        ],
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
    }


def _run_repair_round_generation(
    failed_slots: list[dict[str, Any]],
    *,
    model_id: str,
    max_tokens: int,
    max_model_len: int,
    gpu_mem: float,
    enforce_eager: bool,
    temperature: float,
    out_repair_path: Path,
    chunk_size: int,
    generator_fn: Callable[[list[str], int], list[list[dict[str, Any]]]] | None = None,
    resume: bool = True,
) -> dict[str, dict[str, Any]]:
    """Generate 1 self-correction repair per failed trajectory slot in chunks with crash-safe resume."""
    cached = (
        load_partial_generations(out_repair_path, expected_n_samples=1, id_field="slot_id")
        if (resume and out_repair_path.exists())
        else {}
    )
    if not resume and out_repair_path.exists():
        out_repair_path.write_text("", encoding="utf-8")

    pending = [s for s in failed_slots if s["slot_id"] not in cached]
    if not pending:
        return cached

    close_fn: Callable[[], None] | None = None
    active_gen = generator_fn
    if active_gen is None:
        active_gen, close_fn = _make_vllm_batch_generator(
            model_id=model_id,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            gpu_mem=gpu_mem,
            enforce_eager=enforce_eager,
            temperature=temperature,
        )

    eff_chunk = max(1, chunk_size)
    out_repair_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for start in range(0, len(pending), eff_chunk):
            chunk = pending[start : start + eff_chunk]
            prompts = [item["prompt"] for item in chunk]
            outputs = active_gen(prompts, 1)
            with out_repair_path.open("a", encoding="utf-8") as f:
                for item, samples in zip(chunk, outputs):
                    rec = {
                        "slot_id": item["slot_id"],
                        "problem_id": item["problem_id"],
                        "sample_idx": item["sample_idx"],
                        "samples": samples,
                    }
                    cached[item["slot_id"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
    finally:
        if close_fn is not None:
            close_fn()

    return cached


def run_evaluation(
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    model_id: str = "Goedel-LM/Goedel-Prover-V2-8B",
    n_samples: int = 8,
    temperature: float = 0.6,
    max_tokens: int = 0,
    max_model_len: int = 0,
    chunk_size: int = 9,
    use_retriever: bool = False,
    retriever: Any | None = None,
    retriever_index: Path = DEFAULT_RETRIEVER_INDEX,
    top_k: int = 15,
    self_correct_rounds: int = 0,
    only_gen: bool = False,
    skip_gen: bool = False,
    resume: bool = True,
    repl: Any | None = None,
    generator_fn: Callable[[list[str], int], list[list[dict[str, Any]]]] | None = None,
    mathlib_dir: str = "/content/lean49_env/project",
    lake_bin: str = "lake",
    lean_workers: int = 0,
    lean_timeout: int = 45,
) -> dict[str, Any]:
    """Run unified Stage-4 evaluation (Round 0 + optional K rounds of compiler-guided self-correction)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_path = out_dir / "eval_generations.jsonl"

    auto_mml, auto_mt, auto_gm, auto_eager = _auto_vllm_profile()
    eff_max_tokens = max_tokens or auto_mt
    eff_max_model_len = max_model_len or auto_mml

    active_retriever = retriever
    if active_retriever is None and use_retriever:
        from lean.retriever import MathlibRetriever

        idx_path = Path(retriever_index)
        if idx_path.exists():
            active_retriever = MathlibRetriever.build_or_load(idx_path)
        else:
            print(f"[Eval] Warning: retriever index missing at {idx_path}; running without retriever.", flush=True)

    # --- Round 0 Generation ---
    if skip_gen and gen_path.exists():
        records = [
            json.loads(line)
            for line in gen_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        records = run_chunked_generation(
            rows,
            model_id=model_id,
            n_samples=n_samples,
            max_tokens=eff_max_tokens,
            max_model_len=eff_max_model_len,
            gpu_mem=auto_gm,
            enforce_eager=auto_eager,
            temperature=temperature,
            out_gen_path=gen_path,
            chunk_size=chunk_size,
            retriever=active_retriever,
            top_k=top_k,
            generator_fn=generator_fn,
            resume=resume,
        )
        if only_gen:
            return {"status": "generation_only", "problems": len(records), "gen_path": str(gen_path)}

    row_by_id = {str(r["id"]): r for r in rows} if rows else {str(r["id"]): r for r in records}

    # --- Round 0 Verification ---
    t_verify_start = time.time()
    r0_verified = _verify_records_batch(
        records,
        repl=repl,
        mathlib_dir=mathlib_dir,
        lake_bin=lake_bin,
        lean_workers=lean_workers,
        lean_timeout=lean_timeout,
    )

    # Build mutable cumulative trajectory state per problem
    state_records: list[dict[str, Any]] = []
    for gen_rec, ver_rec in zip(records, r0_verified):
        slot_states: list[dict[str, Any]] = []
        for s_idx, (s_gen, s_ver) in enumerate(zip(gen_rec["samples"], ver_rec["results"])):
            ok = bool(s_ver["ok"])
            slot_states.append(
                {
                    "sample_idx": s_idx,
                    "ok": ok,
                    "solved_round": 0 if ok else -1,
                    "reason": s_ver["reason"],
                    "error_bucket": s_ver["error_bucket"],
                    "num_tokens": int(s_ver["num_tokens"]),
                    "cumulative_tokens": int(s_ver["num_tokens"]),
                    "finish_reason": s_ver["finish_reason"],
                    "err": s_ver["err"],
                    "proof_code": s_ver.get("proof_code", ""),
                    "latest_text": str(s_gen.get("text", "")),
                }
            )
        state_records.append(
            {
                **{k: v for k, v in ver_rec.items() if k != "results"},
                "results": slot_states,
            }
        )

    def _snapshot_state() -> list[dict[str, Any]]:
        snap: list[dict[str, Any]] = []
        for rec in state_records:
            clean_res = [
                {k: v for k, v in sl.items() if k != "latest_text"}
                for sl in rec["results"]
            ]
            snap.append({**rec, "results": clean_res})
        return snap

    cumulative_by_round: dict[str, dict[str, Any]] = {
        "round_0": summarize_verified_records(_snapshot_state()),
    }

    # --- Optional Rounds 1..K: Compiler-Guided Self-Correction ---
    for r_idx in range(1, max(0, int(self_correct_rounds)) + 1):
        failed_slots: list[dict[str, Any]] = []
        for p_pos, rec in enumerate(state_records):
            pid = str(rec["id"])
            prob_row = row_by_id.get(pid, rec)
            for sl in rec["results"]:
                if sl["ok"]:
                    continue
                s_idx = int(sl["sample_idx"])
                slot_id = f"{pid}__s{s_idx}__r{r_idx}"
                ctx = ""
                if active_retriever is not None and top_k > 0:
                    q = build_retriever_query(prob_row, compiler_error=str(sl["err"]))
                    hits = active_retriever.retrieve(q, top_k=top_k)
                    ctx = active_retriever.format_for_prompt(hits)
                prompt = build_eval_repair_prompt(
                    prob_row,
                    previous_text=sl["latest_text"],
                    failure_reason=str(sl["reason"]),
                    compiler_error=str(sl["err"]),
                    retrieved_context=ctx,
                )
                failed_slots.append(
                    {
                        "slot_id": slot_id,
                        "problem_pos": p_pos,
                        "problem_id": pid,
                        "sample_idx": s_idx,
                        "lean_code": rec["lean_code"],
                        "prompt": prompt,
                    }
                )

        if not failed_slots:
            cumulative_by_round[f"round_{r_idx}"] = summarize_verified_records(_snapshot_state())
            continue

        repair_gen_path = out_dir / f"eval_repairs_round{r_idx}.jsonl"
        repair_map = _run_repair_round_generation(
            failed_slots,
            model_id=model_id,
            max_tokens=eff_max_tokens,
            max_model_len=eff_max_model_len,
            gpu_mem=auto_gm,
            enforce_eager=auto_eager,
            temperature=temperature,
            out_repair_path=repair_gen_path,
            chunk_size=chunk_size * max(1, n_samples),
            generator_fn=generator_fn,
            resume=resume,
        )

        # Group generated repairs by problem so shard workers verify efficiently
        grouped_by_pos: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for item in failed_slots:
            rep_rec = repair_map.get(item["slot_id"])
            if not rep_rec or not rep_rec.get("samples"):
                continue
            grouped_by_pos.setdefault(int(item["problem_pos"]), []).append(
                (int(item["sample_idx"]), rep_rec["samples"][0])
            )

        verify_batch_inputs: list[dict[str, Any]] = []
        pos_and_indices: list[tuple[int, list[int], list[str]]] = []
        for p_pos, indexed_samples in sorted(grouped_by_pos.items()):
            rec = state_records[p_pos]
            s_indices = [idx for idx, _ in indexed_samples]
            s_objs = [s_obj for _, s_obj in indexed_samples]
            s_texts = [str(s_obj.get("text", "")) for s_obj in s_objs]
            verify_batch_inputs.append(
                {
                    "id": f"{rec['id']}__r{r_idx}",
                    "lean_code": rec["lean_code"],
                    "samples": s_objs,
                }
            )
            pos_and_indices.append((p_pos, s_indices, s_texts))

        verified_repairs = _verify_records_batch(
            verify_batch_inputs,
            repl=repl,
            mathlib_dir=mathlib_dir,
            lake_bin=lake_bin,
            lean_workers=lean_workers,
            lean_timeout=lean_timeout,
        )

        for (p_pos, s_indices, s_texts), ver_out in zip(pos_and_indices, verified_repairs):
            slots = state_records[p_pos]["results"]
            for s_idx, rep_text, new_res in zip(s_indices, s_texts, ver_out["results"]):
                sl = slots[s_idx]
                sl["cumulative_tokens"] += int(new_res["num_tokens"])
                sl["num_tokens"] = int(new_res["num_tokens"])
                sl["finish_reason"] = new_res["finish_reason"]
                sl["latest_text"] = rep_text
                if new_res["ok"]:
                    sl["ok"] = True
                    sl["solved_round"] = r_idx
                    sl["reason"] = "proved"
                    sl["error_bucket"] = "proved"
                    sl["err"] = ""
                    sl["proof_code"] = new_res.get("proof_code", "")
                else:
                    sl["reason"] = new_res["reason"]
                    sl["error_bucket"] = new_res["error_bucket"]
                    sl["err"] = new_res["err"]

        cumulative_by_round[f"round_{r_idx}"] = summarize_verified_records(_snapshot_state())

    final_ordered = _snapshot_state()
    res_path = out_dir / "eval_verified.jsonl"
    with res_path.open("w", encoding="utf-8") as f:
        for rec in final_ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    books = sorted({str(r.get("book", "cmc")) for r in final_ordered})
    by_book = {
        b: summarize_verified_records([r for r in final_ordered if str(r.get("book", "cmc")) == b])
        for b in books
    }
    by_ch: dict[str, dict[str, int]] = {}
    for ch in sorted({str(r.get("chapter_id", "unknown")) for r in final_ordered}):
        sub = [r for r in final_ordered if str(r.get("chapter_id", "unknown")) == ch]
        solved = sum(1 for r in sub if any(x["ok"] for x in r["results"]))
        by_ch[ch] = {"solved": solved, "total": len(sub)}

    summary: dict[str, Any] = {
        "model": model_id,
        "n_samples": n_samples,
        "max_tokens": final_ordered[0].get("max_tokens", eff_max_tokens) if final_ordered else eff_max_tokens,
        "chunk_size": chunk_size,
        "use_retriever": active_retriever is not None,
        "top_k": top_k if active_retriever is not None else 0,
        "self_correct_rounds": int(self_correct_rounds),
        "verify_seconds": round(time.time() - t_verify_start, 1),
        "overall": summarize_verified_records(final_ordered),
        "cumulative_by_round": cumulative_by_round,
        "by_book": by_book,
        "by_chapter": by_ch,
        "solved_ids": [str(r["id"]) for r in final_ordered if any(x["ok"] for x in r["results"])],
    }
    sum_path = out_dir / "eval_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _load_yaml_defaults(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Unified Lean 4 v4.9.0 evaluator with chunked resume, MathlibRetriever, and self-correction."
    )
    p.add_argument("--config", default=None, help="Optional configs/eval.yaml path")
    p.add_argument("--input", default=None, help="Evaluation JSONL (e.g. datasets/splits/val.jsonl or datasets/cmc/*.jsonl)")
    p.add_argument("--out-dir", default=None, help="Output directory for generations, verified results, and summary")
    p.add_argument("--model", default=None, help="Prover model ID or merged path")
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--n-samples", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=0)
    p.add_argument("--chunk-size", type=int, default=None, help="Chunk size for incremental flushed vLLM generation")
    p.add_argument("--use-retriever", action="store_true", default=None)
    p.add_argument("--no-retriever", dest="use_retriever", action="store_false")
    p.add_argument("--retriever-index", default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--self-correct-rounds", type=int, default=None)
    p.add_argument("--only-gen", action="store_true")
    p.add_argument("--skip-gen", action="store_true")
    p.add_argument("--overwrite-gen", action="store_true", help="Do not resume from existing eval_generations.jsonl")
    p.add_argument("--lean-workers", type=int, default=None)
    p.add_argument("--lean-timeout", type=int, default=None)
    args = p.parse_args(argv)

    cfg = _load_yaml_defaults(args.config)
    input_val = args.input or cfg.get("input_jsonl")
    out_dir_val = args.out_dir or cfg.get("output_dir")
    if not input_val or not out_dir_val:
        p.error("--input and --out-dir are required (either via CLI flags or --config YAML).")

    rows = [
        json.loads(line)
        for line in Path(str(input_val)).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    use_ret = (
        bool(args.use_retriever)
        if args.use_retriever is not None
        else bool(cfg.get("use_retriever", False))
    )
    ret_index_val = args.retriever_index or cfg.get("retriever_index_path") or str(DEFAULT_RETRIEVER_INDEX)

    summary = run_evaluation(
        rows,
        out_dir=Path(str(out_dir_val)),
        model_id=args.model or str(cfg.get("model", "Goedel-LM/Goedel-Prover-V2-8B")),
        n_samples=args.n_samples if args.n_samples is not None else int(cfg.get("n_samples", 8)),
        temperature=args.temperature if args.temperature is not None else float(cfg.get("temperature", 0.6)),
        max_tokens=args.max_tokens if args.max_tokens is not None else int(cfg.get("max_tokens", 0)),
        max_model_len=args.max_model_len,
        chunk_size=args.chunk_size if args.chunk_size is not None else int(cfg.get("chunk_size", 9)),
        use_retriever=use_ret,
        retriever_index=Path(str(ret_index_val)),
        top_k=args.top_k if args.top_k is not None else int(cfg.get("top_k", 15)),
        self_correct_rounds=(
            args.self_correct_rounds
            if args.self_correct_rounds is not None
            else int(cfg.get("self_correct_rounds", 0))
        ),
        only_gen=args.only_gen,
        skip_gen=args.skip_gen,
        resume=not args.overwrite_gen,
        mathlib_dir=args.mathlib_dir,
        lake_bin=args.lake_bin,
        lean_workers=(
            args.lean_workers
            if args.lean_workers is not None
            else int(cfg.get("lean_workers", 0))
        ),
        lean_timeout=(
            args.lean_timeout
            if args.lean_timeout is not None
            else int(cfg.get("lean_timeout_sec", 45))
        ),
    )
    print("\n=== UNIFIED EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
