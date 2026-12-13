#!/usr/bin/env python3
"""Strict local Mathematical Proof Judge (0 Colab CU) for Experiment A (Natural-Language Proofs).

Evaluates each candidate natural-language proof in `exp_a_generations.jsonl` against the problem
statement (`statement_zh`), its verified Lean 4 ground-truth specification (`lean_code`), and the
original textbook proof sketch (`proof_sketch_zh`) using a strict 3-tier mathematical rubric:
  - `rigorous_pass`: Complete, logically sound mathematical proof with no false steps or unproved leaps.
  - `minor_gap`: Core proof strategy/construction is genuinely right, but has a minor omitted edge case.
  - `wrong_or_incomplete`: Truncated before finishing proof, circular reasoning, wrong claim, or hand-waving.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.request

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from eval.evaluate import pass_at_k  # noqa: E402

JUDGE_SYSTEM_PROMPT = """你是一位极其严谨的大学《数学分析》与《高等代数》竞赛阅卷专家。
请对照【题目】、【教材参考证明要点】与【形式化命题规格】，严格审查考生的【自然语言证明】。

判分标准（必须严格区分，严禁放水）：
1. "rigorous_pass"：证明思路完全正确，关键构造、放缩/代数变形、引理调用与边界条件均严谨闭合，无实质逻辑漏洞。允许与参考解答采用不同但同样严密的证法。
2. "minor_gap"：核心证明路径与关键构造正确，但遗漏了次要边界情形或某一步非平凡断言未给出充分理由。
3. "wrong_or_incomplete"：证明未写完/被截断、关键步骤跳步蒙混（如直接说“显然”跳过核心难点）、逻辑循环、符号/定理使用错误或结论错误。

请仅输出如下 JSON 对象（不要输出额外文字）：
{"verdict": "rigorous_pass" | "minor_gap" | "wrong_or_incomplete", "reason": "一句话指出关键得分点或具体漏洞（不超过80字）"}"""


def extract_post_think_answer(text: str, *, prompt_opened_think: bool = True) -> tuple[str, bool]:
    """Return `(final_answer_text, finished_thinking)`.

    When Qwen3 `enable_thinking=True` is active, `<think>\\n` is appended at the end of the prompt,
    so `text` must contain `</think>` to have completed its thinking phase and produced a final proof.
    """
    s = str(text or "")
    if "</think>" in s:
        after = s.split("</think>", 1)[1].strip()
        return after, True
    if prompt_opened_think or "<think>" in s:
        return "", False
    return s.strip(), True


def _extract_judge_json(content: str) -> dict[str, Any] | None:
    """Safely extract a JSON verdict object using `JSONDecoder.raw_decode` (immune to greedy LaTeX braces)."""
    s = str(content or "")
    while True:
        close_idx = s.find("</think>")
        if close_idx < 0:
            break
        open_idx = s.find("<think>")
        if open_idx < 0 or close_idx < open_idx:
            s = s[close_idx + len("</think>") :]
        else:
            break
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()

    decoder = json.JSONDecoder()
    fallback: dict[str, Any] | None = None
    idx = 0
    n = len(s)
    while idx < n:
        brace = s.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict):
            if "verdict" in obj:
                return obj
            if fallback is None:
                fallback = obj
        idx = max(brace + 1, end)
    return fallback


def _normalize_input_rows(
    rows: list[dict[str, Any]],
    val_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Normalize both `exp_a_generations.jsonl` (`samples`) and `harness_step1_nl.jsonl` (`nl_samples`) schemas."""
    val_by_id: dict[str, dict[str, Any]] = {}
    if val_jsonl is not None and val_jsonl.exists():
        for ln in val_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                val_by_id[str(rec["id"])] = rec

    normalized: list[dict[str, Any]] = []
    for row in rows:
        pid = str(row.get("id", ""))
        meta = val_by_id.get(pid, {})
        merged: dict[str, Any] = {
            **{k: v for k, v in meta.items() if k not in ("samples", "nl_samples")},
            **row,
        }
        if "has_sketch" not in merged:
            merged["has_sketch"] = bool(str(merged.get("proof_sketch_zh", "")).strip())

        if "samples" not in merged and "nl_samples" in merged:
            converted: list[dict[str, Any]] = []
            for ns in merged["nl_samples"]:
                fin_think = bool(ns.get("finished_think", True))
                converted.append(
                    {
                        "text": str(ns.get("nl_proof", "")),
                        "num_tokens": int(ns.get("num_tokens", 0)),
                        "finish_reason": str(ns.get("finish_reason") or ("stop" if fin_think else "length")),
                        "prompt_opened_think": False,
                        "finished_think": fin_think,
                    }
                )
            merged["samples"] = converted

        normalized.append(merged)
    return normalized


def _call_judge_once(
    api_base: str,
    api_key: str,
    judge_model: str,
    row: dict[str, Any],
    answer_text: str,
) -> dict[str, str]:
    sketch = str(row.get("proof_sketch_zh", "")).strip() or "（原书未附解答摘要，请依据数学公理与 Lean 形式化命题独立严格审阅）"
    user_prompt = (
        f"【题目】\n{row.get('statement_zh', '')}\n\n"
        f"【教材参考证明要点】\n{sketch}\n\n"
        f"【Lean 4 形式化命题规格（供核对精确条件）】\n{row.get('lean_code', '')}\n\n"
        f"【考生自然语言证明】\n{answer_text[:12000]}"
    )
    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
        "reasoning_effort": "low",
    }
    url = api_base.rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = str(data["choices"][0]["message"].get("content") or "").strip()
            parsed = _extract_judge_json(content)
            if parsed is not None:
                verdict = str(parsed.get("verdict", "")).strip()
                if verdict in {"rigorous_pass", "minor_gap", "wrong_or_incomplete"}:
                    return {"verdict": verdict, "reason": str(parsed.get("reason", ""))[:200]}
        except Exception as exc:
            if attempt == 4:
                return {"verdict": "wrong_or_incomplete", "reason": f"judge_api_error: {type(exc).__name__}"}
            time.sleep(2 * attempt)
    return {"verdict": "wrong_or_incomplete", "reason": "judge_parse_fallback"}


def grade_exp_a(
    gen_jsonl: Path,
    out_dir: Path,
    config_json: Path,
    *,
    judge_model: str = "",
    workers: int = 8,
    val_jsonl: Path | None = None,
) -> dict[str, Any]:
    cfg = json.loads(config_json.read_text(encoding="utf-8"))
    api_base = str(cfg.get("base_url") or cfg.get("api_base") or "https://api.dougao.online/v1")
    api_key = str(cfg.get("api_key") or "")
    if not api_key:
        raise RuntimeError(f"Missing api_key in {config_json}")
    model_name = judge_model or str(cfg.get("text_model") or cfg.get("model") or "MiniMax-M3.1-Flash")

    raw_rows = [json.loads(ln) for ln in gen_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = _normalize_input_rows(raw_rows, val_jsonl=val_jsonl)
    tasks: list[tuple[int, int, dict[str, Any], dict[str, Any], str]] = []
    pre_graded: dict[tuple[int, int], dict[str, Any]] = {}

    for r_idx, row in enumerate(rows):
        for s_idx, s in enumerate(row["samples"]):
            if "finished_think" in s:
                fin_think = bool(s["finished_think"])
                ans = str(s.get("text", "")).strip() if fin_think else ""
            else:
                opened = bool(s.get("prompt_opened_think", True))
                ans, fin_think = extract_post_think_answer(s["text"], prompt_opened_think=opened)
            if not fin_think or len(ans) < 30:
                pre_graded[(r_idx, s_idx)] = {
                    "ok": False,
                    "main_idea_ok": False,
                    "verdict": "truncated_in_think" if not fin_think else "empty_answer",
                    "reason": "Model hit max_tokens inside <think> before writing proof.",
                    "num_tokens": int(s["num_tokens"]),
                    "finish_reason": s["finish_reason"],
                }
            else:
                tasks.append((r_idx, s_idx, row, s, ans))

    print(
        f"[Exp A Judge] Judging {len(tasks)} completed NL proofs (+ {len(pre_graded)} truncated/empty) "
        f"with {model_name} (workers={workers})...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_map = {
            pool.submit(_call_judge_once, api_base, api_key, model_name, row, ans): (r_idx, s_idx, s)
            for r_idx, s_idx, row, s, ans in tasks
        }
        done_cnt = 0
        for fut in as_completed(fut_map):
            r_idx, s_idx, s = fut_map[fut]
            j = fut.result()
            v = j["verdict"]
            pre_graded[(r_idx, s_idx)] = {
                "ok": v == "rigorous_pass",
                "main_idea_ok": v in {"rigorous_pass", "minor_gap"},
                "verdict": v,
                "reason": j["reason"],
                "num_tokens": int(s["num_tokens"]),
                "finish_reason": s["finish_reason"],
            }
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(tasks):
                print(f"[Exp A Judge] {done_cnt}/{len(tasks)} judged", flush=True)

    graded_rows: list[dict[str, Any]] = []
    for r_idx, row in enumerate(rows):
        res = [pre_graded[(r_idx, s_idx)] for s_idx in range(len(row["samples"]))]
        graded_rows.append(
            {**{k: v for k, v in row.items() if k not in ("samples", "nl_samples")}, "results": res}
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    graded_path = out_dir / "exp_a_judged.jsonl"
    with graded_path.open("w", encoding="utf-8") as f:
        for r in graded_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        n_probs = len(sub)
        n = len(sub[0]["results"])
        cs_strict = [sum(1 for x in r["results"] if x["ok"]) for r in sub]
        cs_idea = [sum(1 for x in r["results"] if x["main_idea_ok"]) for r in sub]
        verdicts = Counter(x["verdict"] for r in sub for x in r["results"])
        trunc = sum(1 for r in sub for x in r["results"] if x["finish_reason"] == "length")
        return {
            "problems": n_probs,
            "strict_solved_any": sum(1 for c in cs_strict if c > 0),
            "strict_pass@1": round(sum(pass_at_k(n, c, 1) for c in cs_strict) / n_probs, 4),
            "strict_pass@4": round(sum(pass_at_k(n, c, min(4, n)) for c in cs_strict) / n_probs, 4),
            "idea_solved_any": sum(1 for c in cs_idea if c > 0),
            "idea_pass@1": round(sum(pass_at_k(n, c, 1) for c in cs_idea) / n_probs, 4),
            "idea_pass@4": round(sum(pass_at_k(n, c, min(4, n)) for c in cs_idea) / n_probs, 4),
            "truncated_rate": round(trunc / max(1, n_probs * n), 4),
            "verdicts": dict(verdicts),
            "strict_solved_ids": [r["id"] for r in sub if any(x["ok"] for x in r["results"])],
        }

    summary = {
        "judge_model": model_name,
        "overall_45": _agg(graded_rows),
        "sketch_subset_43": _agg([r for r in graded_rows if r.get("has_sketch", True)]),
        "by_book": {
            b: _agg([r for r in graded_rows if r["book"] == b]) for b in sorted({r["book"] for r in graded_rows})
        },
    }
    sum_path = out_dir / "exp_a_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== EXP A (NATURAL LANGUAGE PROOF) SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Grade Exp A / Harness Step-1 NL proofs locally via textbook-rubric judge.")
    p.add_argument("--input", required=True, help="exp_a_generations.jsonl or harness_step1_nl.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-jsonl", default="", help="Optional datasets/splits/val.jsonl to join statement_zh/proof_sketch_zh/lean_code by id")
    p.add_argument("--config", default="/Users/bryangonzales/Desktop/研/科研/RLVR/config/minimax.json")
    p.add_argument("--judge-model", default="")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    grade_exp_a(
        Path(args.input),
        Path(args.out_dir),
        Path(args.config),
        judge_model=args.judge_model,
        workers=args.workers,
        val_jsonl=Path(args.val_jsonl) if args.val_jsonl else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
