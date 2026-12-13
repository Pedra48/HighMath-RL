#!/usr/bin/env python3
"""Build the unified single-model `Qwen3-Lean4` SFT corpus (0 Colab CU).

Pairs official Mathlib4 v4.9.0 undergraduate Real Analysis & Linear Algebra tactic proofs
plus verified Lean-Workbook proofs with aligned natural-language mathematical proofs and
concise `<think>...</think>` formalization reasoning traces, directly matching the 3-step
single-model inference harness:
  Step 1: Math problem -> `<think>` + Natural-language proof
  Step 2: (Math problem + NL proof + Lean 4 statement) -> `<think>` + Pure Lean 4 v4.9.0 code
  Step 3: (Lean 4 compiler error feedback) -> `<think>` + Repaired Lean 4 v4.9.0 code
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any
import urllib.request

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from lean.parser import has_reasoning_trace  # noqa: E402

TURN1_USER_TMPL = """请用严谨、完整的数学语言证明下面这道大学数学命题，写出清晰的关键推导步骤与引理依据：

【命题】
{statement_zh}"""

TURN2_USER_TMPL = """请将你上面的自然语言证明严格翻译为可在 Lean 4 (v4.9.0 + Mathlib4) 中完整编译通过的形式化证明代码（保留题头 import / set_option / open 与完全一致的定理签名，严禁使用 `sorry` 或 `admit`）：

```lean4
{lean_statement}
```"""

TURN3_USER_TMPL = """Lean 4 (v4.9.0) 编译器检查未通过，报错信息如下：
```text
{compiler_error}
```
请根据上述编译器报错与你前面的自然语言证明思路，定位并修正语法或 Mathlib4 定理名/策略错误，输出完整可编译的 Lean 4 代码块（严禁使用 `sorry` 或 `admit`）。"""

INCLUDE_DIRS: list[tuple[str, str]] = [
    ("analysis", "Mathlib/Analysis/SpecificLimits"),
    ("analysis", "Mathlib/Analysis/Calculus"),
    ("analysis", "Mathlib/Analysis/MeanInequalities.lean"),
    ("analysis", "Mathlib/Analysis/MeanInequalitiesPow.lean"),
    ("analysis", "Mathlib/Analysis/Convex"),
    ("analysis", "Mathlib/Analysis/SpecialFunctions"),
    ("analysis", "Mathlib/Analysis/NormedSpace"),
    ("analysis", "Mathlib/Analysis/InnerProductSpace"),
    ("analysis", "Mathlib/Analysis/Asymptotics"),
    ("analysis", "Mathlib/Analysis/Real"),
    ("analysis", "Mathlib/MeasureTheory/Integral/IntervalIntegral.lean"),
    ("analysis", "Mathlib/MeasureTheory/Integral/FundThmCalculus.lean"),
    ("analysis", "Mathlib/Topology/Sequences.lean"),
    ("analysis", "Mathlib/Topology/MetricSpace"),
    ("analysis", "Mathlib/Topology/UniformSpace/UniformConvergence.lean"),
    ("analysis", "Mathlib/Topology/UniformSpace/Cauchy.lean"),
    ("analysis", "Mathlib/Topology/Algebra/Order/IntermediateValue.lean"),
    ("analysis", "Mathlib/Topology/Algebra/Order/Compact.lean"),
    ("analysis", "Mathlib/Topology/Algebra/Order/LiminfLimsup.lean"),
    ("analysis", "Mathlib/Topology/Algebra/InfiniteSum"),
    ("analysis", "Mathlib/Topology/Order/MonotoneContinuity.lean"),
    ("analysis", "Mathlib/Topology/Order/MonotoneConvergence.lean"),
    ("linalg", "Mathlib/LinearAlgebra"),
    ("linalg", "Mathlib/Algebra/Module/Submodule"),
    ("linalg", "Mathlib/Algebra/Module/LinearMap"),
    ("linalg", "Mathlib/Algebra/Module/Basic.lean"),
    ("linalg", "Mathlib/Algebra/Module/Equiv.lean"),
    ("linalg", "Mathlib/Data/Matrix"),
    ("linalg", "Mathlib/Algebra/Polynomial"),
]

EXCLUDE_SUBSTRS: tuple[str, ...] = (
    "CategoryTheory",
    "Sheaf",
    "Manifold",
    "Clifford",
    "Exterior",
    "TensorProduct",
    "LieAlgebra",
    "Adele",
    "PAdic",
    "Schwartz",
    "Distribution",
    "Ultrafilter",
    "CStar",
    "BanachAlgebra",
    "Witt",
    "Localized",
)

PRIORITY_NAMES: set[str] = {
    "exists_isCompl",
    "adjugate_adjugate",
    "det_transpose",
    "det_smul",
    "charpoly_natDegree_eq_dim",
    "tendsto_iff_tendsto_subseq_of_monotone",
    "exists_hasDerivAt_eq_slope",
    "exists_deriv_eq_slope",
    "exists_deriv_eq_zero",
}

DECL_START_RE = re.compile(r"^(?:@\[[^\]]+\]\s*)*(?:protected\s+)?(theorem|lemma)\s+([A-Za-z0-9_'.]+)\b")
TOP_STOP_RE = re.compile(
    r"^(?:@\[|private\b|protected\b|theorem\b|lemma\b|def\b|abbrev\b|noncomputable\b|instance\b|class\b|"
    r"structure\b|inductive\b|example\b|section\b|namespace\b|end\b|variable\b|open\b|universe\b|"
    r"attribute\b|local\b|scoped\b|macro\b|notation\b|infix|prefix|postfix|/--|/-!|#)"
)


def _extract_mathlib_candidates(mathlib_root: Path) -> list[dict[str, Any]]:
    seen_files: set[Path] = set()
    files: list[tuple[str, Path]] = []
    for dom, rel in INCLUDE_DIRS:
        t = mathlib_root / rel
        if not t.exists():
            continue
        cands = [t] if t.is_file() else sorted(t.rglob("*.lean"))
        for f in cands:
            rel_s = str(f.relative_to(mathlib_root))
            if any(ex in rel_s for ex in EXCLUDE_SUBSTRS):
                continue
            if f not in seen_files:
                seen_files.add(f)
                files.append((dom, f))

    items: list[dict[str, Any]] = []
    for dom, fpath in files:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        rel_mod = str(fpath.relative_to(mathlib_root))
        stack: list[dict[str, Any]] = [{"kind": "root", "name": "", "opens": [], "vars": [], "univs": []}]
        in_comment = False
        last_doc = ""
        i, n = 0, len(lines)

        while i < n:
            ln = lines[i]
            s = ln.strip()
            if in_comment:
                if "-/" in s:
                    in_comment = False
                i += 1
                continue
            if s.startswith("/--"):
                doc_buf = [ln]
                if "-/" not in s[3:]:
                    i += 1
                    while i < n:
                        doc_buf.append(lines[i])
                        if "-/" in lines[i]:
                            break
                        i += 1
                last_doc = "\n".join(doc_buf).strip()
                i += 1
                continue
            if s.startswith("/-"):
                if "-/" not in s[2:]:
                    in_comment = True
                last_doc = ""
                i += 1
                continue
            if not s or s.startswith("--"):
                i += 1
                continue

            if not ln.startswith((" ", "\t")):
                if s.startswith("namespace "):
                    stack.append(
                        {"kind": "namespace", "name": s[len("namespace ") :].strip().split()[0], "opens": [], "vars": [], "univs": []}
                    )
                    last_doc = ""
                    i += 1
                    continue
                if s == "section" or s.startswith("section "):
                    sec = s[len("section") :].strip().split()[0] if len(s) > 7 else ""
                    stack.append({"kind": "section", "name": sec, "opens": [], "vars": [], "univs": []})
                    last_doc = ""
                    i += 1
                    continue
                if s == "end" or s.startswith("end "):
                    if len(stack) > 1:
                        stack.pop()
                    last_doc = ""
                    i += 1
                    continue
                if s.startswith("universe "):
                    stack[-1]["univs"].append(s)
                    i += 1
                    continue
                if s.startswith("open ") and not s.endswith(" in") and " in " not in s:
                    stack[-1]["opens"].append(s)
                    i += 1
                    continue
                if s.startswith("variable "):
                    v_buf = [ln]
                    j = i + 1
                    while j < n and lines[j].startswith((" ", "\t")) and lines[j].strip():
                        v_buf.append(lines[j])
                        j += 1
                    stack[-1]["vars"].append("\n".join(v_buf))
                    i = j
                    continue

                m = DECL_START_RE.match(s)
                if m and not s.startswith("private "):
                    name = m.group(2)
                    d_buf = [ln]
                    j = i + 1
                    while j < n:
                        nxt = lines[j]
                        ns = nxt.strip()
                        if ns and not nxt.startswith((" ", "\t")) and TOP_STOP_RE.match(ns):
                            break
                        d_buf.append(nxt)
                        j += 1
                    while d_buf and (not d_buf[-1].strip() or d_buf[-1].strip().startswith("--")):
                        d_buf.pop()
                    raw_decl = "\n".join(d_buf).strip()
                    doc = last_doc
                    last_doc = ""
                    i = j

                    if ":= by" not in raw_decl or re.search(r"\b(?:sorry|admit|axiom)\b", raw_decl):
                        continue
                    clean_decl = re.sub(r"^(?:@\[[^\]]+\]\s*)+", "", raw_decl).strip()
                    # Normalize lemma -> theorem so parser signature binding treats all targets uniformly
                    clean_decl = re.sub(r"^((?:protected\s+)?)lemma\b", r"\1theorem", clean_decl, count=1)
                    idx_by = clean_decl.find(":= by")
                    if idx_by < 0:
                        continue
                    sig_part = clean_decl[:idx_by].strip()
                    proof_body = clean_decl[idx_by + len(":= by") :]
                    plines = [pl for pl in proof_body.splitlines() if pl.strip() and not pl.strip().startswith("--")]
                    is_prio = name in PRIORITY_NAMES
                    if not is_prio and (len(plines) < 3 or len(plines) > 36):
                        continue
                    if len(sig_part) > 1000 or len(proof_body) > 2600:
                        continue

                    ns_parts = [f["name"] for f in stack if f["kind"] == "namespace" and f["name"]]
                    opens = list(dict.fromkeys(op for f in stack for op in f["opens"]))
                    univs = list(dict.fromkeys(u for f in stack for u in f["univs"]))
                    vars_all = [v for f in stack for v in f["vars"]]

                    renamed_sig = re.sub(
                        rf"^((?:protected\s+)?theorem\s+){re.escape(name)}\b",
                        rf"\1{name}_hm",
                        sig_part,
                        count=1,
                    )
                    hdr = ["import Mathlib", "", "set_option maxHeartbeats 0"]
                    if univs:
                        hdr.extend([""] + univs)
                    if opens:
                        hdr.extend([""] + opens[:10])
                    if ns_parts:
                        hdr.extend(["", f"namespace {'.'.join(ns_parts)}"])
                    if vars_all:
                        hdr.extend([""] + vars_all)
                    hdr_str = "\n".join(hdr)
                    stmt_code = f"{hdr_str}\n\n{renamed_sig} := by\n  sorry"
                    full_code = f"{hdr_str}\n\n{renamed_sig} := by{proof_body}"
                    if ns_parts:
                        stmt_code += f"\n\nend {'.'.join(ns_parts)}"
                        full_code += f"\n\nend {'.'.join(ns_parts)}"

                    items.append(
                        {
                            "id": f"ml4_{dom}_{rel_mod.replace('/', '_').replace('.lean', '')}_{name}",
                            "domain": dom,
                            "module": rel_mod,
                            "orig_name": ".".join(ns_parts + [name]) if ns_parts else name,
                            "docstring": doc,
                            "priority": is_prio,
                            "proof_lines": len(plines),
                            "lean_statement": stmt_code,
                            "lean_proof": full_code,
                        }
                    )
                    continue
            last_doc = ""
            i += 1
    return items


def _extract_workbook_candidates(parquet_path: Path, n_target: int, seed: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    pids = table["problem_id"].to_pylist()
    proofs = table["full_proof"].to_pylist()
    cands: list[dict[str, Any]] = []
    for pid_raw, full_raw in zip(pids, proofs):
        pid = str(pid_raw or "").strip()
        full = str(full_raw or "").strip()
        if ":= by" not in full or re.search(r"\b(?:sorry|admit|axiom)\b", full):
            continue
        if len(full) > 3200:
            continue
        # Extract problem comment /- ... -/ before theorem if present
        m_doc = re.search(r"/-\s*(.*?)\s*-/\s*theorem\s+", full, flags=re.DOTALL)
        doc_hint = m_doc.group(1).strip() if m_doc else ""
        # Strip bulky inline block comment inside `:= by /- ... -/` so Lean code is clean & idiomatic
        idx_by = full.rfind(":= by")
        head_sig = full[:idx_by].strip()
        body = full[idx_by + len(":= by") :]
        inline_comment = ""
        m_inline = re.match(r"^\s*/-(.*?)-\/\s*", body, flags=re.DOTALL)
        if m_inline:
            inline_comment = m_inline.group(1).strip()
            body_clean = "\n  " + body[m_inline.end() :].lstrip()
        else:
            body_clean = body
        plines = [pl for pl in body_clean.splitlines() if pl.strip() and not pl.strip().startswith("--")]
        if len(plines) < 3 or len(plines) > 40:
            continue
        # Remove pre-theorem comment from lean_statement so Lean code looks like val.jsonl
        head_no_comment = re.sub(r"/-\s*.*?\s*-/\s*(?=theorem\s+)", "", head_sig, flags=re.DOTALL).strip()
        stmt_code = head_no_comment + " := by\n  sorry"
        full_clean = head_no_comment + " := by" + body_clean
        cands.append(
            {
                "id": f"wbk_{pid}",
                "domain": "workbook",
                "module": "Goedel-LM/Lean-workbook-proofs",
                "orig_name": pid,
                "docstring": (doc_hint + "\n" + inline_comment).strip(),
                "priority": False,
                "proof_lines": len(plines),
                "lean_statement": stmt_code,
                "lean_proof": full_clean,
            }
        )
    rng = random.Random(seed)
    rng.shuffle(cands)
    return cands[:n_target]


ANNOTATE_SYSTEM_PROMPT = """你是一位精通大学数学（数学分析、高等代数）与 Lean 4 (v4.9.0 + Mathlib4) 的形式化专家。
给定一条【已通过编译的 Lean 4 定理及真实证明】，请反向提炼出与之严格对齐的中文数学命题、自然语言证明和简洁形式化规划。

必须输出合法 JSON 对象（不要输出任何 JSON 以外的字符），包含以下 4 个字段：
{
  "statement_zh": "用标准中文数学语言准确表述该定理的条件与结论（不暴露 Lean 变量名细节则补充必要记号，使其作为独立数学题语义自洽）",
  "nl_think": "100~180字：面对该数学题时的简明自然语言切入思路与关键桥梁",
  "nl_proof": "150~320字：严谨、分步骤的中文自然语言证明（步骤顺序必须与下方真实 Lean 证明完全对应）",
  "lean_think": "120~240字：说明如何将上述自然语言步骤映射为下方 Lean 4 v4.9.0 代码，明确点出代码中实际调用的 Mathlib4 定理名、关键 tactic（如 rw/have/calc/rcases/exact/linarith）以及 Lean 4 语法注意点（如匿名函数用 `fun x =>`）"
}"""


def _annotate_one(
    api_base: str,
    api_key: str,
    model_name: str,
    item: dict[str, Any],
) -> dict[str, Any] | None:
    user_msg = (
        f"【定理原名/模块】{item['orig_name']} ({item['module']})\n"
        f"【原注释参考】{item.get('docstring', '')[:600]}\n\n"
        f"【真实 Lean 4 v4.9.0 证明】\n```lean4\n{item['lean_proof']}\n```"
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": ANNOTATE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.2,
        "max_tokens": 3072,
        "reasoning_effort": "low",
    }
    url = api_base.rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(data["choices"][0]["message"].get("content") or "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not m:
                continue
            obj = json.loads(m.group(0))
            req_keys = ("statement_zh", "nl_think", "nl_proof", "lean_think")
            if all(isinstance(obj.get(k), str) and len(obj[k].strip()) >= 40 for k in req_keys):
                return {**item, **{k: obj[k].strip() for k in req_keys}}
        except Exception:
            if attempt < 4:
                time.sleep(1.5 * attempt)
    return None


def _synthesize_repair_sample(rec: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    """Create a realistic Turn-3 compiler-error repair dialogue targeting Qwen3's top Lean 4 failure modes."""
    proof = rec["lean_proof"]
    idx_by = proof.find(":= by")
    if idx_by < 0:
        return None
    header_sig = proof[: idx_by + len(":= by")]
    body = proof[idx_by + len(":= by") :]

    # Mode 1: Lean 3 `fun x =>` -> `fun x,` syntax error
    m_fun = re.search(r"\bfun\s+([A-Za-z0-9_()\s:]+?)\s*=>", body)
    if m_fun and rng.random() < 0.5:
        broken_body = body[: m_fun.start()] + f"fun {m_fun.group(1)}, " + body[m_fun.end() :]
        broken_code = header_sig + broken_body
        err_msg = "unexpected token ','; expected '↦', '=>'"
        fix_think = (
            f"编译器报错 `{err_msg}`，原因是匿名函数误用了 Lean 3 的逗号语法 `fun {m_fun.group(1)},`。"
            f"在 Lean 4 (v4.9.0) 中匿名函数必须写作 `fun {m_fun.group(1)} =>`。修正该语法并核对后续策略与定理签名完全一致。"
        )
    else:
        # Mode 2: Plausible Mathlib4 lemma name hallucination (`foo_bar` -> `foo_bar_eq`)
        lemmas = re.findall(r"\b([A-Z][A-Za-z0-9_]*\.[a-z][A-Za-z0-9_]{4,})\b", body)
        lemmas = [lm for lm in lemmas if not lm.startswith(("Set.I", "Filter.atTop", "Finset.I"))]
        if not lemmas:
            return None
        real_lm = rng.choice(lemmas)
        fake_lm = real_lm + "_thm"
        broken_code = header_sig + body.replace(real_lm, fake_lm, 1)
        err_msg = f"unknown constant '{fake_lm}'"
        fix_think = (
            f"编译器提示 `{err_msg}`，说明 `{fake_lm}` 并非 Mathlib4 v4.9.0 中的真实定理名。"
            f"结合自然语言证明步骤，Mathlib4 中对应的标准定理名应为 `{real_lm}`，替换后保持完整题头与无 sorry 证明。"
        )

    u1 = TURN1_USER_TMPL.format(statement_zh=rec["statement_zh"])
    a1 = rec["nl_proof"]
    u2 = TURN2_USER_TMPL.format(lean_statement=rec["lean_statement"])
    a2_broken = f"```lean4\n{broken_code}\n```"
    u3 = TURN3_USER_TMPL.format(compiler_error=err_msg)
    a3_fixed = f"<think>\n{fix_think}\n</think>\n\n```lean4\n{proof}\n```"
    if not has_reasoning_trace(a3_fixed):
        return None
    return {
        "id": f"{rec['id']}_repair",
        "task_type": "turn3_compiler_repair",
        "domain": rec["domain"],
        "module": rec["module"],
        "messages": [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2_broken},
            {"role": "user", "content": u3},
            {"role": "assistant", "content": a3_fixed},
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Synthesize NL <-> Lean 4 Mathlib4 SFT dataset for Qwen3-Lean4.")
    p.add_argument(
        "--mathlib-root",
        default="/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/mathlib4-4.9.0",
    )
    p.add_argument(
        "--workbook-parquet",
        default="/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/lean_workbook_proofs_0.parquet",
    )
    p.add_argument("--config", default="/Users/bryangonzales/Desktop/研/科研/RLVR/config/minimax.json")
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "datasets" / "sft_cot"))
    p.add_argument("--n-analysis", type=int, default=1200)
    p.add_argument("--n-linalg", type=int, default=1200)
    p.add_argument("--n-workbook", type=int, default=800)
    p.add_argument("--n-turn1-nl", type=int, default=550)
    p.add_argument("--n-turn3-repair", type=int, default=550)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "nl_lean_annotations_cache.jsonl"

    raw_ml = _extract_mathlib_candidates(Path(args.mathlib_root))
    print(f"[Build SFT] Extracted {len(raw_ml)} candidate Mathlib4 v4.9.0 tactic proofs.", flush=True)

    def _select_stratified(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        prios = [x for x in pool if x["priority"]]
        rest = [x for x in pool if not x["priority"]]
        by_mod: dict[str, list[dict[str, Any]]] = {}
        for x in rest:
            by_mod.setdefault(x["module"], []).append(x)
        balanced: list[dict[str, Any]] = []
        for mod in sorted(by_mod):
            lst = by_mod[mod]
            rng.shuffle(lst)
            balanced.extend(lst[:40])
        rng.shuffle(balanced)
        chosen = prios + balanced
        return chosen[:k]

    sel_ana = _select_stratified([x for x in raw_ml if x["domain"] == "analysis"], args.n_analysis)
    sel_lin = _select_stratified([x for x in raw_ml if x["domain"] == "linalg"], args.n_linalg)
    sel_wbk = _extract_workbook_candidates(Path(args.workbook_parquet), args.n_workbook, args.seed)
    targets = sel_ana + sel_lin + sel_wbk
    print(
        f"[Build SFT] Selected {len(targets)} theorems "
        f"(analysis={len(sel_ana)}, linalg={len(sel_lin)}, workbook={len(sel_wbk)}).",
        flush=True,
    )

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    cached[obj["id"]] = obj
                except Exception:
                    pass

    pending = [t for t in targets if t["id"] not in cached]
    print(f"[Build SFT] Resumed {len(cached)} cached annotations; {len(pending)} pending via MiniMax...", flush=True)

    if pending:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        api_base = str(cfg.get("base_url") or cfg.get("api_base") or "https://api.dougao.online/v1")
        api_key = str(cfg.get("api_key") or "")
        model_name = str(cfg.get("text_model") or cfg.get("model") or "MiniMax-M3.1-Flash")
        lock = threading.Lock()
        t0 = time.time()
        done_n = 0
        ok_n = 0
        with cache_path.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_annotate_one, api_base, api_key, model_name, item): item["id"] for item in pending}
            for fut in as_completed(futs):
                res = fut.result()
                done_n += 1
                if res is not None:
                    with lock:
                        cached[res["id"]] = res
                        cf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        cf.flush()
                        ok_n += 1
                if done_n % 200 == 0 or done_n == len(pending):
                    el = time.time() - t0
                    print(
                        f"[Build SFT] Annotated {done_n}/{len(pending)} (ok={ok_n}, {done_n / max(1e-3, el):.1f} it/s, {el:.0f}s)",
                        flush=True,
                    )

    annotated = [cached[t["id"]] for t in targets if t["id"] in cached]
    print(f"[Build SFT] Total clean annotated theorems: {len(annotated)}", flush=True)

    sft_rows: list[dict[str, Any]] = []
    # 1. Core Turn-2 (NL Proof -> <think> + Lean 4 Code) for ALL annotated theorems
    for rec in annotated:
        u1 = TURN1_USER_TMPL.format(statement_zh=rec["statement_zh"])
        a1_clean = rec["nl_proof"]
        u2 = TURN2_USER_TMPL.format(lean_statement=rec["lean_statement"])
        a2_cot = f"<think>\n{rec['lean_think']}\n</think>\n\n```lean4\n{rec['lean_proof']}\n```"
        if not has_reasoning_trace(a2_cot):
            continue
        sft_rows.append(
            {
                "id": f"{rec['id']}_t2",
                "task_type": "turn2_nl_to_lean4",
                "domain": rec["domain"],
                "module": rec["module"],
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1_clean},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2_cot},
                ],
            }
        )

    # 2. Turn-1 (Math Problem -> <think> + Rigorous NL Proof) subset to preserve NL math capability
    pool_copy = list(annotated)
    rng.shuffle(pool_copy)
    for rec in pool_copy[: args.n_turn1_nl]:
        u1 = TURN1_USER_TMPL.format(statement_zh=rec["statement_zh"])
        a1_cot = f"<think>\n{rec['nl_think']}\n</think>\n\n{rec['nl_proof']}"
        if has_reasoning_trace(a1_cot):
            sft_rows.append(
                {
                    "id": f"{rec['id']}_t1",
                    "task_type": "turn1_nl_reasoning",
                    "domain": rec["domain"],
                    "module": rec["module"],
                    "messages": [
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": a1_cot},
                    ],
                }
            )

    # 3. Turn-3 (Lean 4 Compiler Error -> <think> + Repaired Lean 4 Code) subset
    rng.shuffle(pool_copy)
    rep_added = 0
    for rec in pool_copy:
        if rep_added >= args.n_turn3_repair:
            break
        rep = _synthesize_repair_sample(rec, rng)
        if rep is not None:
            sft_rows.append(rep)
            rep_added += 1

    rng.shuffle(sft_rows)
    out_jsonl = out_dir / "qwen3_lean4_sft.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_sft_dialogues": len(sft_rows),
        "annotated_theorems": len(annotated),
        "by_task_type": dict(Counter(r["task_type"] for r in sft_rows)),
        "by_domain": dict(Counter(r["domain"] for r in sft_rows)),
        "priority_included": [r["orig_name"] for r in annotated if r.get("priority")],
    }
    (out_dir / "qwen3_lean4_sft.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== QWEN3-LEAN4 SFT DATASET SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
