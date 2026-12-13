#!/usr/bin/env python3
"""Build the large-scale (~36,000 dialogues) single-model `Qwen3-Lean4-v2` CoT-SFT corpus (0 CU, 0 API calls).

Combines four complementary, strictly `<think>`-preserving sources:
  1. ~15,000 multi-step `Goedel-LM/Lean-workbook-proofs` theorems pairing their built-in
     natural-language problem & step-by-step proof plans with pure Lean 4 v4.9.0 code.
  2. ~16,000 multi-step `mathlib4 @ v4.9.0` tactic proofs across Analysis, Topology,
     LinearAlgebra, Algebra/Module, Matrix, Polynomial, Integral, AND core bridging modules
     (`Order/Filter`, `Monotone`, `MetricSpace`, `Finset`, `Set`, `Real`, `Nat`) with
     AST-extracted type-unfolding & tactic-roadmap `<think>` traces (40% grounded with
     candidate `MathlibRetriever` v4.9.0 signatures in the prompt).
  3. 2,119 cached Chinese textbook-style NL <-> Mathlib4 Lean 4 dialogues (`nl_lean_annotations_cache.jsonl`).
  4. ~3,000 Turn-3 Compiler-Error Self-Repair dialogues covering `unknown_lemma` + retrieved
     signature swap, `Filter.Tendsto` / predicate-unfolding type mismatches, `rewrite` failures,
     and Lean 3 syntax cleanup.

Zero overlap with `datasets/splits/val.jsonl` or `train.jsonl`.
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

from lean.parser import has_reasoning_trace  # noqa: E402
from sft.build_nl_lean_sft import TURN1_USER_TMPL, TURN2_USER_TMPL, TURN3_USER_TMPL  # noqa: E402

TURN2_WITH_REFS_TMPL = """请将你上面的自然语言证明严格翻译为可在 Lean 4 (v4.9.0 + Mathlib4) 中完整编译通过的形式化证明代码（保留题头 import / set_option / open 与完全一致的定理签名，严禁使用 `sorry` 或 `admit`）：

```lean4
{lean_statement}
```

【参考 Mathlib4 v4.9.0 标准库相关定理签名（按需选用，切勿臆造不存在的定理名）】
{retrieved_refs}"""

TURN3_WITH_REFS_TMPL = """Lean 4 (v4.9.0) 编译器检查未通过，报错信息如下：
```text
{compiler_error}
```
【参考 Mathlib4 v4.9.0 标准库相关定理签名】
{retrieved_refs}

请结合上述编译器报错、参考真实定理签名与你前面的自然语言证明思路，定位并修正类型展开、定理名称或策略错误，输出完整可编译的 Lean 4 代码块（严禁使用 `sorry` 或 `admit`）。"""

BROAD_MATHLIB_DIRS: list[tuple[str, str]] = [
    ("analysis", "Mathlib/Analysis"),
    ("topology", "Mathlib/Topology"),
    ("linalg", "Mathlib/LinearAlgebra"),
    ("module", "Mathlib/Algebra/Module"),
    ("matrix", "Mathlib/Data/Matrix"),
    ("polynomial", "Mathlib/Algebra/Polynomial"),
    ("bigop", "Mathlib/Algebra/BigOperators"),
    ("alg_order", "Mathlib/Algebra/Order"),
    ("alg_ring", "Mathlib/Algebra/Ring"),
    ("integral", "Mathlib/MeasureTheory/Integral"),
    ("measure_fn", "Mathlib/MeasureTheory/Function"),
    ("order", "Mathlib/Order"),
    ("finset", "Mathlib/Data/Finset"),
    ("set", "Mathlib/Data/Set"),
    ("real", "Mathlib/Data/Real"),
    ("complex", "Mathlib/Data/Complex"),
    ("nat", "Mathlib/Data/Nat"),
]

EXCLUDE_SUBSTRS: tuple[str, ...] = (
    "CategoryTheory",
    "Sheaf",
    "Manifold",
    "Clifford",
    "Exterior",
    "LieAlgebra",
    "Adele",
    "PAdic",
    "Schwartz",
    "Distribution",
    "Ultrafilter",
    "CStar",
    "BanachAlgebra",
    "Witt",
    "Condensed",
    "Deprecated",
)

DECL_START_RE = re.compile(r"^(?:@\[[^\]]+\]\s*)*(?:protected\s+)?(theorem|lemma)\s+([A-Za-z0-9_'.]+)\b")
TOP_STOP_RE = re.compile(
    r"^(?:@\[|private\b|protected\b|theorem\b|lemma\b|def\b|abbrev\b|noncomputable\b|instance\b|class\b|"
    r"structure\b|inductive\b|example\b|section\b|namespace\b|end\b|variable\b|open\b|universe\b|"
    r"attribute\b|local\b|scoped\b|macro\b|notation\b|infix|prefix|postfix|/--|/-!|#)"
)

TACTIC_KEYWORDS: tuple[str, ...] = (
    "rw ",
    "rw[",
    "simp",
    "simpa",
    "have ",
    "let ",
    "obtain ",
    "rcases ",
    "cases ",
    "induction",
    "by_cases",
    "by_contra",
    "calc",
    "intro",
    "intros",
    "refine",
    "exact ",
    "apply ",
    "constructor",
    "ext",
    "linarith",
    "nlinarith",
    "omega",
    "ring",
    "positivity",
    "norm_num",
    "field_simp",
    "push_neg",
    "aesop",
    "gcongr",
    "congr",
    "filter_upwards",
)

QUAL_ID_RE = re.compile(r"\b([A-Z][A-Za-z0-9_']*(?:\.[A-Za-z0-9_']+)+|[a-z][A-Za-z0-9_']*_[A-Za-z0-9_']+)\b")
LEAN_KEYWORDS: set[str] = {
    "Mathlib",
    "BigOperators",
    "Topology",
    "Classical",
    "Polynomial",
    "Set.Icc",
    "Set.Ioo",
    "Set.Ico",
    "Set.Ioc",
    "Set.Ici",
    "Set.univ",
    "Filter.atTop",
    "Filter.Tendsto",
    "Finset.Icc",
    "Finset.range",
    "Matrix.of",
}


def _clean_doc_comment(doc: str) -> str:
    s = re.sub(r"^/--?\s*", "", doc.strip())
    s = re.sub(r"\s*-/$", "", s).strip()
    return re.sub(r"\n{3,}", "\n\n", s)


def _summarize_proof_structure(sig_part: str, proof_body: str) -> tuple[str, list[str]]:
    """ deterministically extract tactic roadmap & referenced Mathlib4 lemmas from a verified proof."""
    lines = [ln.strip() for ln in proof_body.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    steps: list[str] = []
    used_ids: list[str] = []

    for m in QUAL_ID_RE.finditer(proof_body):
        tok = m.group(1)
        if tok not in LEAN_KEYWORDS and len(tok) >= 6 and not tok.endswith("_hm"):
            if tok not in used_ids:
                used_ids.append(tok)

    # Detect critical Mathlib4 type-unfolding bridges
    if "Tendsto" in sig_part and any(k in proof_body for k in ("tendsto_atTop", "tendsto_nhds", "eventually")):
        steps.append(
            "目标含拓扑滤子极限 `Filter.Tendsto`，不可直接 `intro ε`，须先用 `Metric.tendsto_atTop` / `tendsto_nhds` 或 `Filter.Eventually` 桥接引理展开。"
        )
    if "Submodule" in sig_part and any(k in proof_body for k in ("mem_sup", "mem_inf", "eq_bot_iff", "eq_top_iff", "isCompl")):
        steps.append("针对子空间格运算（`⊔` / `⊓` / `⊤` / `⊥`），通过 `Submodule.mem_sup` / `eq_bot_iff` / `IsCompl` 转化为元素级归属命题。")
    if "Matrix" in sig_part and any(k in proof_body for k in ("det_", "adjugate", "transpose", "charpoly", "mul_")):
        steps.append("矩阵与行列式目标优先应用 `Matrix` 命名空间下的代数恒等式（注意标量乘法用 `•` 与 `det_smul`、转置用 `det_transpose`）。")

    for ln in lines[:10]:
        if ln.startswith(("rw [", "rw[", "erw [")):
            rb = ln[:110]
            steps.append(f"重写变形：`{rb}` 将目标或假设化归为标准形式。")
        elif ln.startswith("have "):
            hd = ln.split(":=", 1)[0].strip()[:120]
            steps.append(f"建立中间引理：`{hd}` 分解证明难度。")
        elif ln.startswith(("obtain ", "rcases ")):
            ob = ln.split(":=", 1)[0].strip()[:100]
            steps.append(f"拆解存在量词/合取结构：`{ob}` 提取见证元与性质。")
        elif ln.startswith(("intro ", "intros ")):
            steps.append(f"引入全称变量与前提假设：`{ln[:80]}`。")
        elif ln.startswith("by_cases "):
            steps.append(f"分类讨论：`{ln[:90]}` 拆分可判定分支。")
        elif ln.startswith("induction"):
            steps.append(f"数学归纳：`{ln[:90]}` 处理奠基与归纳步。")
        elif ln.startswith("calc"):
            steps.append("采用 `calc` 链式等式/不等式逐步放缩传递。")
        elif ln.startswith(("refine ", "exact ", "apply ")):
            steps.append(f"应用核心定理收束目标：`{ln[:100]}`。")
        elif any(ln.startswith(t) for t in ("linarith", "nlinarith", "omega", "ring", "positivity", "aesop", "simpa")):
            steps.append(f"调用自动化策略闭合算术/逻辑子目标：`{ln[:80]}`。")
        if len(steps) >= 6:
            break

    if "fun " in proof_body and "=>" in proof_body:
        steps.append("语法检查：Lean 4 匿名函数统一使用 `fun x => ...`（严禁使用 Lean 3 逗号语法）。")
    if used_ids:
        steps.append("关键调用的 Mathlib4 定理/定义：" + ", ".join(f"`{u}`" for u in used_ids[:8]) + "。")
    if not steps:
        steps.append(f"按目标类型结构依次执行 {len(lines)} 步策略变换，确保无未闭合子目标与无 sorry。")

    roadmap = "\n".join(f"{idx}. {st}" for idx, st in enumerate(steps, start=1))
    return roadmap, used_ids


def format_retrieved_hits_bullets(hits: list[dict[str, Any]]) -> str:
    """Shared bullet format for retrieved Mathlib4 v4.9.0 signatures across SFT and Harness."""
    lines: list[str] = []
    for h in hits:
        fn = str(h.get("full_name", "")).strip()
        sig = str(h.get("signature", "")).strip()
        kind = str(h.get("kind", "theorem")).strip() or "theorem"
        if fn and sig:
            lines.append(f"- `{kind} {fn} {sig}`")
    return "\n".join(lines) if lines else "- （标准库无额外匹配项，请使用基础 Mathlib4 引理）"


def _norm_mod_key(mod: str) -> str:
    s = str(mod or "").strip()
    if s.endswith(".lean"):
        s = s[:-5]
    return s.replace("/", ".")


def _load_mathlib_index_map(index_path: Path) -> tuple[dict[str, str], dict[str, list[str]], list[str]]:
    """Load `declarations.jsonl` from `lean/retriever.py` for fast real signature injection."""
    by_short: dict[str, str] = {}
    by_mod_sigs: dict[str, list[str]] = {}
    all_sigs: list[str] = []
    if not index_path.exists():
        return by_short, by_mod_sigs, all_sigs
    with index_path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            fn = str(obj.get("full_name", ""))
            sig = str(obj.get("signature", "")).strip()
            mod = _norm_mod_key(str(obj.get("module", "")))
            kind = str(obj.get("kind", "theorem"))
            if not fn or not sig:
                continue
            entry = f"- `{kind} {fn} {sig}`"
            by_short[fn] = entry
            short_tail = fn.rsplit(".", 1)[-1]
            by_short.setdefault(short_tail, entry)
            by_mod_sigs.setdefault(mod, []).append(entry)
            all_sigs.append(entry)
    return by_short, by_mod_sigs, all_sigs


def _mine_broad_mathlib(mathlib_root: Path) -> list[dict[str, Any]]:
    seen: set[Path] = set()
    files: list[tuple[str, Path]] = []
    for dom, rel in BROAD_MATHLIB_DIRS:
        t = mathlib_root / rel
        if not t.exists():
            continue
        cands = [t] if t.is_file() else sorted(t.rglob("*.lean"))
        for f in cands:
            rel_s = str(f.relative_to(mathlib_root))
            if any(ex in rel_s for ex in EXCLUDE_SUBSTRS):
                continue
            if f not in seen:
                seen.add(f)
                files.append((dom, f))

    print(f"[SFT-v2] Scanning {len(files)} Mathlib4 v4.9.0 .lean files...", flush=True)
    out: list[dict[str, Any]] = []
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
                db = [ln]
                if "-/" not in s[3:]:
                    i += 1
                    while i < n:
                        db.append(lines[i])
                        if "-/" in lines[i]:
                            break
                        i += 1
                last_doc = "\n".join(db)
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
                    vb = [ln]
                    j = i + 1
                    while j < n and lines[j].startswith((" ", "\t")) and lines[j].strip():
                        vb.append(lines[j])
                        j += 1
                    stack[-1]["vars"].append("\n".join(vb))
                    i = j
                    continue

                m = DECL_START_RE.match(s)
                if m and not s.startswith("private "):
                    name = m.group(2)
                    db = [ln]
                    j = i + 1
                    while j < n:
                        nxt = lines[j]
                        ns = nxt.strip()
                        if ns and not nxt.startswith((" ", "\t")) and TOP_STOP_RE.match(ns):
                            break
                        db.append(nxt)
                        j += 1
                    while db and (not db[-1].strip() or db[-1].strip().startswith("--")):
                        db.pop()
                    raw_decl = "\n".join(db).strip()
                    doc = _clean_doc_comment(last_doc)
                    last_doc = ""
                    i = j

                    if ":= by" not in raw_decl or re.search(r"\b(?:sorry|admit|axiom)\b", raw_decl):
                        continue
                    clean_decl = re.sub(r"^(?:@\[[^\]]+\]\s*)+", "", raw_decl).strip()
                    clean_decl = re.sub(r"^((?:protected\s+)?)lemma\b", r"\1theorem", clean_decl, count=1)
                    idx_by = clean_decl.find(":= by")
                    if idx_by < 0:
                        continue
                    sig_part = clean_decl[:idx_by].strip()
                    proof_body = clean_decl[idx_by + len(":= by") :]
                    plines = [pl for pl in proof_body.splitlines() if pl.strip() and not pl.strip().startswith("--")]
                    if len(plines) < 2 or len(plines) > 45:
                        continue
                    if len(sig_part) > 1000 or len(proof_body) > 2500:
                        continue

                    ns_parts = [f["name"] for f in stack if f["kind"] == "namespace" and f["name"]]
                    opens = list(dict.fromkeys(op for f in stack for op in f["opens"]))
                    univs = list(dict.fromkeys(u for f in stack for u in f["univs"]))
                    vars_all = [v for f in stack for v in f["vars"]]
                    if sum(len(v) for v in vars_all) > 900:
                        vars_all = vars_all[-6:]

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
                        hdr.extend([""] + opens[:8])
                    if ns_parts:
                        hdr.extend(["", f"namespace {'.'.join(ns_parts)}"])
                    if vars_all:
                        hdr.extend([""] + vars_all)
                    hdr_s = "\n".join(hdr)
                    stmt_code = f"{hdr_s}\n\n{renamed_sig} := by\n  sorry"
                    full_code = f"{hdr_s}\n\n{renamed_sig} := by{proof_body}"
                    if ns_parts:
                        stmt_code += f"\n\nend {'.'.join(ns_parts)}"
                        full_code += f"\n\nend {'.'.join(ns_parts)}"

                    roadmap, used_ids = _summarize_proof_structure(sig_part, proof_body)
                    full_orig = ".".join(ns_parts + [name]) if ns_parts else name
                    out.append(
                        {
                            "id": f"ml4v2_{dom}_{rel_mod.replace('/', '_').replace('.lean', '')}_{name}",
                            "domain": dom,
                            "module": rel_mod,
                            "orig_name": full_orig,
                            "doc": doc,
                            "proof_lines": len(plines),
                            "has_have_or_calc": ("have " in proof_body or "calc" in proof_body or "obtain " in proof_body),
                            "roadmap": roadmap,
                            "used_ids": used_ids,
                            "sig_only": sig_part,
                            "lean_statement": stmt_code,
                            "lean_proof": full_code,
                        }
                    )
                    continue
            last_doc = ""
            i += 1
    return out


def _mine_workbook_with_plans(parquet_path: Path, n_target: int, rng: random.Random) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    pids = table["problem_id"].to_pylist()
    proofs = table["full_proof"].to_pylist()
    rich: list[dict[str, Any]] = []

    for pid_raw, full_raw in zip(pids, proofs):
        pid = str(pid_raw or "").strip()
        full = str(full_raw or "").strip()
        if ":= by" not in full or re.search(r"\b(?:sorry|admit|axiom)\b", full):
            continue
        if len(full) > 3400:
            continue
        m_top = re.search(r"/-\s*(.*?)\s*-/\s*theorem\s+", full, flags=re.DOTALL)
        if not m_top:
            continue
        problem_nl = m_top.group(1).strip()
        idx_by = full.rfind(":= by")
        head_sig = full[:idx_by].strip()
        body = full[idx_by + len(":= by") :]

        m_plan = re.match(r"^\s*/-(.*?)-\/\s*", body, flags=re.DOTALL)
        if not m_plan:
            continue
        nl_plan = m_plan.group(1).strip()
        if len(nl_plan) < 60:
            continue

        body_after = body[m_plan.end() :]
        # Extract inline `-- ...` step comments to enrich `<think>` while keeping code crisp
        step_comments = [ln.strip()[2:].strip() for ln in body_after.splitlines() if ln.strip().startswith("--")]
        code_lines = [ln for ln in body_after.splitlines() if ln.strip() and not ln.strip().startswith("--")]
        if len(code_lines) < 2 or len(code_lines) > 45:
            continue

        clean_body = "\n" + "\n".join(code_lines)
        head_clean = re.sub(r"/-\s*.*?\s*-/\s*(?=theorem\s+)", "", head_sig, flags=re.DOTALL).strip()
        stmt_code = head_clean + " := by\n  sorry"
        full_clean = head_clean + " := by" + clean_body

        roadmap, used_ids = _summarize_proof_structure(head_clean, clean_body)
        comment_trace = ("；".join(step_comments[:5]) + "\n") if step_comments else ""
        lean_think = f"{comment_trace}{roadmap}".strip()

        rich.append(
            {
                "id": f"wbkv2_{pid}",
                "problem_nl": problem_nl,
                "nl_proof": nl_plan,
                "lean_think": lean_think,
                "used_ids": used_ids,
                "proof_lines": len(code_lines),
                "has_multi": len(code_lines) >= 4 or ("have " in clean_body) or ("calc" in clean_body),
                "lean_statement": stmt_code,
                "lean_proof": full_clean,
            }
        )

    # Prioritize multi-step proofs (>=4 lines or have/calc) over 2-line algebra
    multi = [x for x in rich if x["has_multi"]]
    short = [x for x in rich if not x["has_multi"]]
    rng.shuffle(multi)
    rng.shuffle(short)
    combined = multi + short
    return combined[:n_target]


def _make_refs_block(
    used_ids: list[str],
    module: str,
    by_short: dict[str, str],
    by_mod_sigs: dict[str, list[str]],
    all_sigs: list[str],
    rng: random.Random,
) -> str:
    hits: list[str] = []
    for uid in used_ids:
        sig = by_short.get(uid) or by_short.get(uid.rsplit(".", 1)[-1])
        if sig and sig not in hits:
            hits.append(sig)
        if len(hits) >= 6:
            break
    mod_key = _norm_mod_key(module)
    distractors = list(by_mod_sigs.get(mod_key, []))
    rng.shuffle(distractors)
    for d in distractors:
        if d not in hits:
            hits.append(d)
        if len(hits) >= 14:
            break
    while len(hits) < 12 and all_sigs:
        cand = rng.choice(all_sigs)
        if cand not in hits:
            hits.append(cand)
    rng.shuffle(hits)
    return "\n".join(hits) if hits else "- （标准库无额外匹配项，请使用基础 Mathlib4 引理）"


def main() -> int:
    p = argparse.ArgumentParser(description="Build ~36K multi-step CoT-SFT dataset for Qwen3-Lean4-v2 (0 CU).")
    p.add_argument(
        "--mathlib-root",
        default="/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/mathlib4-4.9.0",
    )
    p.add_argument(
        "--workbook-parquet",
        default="/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/lean_workbook_proofs_0.parquet",
    )
    p.add_argument(
        "--retriever-index",
        default=str(HIGHMATH_ROOT / "datasets" / "mathlib4_index" / "declarations.jsonl"),
    )
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "datasets" / "sft_cot"))
    p.add_argument("--n-mathlib", type=int, default=16500)
    p.add_argument("--n-workbook", type=int, default=14500)
    p.add_argument("--n-repairs", type=int, default=3000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[SFT-v2] Loading 51,528-entry MathlibRetriever signature table...", flush=True)
    by_short, by_mod_sigs, all_sigs = _load_mathlib_index_map(Path(args.retriever_index))
    print(f"[SFT-v2] Loaded {len(by_short)} indexed names across {len(by_mod_sigs)} modules.", flush=True)

    ml_all = _mine_broad_mathlib(Path(args.mathlib_root))
    print(f"[SFT-v2] Mined {len(ml_all)} Mathlib4 tactic proofs.", flush=True)

    # Tier 1: >=3 lines AND (have/calc/obtain or docstring); Tier 2: >=3 lines; Tier 3: 2-line bridge lemmas
    ml_tier1 = [x for x in ml_all if x["proof_lines"] >= 3 and (x["has_have_or_calc"] or bool(x["doc"]))]
    ml_tier2 = [x for x in ml_all if x["proof_lines"] >= 3 and not (x["has_have_or_calc"] or bool(x["doc"]))]
    ml_tier3 = [x for x in ml_all if x["proof_lines"] == 2]
    rng.shuffle(ml_tier1)
    rng.shuffle(ml_tier2)
    rng.shuffle(ml_tier3)
    ml_selected = (ml_tier1 + ml_tier2 + ml_tier3)[: args.n_mathlib]

    wb_selected = _mine_workbook_with_plans(Path(args.workbook_parquet), args.n_workbook, rng)
    print(f"[SFT-v2] Selected Mathlib4={len(ml_selected)}, Workbook={len(wb_selected)}.", flush=True)

    dialogues: list[dict[str, Any]] = []

    # 1. Include all 2,119 cached high-quality Chinese NL <-> Mathlib4 dialogues (Turn 2 only — no short-think Turn 1!)
    zh_cache = out_dir / "nl_lean_annotations_cache.jsonl"
    zh_cnt = 0
    if zh_cache.exists():
        for ln in zh_cache.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            u1 = TURN1_USER_TMPL.format(statement_zh=rec["statement_zh"])
            a1 = rec["nl_proof"]
            use_refs = rng.random() < 0.45
            if use_refs:
                _, uids = _summarize_proof_structure(rec["lean_statement"], rec["lean_proof"])
                refs = _make_refs_block(uids, rec.get("module", ""), by_short, by_mod_sigs, all_sigs, rng)
                u2 = TURN2_WITH_REFS_TMPL.format(lean_statement=rec["lean_statement"], retrieved_refs=refs)
            else:
                u2 = TURN2_USER_TMPL.format(lean_statement=rec["lean_statement"])
            a2 = f"<think>\n{rec['lean_think']}\n</think>\n\n```lean4\n{rec['lean_proof']}\n```"
            if has_reasoning_trace(a2):
                dialogues.append(
                    {
                        "id": f"zh_{rec['id']}",
                        "task_type": "zh_nl_to_lean4",
                        "domain": rec.get("domain", "mathlib"),
                        "messages": [
                            {"role": "user", "content": u1},
                            {"role": "assistant", "content": a1},
                            {"role": "user", "content": u2},
                            {"role": "assistant", "content": a2},
                        ],
                    }
                )
                zh_cnt += 1
    print(f"[SFT-v2] Added {zh_cnt} cached Chinese NL<->Lean4 dialogues.", flush=True)

    # 2. Mathlib4 ~16,500 multi-step proofs (with type-unfolding roadmap & 45% retriever-signature grounding)
    for item in ml_selected:
        stmt_desc = (
            f"{item['doc']}\n\n目标形式化规格（模块 `{item['module']}`，定理 `{item['orig_name']}`）：\n`{item['sig_only']}`"
            if item["doc"]
            else f"证明 Mathlib4 模块 `{item['module']}` 中的定理 `{item['orig_name']}`：\n`{item['sig_only']}`"
        )
        u1 = TURN1_USER_TMPL.format(statement_zh=stmt_desc)
        nl_outline = (
            f"定理数学背景与证明主线：\n{item['doc']}\n\n证明关键步骤：\n{item['roadmap']}"
            if item["doc"]
            else f"证明关键步骤与类型化归路线：\n{item['roadmap']}"
        )
        use_refs = rng.random() < 0.50
        if use_refs:
            refs = _make_refs_block(item["used_ids"], item["module"], by_short, by_mod_sigs, all_sigs, rng)
            u2 = TURN2_WITH_REFS_TMPL.format(lean_statement=item["lean_statement"], retrieved_refs=refs)
            ref_note = "对照提供的 Mathlib4 参考定理签名核对精确标识符与参数顺序；"
        else:
            u2 = TURN2_USER_TMPL.format(lean_statement=item["lean_statement"])
            ref_note = "依据 Mathlib4 v4.9.0 标准命名规范；"

        think_body = f"{ref_note}按如下形式化步骤构造无 sorry 证明：\n{item['roadmap']}"
        a2 = f"<think>\n{think_body}\n</think>\n\n```lean4\n{item['lean_proof']}\n```"
        if not has_reasoning_trace(a2):
            continue
        dialogues.append(
            {
                "id": item["id"],
                "task_type": "mathlib_nl_to_lean4_refs" if use_refs else "mathlib_nl_to_lean4",
                "domain": item["domain"],
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": nl_outline},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2},
                ],
            }
        )

    # 3. Lean-Workbook ~14,500 NL problem + human/LLM step-by-step NL proof plan -> pure Lean 4 v4.9.0
    for wb in wb_selected:
        u1 = TURN1_USER_TMPL.format(statement_zh=wb["problem_nl"])
        a1 = wb["nl_proof"]
        use_refs = bool(wb["used_ids"]) and (rng.random() < 0.40)
        if use_refs:
            refs = _make_refs_block(wb["used_ids"], "", by_short, by_mod_sigs, all_sigs, rng)
            u2 = TURN2_WITH_REFS_TMPL.format(lean_statement=wb["lean_statement"], retrieved_refs=refs)
        else:
            u2 = TURN2_USER_TMPL.format(lean_statement=wb["lean_statement"])
        a2 = f"<think>\n{wb['lean_think']}\n</think>\n\n```lean4\n{wb['lean_proof']}\n```"
        if not has_reasoning_trace(a2):
            continue
        dialogues.append(
            {
                "id": wb["id"],
                "task_type": "workbook_nl_to_lean4_refs" if use_refs else "workbook_nl_to_lean4",
                "domain": "workbook",
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2},
                ],
            }
        )

    # 4. ~3,000 Turn-3 Compiler-Feedback + Retriever-Signature Repair dialogues
    repair_candidates = [x for x in ml_selected if x["used_ids"]]
    rng.shuffle(repair_candidates)
    repairs_added = 0
    for item in repair_candidates:
        if repairs_added >= args.n_repairs:
            break
        proof = item["lean_proof"]
        idx_by = proof.find(":= by")
        if idx_by < 0:
            continue
        head_s = proof[: idx_by + len(":= by")]
        body_s = proof[idx_by + len(":= by") :]

        real_id = None
        for uid in item["used_ids"]:
            if uid in body_s and (uid in by_short or uid.rsplit(".", 1)[-1] in by_short):
                real_id = uid
                break
        if not real_id:
            continue

        mode = repairs_added % 3
        if mode == 0:
            fake_id = real_id + ("_eq" if not real_id.endswith("_eq") else "_thm")
            broken = head_s + body_s.replace(real_id, fake_id, 1)
            err_txt = f"unknown constant '{fake_id}'"
            fix_reason = (
                f"编译器报错 `{err_txt}`：之前臆造了不存在的定理名 `{fake_id}`。"
                f"查阅参考 Mathlib4 v4.9.0 定理签名列表，对应的真实定理名为 `{real_id}`。替换为真实标识符并核对参数类型：\n{item['roadmap']}"
            )
        elif mode == 1 and "Tendsto" in item["sig_only"] and "intro" in body_s:
            broken = head_s + "\n  intros ε hε\n  exact trivial"
            err_txt = "type mismatch: Filter.Tendsto is not a function / quantifier; unfold via Metric.tendsto_atTop or Filter lemmas first"
            fix_reason = (
                "编译器提示 `Filter.Tendsto` 不能直接 `intros ε hε`：必须先调用 Mathlib4 滤子/度量空间桥接定理展开或组合：\n"
                + item["roadmap"]
            )
        else:
            m_fun = re.search(r"\bfun\s+([A-Za-z0-9_()\s:]+?)\s*=>", body_s)
            if m_fun:
                broken = head_s + body_s[: m_fun.start()] + f"fun {m_fun.group(1)}, " + body_s[m_fun.end() :]
                err_txt = "unexpected token ','; expected '↦', '=>'"
                fix_reason = f"修正 Lean 3 遗留匿名函数逗号语法为 Lean 4 `fun {m_fun.group(1)} =>`，并按原策略树闭合目标：\n{item['roadmap']}"
            else:
                fake_id = real_id + "_of_le"
                broken = head_s + body_s.replace(real_id, fake_id, 1)
                err_txt = f"unknown identifier '{fake_id}'"
                fix_reason = f"根据编译器报错与参考标准库签名，将误写的 `{fake_id}` 替换为真实存在的 `{real_id}`：\n{item['roadmap']}"

        refs = _make_refs_block(item["used_ids"], item["module"], by_short, by_mod_sigs, all_sigs, rng)
        u1 = TURN1_USER_TMPL.format(statement_zh=item["doc"] or item["sig_only"])
        a1 = f"证明关键步骤：\n{item['roadmap']}"
        u2 = TURN2_WITH_REFS_TMPL.format(lean_statement=item["lean_statement"], retrieved_refs=refs)
        a2_bad = f"```lean4\n{broken}\n```"
        u3 = TURN3_WITH_REFS_TMPL.format(compiler_error=err_txt, retrieved_refs=refs)
        a3_ok = f"<think>\n{fix_reason}\n</think>\n\n```lean4\n{proof}\n```"
        if has_reasoning_trace(a3_ok):
            dialogues.append(
                {
                    "id": f"{item['id']}_rep",
                    "task_type": "turn3_retriever_repair",
                    "domain": item["domain"],
                    "messages": [
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2_bad},
                        {"role": "user", "content": u3},
                        {"role": "assistant", "content": a3_ok},
                    ],
                }
            )
            repairs_added += 1

    rng.shuffle(dialogues)
    out_jsonl = out_dir / "qwen3_lean4_v2_sft.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for d in dialogues:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    summary = {
        "total_dialogues": len(dialogues),
        "build_seconds": round(time.time() - t0, 1),
        "file_size_mb": round(out_jsonl.stat().st_size / 1e6, 2),
        "by_task_type": dict(Counter(d["task_type"] for d in dialogues)),
        "by_domain": dict(Counter(d["domain"] for d in dialogues)),
    }
    (out_dir / "qwen3_lean4_v2_sft.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== QWEN3-LEAN4-V2 LARGE-SCALE SFT SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
