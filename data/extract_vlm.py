#!/usr/bin/env python3
"""Stage-1A: 200-DPI PDF rendering and concurrent MiniMax VLM extraction for Pei Zhuan, Fudan White Book, and CMC."""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import threading
import time
from typing import Any

import requests

PACKAGE_DIR = Path(__file__).resolve().parent
HIGHMATH_ROOT = PACKAGE_DIR.parent
RLVR_ROOT = HIGHMATH_ROOT.parent

DEFAULT_TOC_PATH = PACKAGE_DIR / "book_toc.json"
DEFAULT_DATA_DIR = RLVR_ROOT / "Data"
DEFAULT_CONFIG_PATH = RLVR_ROOT / "config" / "minimax.json"
DEFAULT_PAGE_CACHE_DIR = DEFAULT_DATA_DIR / "pages"
DEFAULT_EXTRACT_CACHE_DIR = HIGHMATH_ROOT / "datasets" / "raw" / ".cache"
DEFAULT_OUTPUT_PATH = HIGHMATH_ROOT / "datasets" / "raw" / "proofs_mvp.jsonl"
DEFAULT_DPI = 200

SYSTEM_PROMPT = r"""你是严谨的大学数学教材数字化专家，负责从扫描教材图片中精准提取【纯证明题/理论题】题干，用于构建 Lean 4 形式化定理证明数据集。

请严格遵守以下规则：
1. 你会收到同一本书连续的 2 页扫描图（Page A 和 Page B）。只提取题干【起始于 Page A 或 Page B】的题目；忽略 Page A 顶部承接上一页的残余证明或解答文字。
2. 只保留【证明题 / 理论性质题 / 需证明给定公式或不等式的题】。
   - 必须跳过：单选题、填空题、判断题、纯数值/初等计算题（如“求某具体积分/极限/行列式的值”且未在题干给出待证结论）。
   - 如果题干本身给出明确的闭式等式或结论让“证明”或“求证”（例如“求证 $\det(A)=...$”），属于证明题，应保留。
3. 严禁提取冗长的完整解答过程！但如果有解答在页面上，你可以快速扫一眼解答开头，确认题干中未明写的数域/隐含约定（如实矩阵/复矩阵、闭区间、$n\ge 1$），填入 `domain_hint` 并在 `statement_en` 中显式补全，同时用 1-2 句话把核心证明思路记在 `proof_sketch_zh`（如页上无解答则留空字符串）。
4. LaTeX 必须准确严谨（矩阵、上下标、偏导、求和、极限符号精确还原）。
   - **符号与数学合理性自检**：输出前请快速心算检查题干等式/不等式在数学上是否成立。特别注意：复旦白皮书中 **上标撇号 $A'$ 表示转置（transpose）**、$A^*$ 表示伴随矩阵（adjugate）、$\overline{A}'$ 表示共轭转置，严禁把 $A'$ 误读成 $A^*$！在 `statement_en` 中请统一写成 $A^{\mathsf T}$ 与 $\operatorname{adj}(A)$。
5. 如果某题依赖“如右图/见例 X.Y 的条件”且本页没写出完整条件，标记 `self_contained: false`；如果题干在 Page B 底部被截断未完，标记 `truncated_at_end: true`。
6. 只输出一个合法 JSON 对象（不要加任何额外解释文字），结构如下：
{
  "printed_pages": [页码整数列表],
  "problems": [
    {
      "problem_num": "题号，如 例 2.15 或 3.2.4",
      "kind": "example 或 exercise",
      "marks": ["☆", "*"],
      "is_proof": true,
      "self_contained": true,
      "truncated_at_end": false,
      "lean_friendly": 4,
      "ocr_confidence": "high",
      "domain_hint": "实 n 阶方阵，n >= 1",
      "statement_zh": "完整中文题干（含 LaTeX）",
      "statement_en": "Self-contained precise English mathematical theorem statement with explicit hypotheses (e.g., over R or C, n >= 1, continuous on [a, b]).",
      "proof_sketch_zh": "如有解答，1-2 句概括关键技巧/构造；否则空字符串"
    }
  ]
}
如果这两页没有任何符合条件的证明题，返回 `{"printed_pages": [], "problems": []}`。"""


def load_minimax_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    """Load MiniMax API credentials without ever logging or exposing secret values."""
    cfg: dict[str, Any] = {}
    path = Path(config_path)
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    api_key = (os.environ.get("MINIMAX_API_KEY") or str(cfg.get("api_key", ""))).strip()
    if not api_key:
        raise FileNotFoundError(
            f"MiniMax API credentials missing: expected api_key in {path} or MINIMAX_API_KEY env var."
        )
    base_url = (
        os.environ.get("MINIMAX_BASE_URL")
        or str(cfg.get("base_url", ""))
        or "https://api.minimax.chat/v1"
    ).strip().rstrip("/")
    model = (
        os.environ.get("MINIMAX_MODEL")
        or str(cfg.get("model", ""))
        or "MiniMax-M3.1-Flash"
    ).strip()
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
    }


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, handling optional CoT blocks and LaTeX escapes."""
    s = str(text).strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    start = s.find("{")
    end = s.rfind("}")
    candidate = s[start : end + 1] if (start >= 0 and end > start) else s
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        fixed = re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", candidate)
        parsed = json.loads(fixed)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON dict, got {type(parsed).__name__}")
    return parsed


def chat_json(
    cfg: dict[str, str],
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    *,
    model: str | None = None,
    effort: str = "low",
    max_tokens: int = 4096,
    temperature: float = 0.1,
    max_retries: int = 3,
    timeout: int = 120,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Send an OpenAI-compatible chat request and return `(parsed_json, usage_dict)`."""
    payload = {
        "model": model or cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    url = f"{cfg['base_url']}/chat/completions"

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise RuntimeError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            raw_content = (choice["message"].get("content") or "").strip()
            if not raw_content:
                raise RuntimeError(f"Empty content (finish_reason={choice.get('finish_reason')})")
            return extract_json_object(raw_content), data.get("usage", {})
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.5 * attempt)
    raise RuntimeError(f"Chat completion failed after {max_retries} attempts: {last_err}")


def find_pdftoppm() -> str:
    """Locate `pdftoppm` binary across PATH, Anaconda, and Homebrew."""
    for cand in (
        shutil.which("pdftoppm"),
        "/opt/anaconda3/bin/pdftoppm",
        "/opt/homebrew/bin/pdftoppm",
        "/usr/bin/pdftoppm",
    ):
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("pdftoppm not found on PATH, /opt/anaconda3/bin, or /opt/homebrew/bin")


def resolve_pdf_path(book_meta: dict[str, Any], data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Resolve `book_meta['pdf_path']` relative to `data_dir` or its parent workspace."""
    raw_pdf = Path(str(book_meta["pdf_path"]))
    candidates = [
        raw_pdf if raw_pdf.is_absolute() else Path(data_dir) / raw_pdf.name,
        Path(data_dir) / raw_pdf,
        Path(data_dir).parent / raw_pdf,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def render_page_jpg(
    pdf_path: Path,
    book_key: str,
    pdf_page: int,
    *,
    dpi: int = DEFAULT_DPI,
    page_cache_dir: Path = DEFAULT_PAGE_CACHE_DIR,
) -> Path:
    """Render a single PDF page to a cached 200-DPI JPEG via `pdftoppm`."""
    out_dir = Path(page_cache_dir) / book_key
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"p{pdf_page:04d}.jpg"
    if target.exists() and target.stat().st_size > 1024:
        return target
    prefix = out_dir / f"_tmp_{pdf_page:04d}_{threading.get_ident()}"
    cmd = [
        find_pdftoppm(),
        "-jpeg",
        "-jpegopt",
        "quality=88",
        "-r",
        str(dpi),
        "-f",
        str(pdf_page),
        "-l",
        str(pdf_page),
        str(pdf_path),
        str(prefix),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rendered = sorted(out_dir.glob(f"{prefix.name}-*.jpg"))
    if not rendered:
        raise RuntimeError(f"pdftoppm produced no output for {book_key} page {pdf_page}")
    rendered[0].replace(target)
    return target


def disambiguate_fudan_notation(prob: dict[str, Any], book_key: str) -> dict[str, Any]:
    """Ensure Fudan White Book `$A'$` (transpose) vs `$A^*$` (adjugate) disambiguation is explicit."""
    out = dict(prob)
    if book_key != "whitebook":
        return out
    zh = str(out.get("statement_zh", ""))
    hint = str(out.get("domain_hint", "")).strip()
    notes: list[str] = []
    if re.search(r"[A-Za-z]\s*'", zh) and "transpose" not in hint.lower() and "转置" not in hint:
        notes.append("Fudan notation: prime A' denotes transpose")
    if re.search(r"[A-Za-z]\s*\^\s*\{?\s*\*\s*\}?", zh) and "adjugate" not in hint.lower() and "伴随" not in hint:
        notes.append("A^* denotes adjugate matrix")
    if notes:
        out["domain_hint"] = f"{hint}; {'; '.join(notes)}".strip("; ")
    return out


def call_vlm_on_pair(
    cfg: dict[str, str],
    img_paths: list[Path],
    *,
    book_title: str,
    chapter_name: str,
    section_name: str,
    pdf_pages: list[int],
    model: str | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Invoke MiniMax VLM on a consecutive 2-page JPEG pair."""
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"教材：《{book_title}》\n"
                f"章节：{chapter_name} / {section_name}\n"
                f"PDF 页码：{pdf_pages}\n"
                "请仔细阅读这两页扫描图，按要求提取所有纯证明题/理论题的题干，只输出合法 JSON。"
            ),
        }
    ]
    for p in img_paths:
        b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        parsed, usage = chat_json(
            cfg,
            SYSTEM_PROMPT,
            content,
            model=model,
            effort="low",
            max_tokens=4096,
            max_retries=max_retries,
        )
        if "problems" not in parsed:
            raise ValueError(f"Unexpected VLM JSON keys: {list(parsed.keys())}")
        return {
            "ok": True,
            "printed_pages": parsed.get("printed_pages", []),
            "problems": parsed.get("problems", []),
            "usage": usage,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "printed_pages": [], "problems": []}


def build_candidate_pairs(book_meta: dict[str, Any], chapter: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Build priority-ordered, seeded 2-page PDF scan pairs for a textbook chapter."""
    offset = int(book_meta["page_offset"])
    max_pdf = int(book_meta["total_pdf_pages"])
    prio_rank = {"high": 0, "medium": 1, "low": 2}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    seen_starts: set[int] = set()
    for sec in chapter["proof_sections"]:
        b_start, b_end = int(sec["book_range"][0]), int(sec["book_range"][1])
        p_start = max(1, b_start + offset)
        p_end = min(max_pdf, b_end + offset)
        pr = prio_rank.get(sec.get("priority", "medium"), 1)
        p = p_start
        while p <= p_end:
            if p not in seen_starts:
                seen_starts.add(p)
                pair = [p, min(max_pdf, p + 1)] if p + 1 <= max_pdf else [p]
                grouped[pr].append(
                    {
                        "section": sec["section"],
                        "priority": sec.get("priority", "medium"),
                        "pdf_pages": pair,
                    }
                )
            p += 2

    rng = random.Random(f"{seed}:{chapter['id']}")
    ordered: list[dict[str, Any]] = []
    for pr in sorted(grouped.keys()):
        items = list(grouped[pr])
        rng.shuffle(items)
        ordered.extend(items)
    return ordered


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load resumable VLM page-pair extraction cache."""
    cache: dict[str, dict[str, Any]] = {}
    if not Path(cache_path).exists():
        return cache
    for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
            if row.get("ok") and "cache_key" in row:
                cache[row["cache_key"]] = row
        except json.JSONDecodeError:
            continue
    return cache


def is_clean_proof(prob: dict[str, Any], min_lean_friendly: int = 3) -> bool:
    """Return True iff VLM candidate is a self-contained, non-truncated proof problem."""
    if not prob.get("is_proof", False):
        return False
    if not prob.get("self_contained", True):
        return False
    if prob.get("truncated_at_end", False):
        return False
    if int(prob.get("lean_friendly") or 0) < min_lean_friendly:
        return False
    if not str(prob.get("statement_zh", "")).strip() or not str(prob.get("statement_en", "")).strip():
        return False
    return True


def normalize_dedup_key(book: str, chapter_id: str, prob: dict[str, Any]) -> str:
    """Compute per-chapter problem deduplication key."""
    num = re.sub(r"\s+", "", str(prob.get("problem_num") or "")).lower()
    stmt = re.sub(r"\s+", "", str(prob.get("statement_zh") or ""))[:45]
    return f"{book}:{chapter_id}:{num}" if num else f"{book}:{chapter_id}:{stmt}"


def _resolve_toc_sources(toc: dict[str, Any], selected_keys: list[str]) -> list[tuple[str, dict[str, Any]]]:
    sources: list[tuple[str, dict[str, Any]]] = []
    books_map = toc.get("books", {})
    for key in selected_keys:
        if key in books_map:
            sources.append((key, books_map[key]))
        elif key == "cmc":
            for entry in toc.get("cmc", {}).get("entries", []):
                sources.append((entry.get("id", "cmc"), entry))
        else:
            raise KeyError(f"Unknown source '{key}' in book_toc.json")
    return sources


def run_extraction(
    *,
    books: list[str],
    chapters_filter: set[str] | None = None,
    per_chapter: int = 25,
    max_pairs_per_chapter: int | None = None,
    min_lean_friendly: int = 3,
    workers: int = 8,
    dpi: int = DEFAULT_DPI,
    seed: int = 42,
    model: str | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    toc_path: Path = DEFAULT_TOC_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    page_cache_dir: Path = DEFAULT_PAGE_CACHE_DIR,
    extract_cache_dir: Path = DEFAULT_EXTRACT_CACHE_DIR,
) -> dict[str, Any]:
    """Run resumable 200-DPI PDF rendering + concurrent MiniMax VLM problem extraction."""
    toc = json.loads(Path(toc_path).read_text(encoding="utf-8"))
    cfg = load_minimax_config(config_path)
    Path(extract_cache_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_clean: list[dict[str, Any]] = []
    chapter_stats: list[dict[str, Any]] = []
    cache_lock = threading.Lock()

    for book_key, book_meta in _resolve_toc_sources(toc, books):
        pdf_path = resolve_pdf_path(book_meta, data_dir=data_dir)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        cache_path = Path(extract_cache_dir) / f"pages_{book_key}.jsonl"
        cache = load_cache(cache_path)

        for chapter in book_meta["chapters"]:
            cid = chapter["id"]
            if chapters_filter and cid not in chapters_filter:
                continue

            candidates = build_candidate_pairs(book_meta, chapter, seed=seed)
            if max_pairs_per_chapter is not None:
                candidates = candidates[:max_pairs_per_chapter]

            collected: list[dict[str, Any]] = []
            seen_keys: set[str] = set()
            pairs_scanned = 0
            api_calls = 0
            errors = 0

            def _ingest(item: dict[str, Any], res: dict[str, Any]) -> None:
                for prob in res.get("problems", []):
                    if not isinstance(prob, dict) or not is_clean_proof(prob, min_lean_friendly=min_lean_friendly):
                        continue
                    norm_prob = disambiguate_fudan_notation(prob, book_key)
                    dk = normalize_dedup_key(book_key, cid, norm_prob)
                    if dk in seen_keys:
                        continue
                    seen_keys.add(dk)
                    collected.append(
                        {
                            "id": f"{cid}_{len(collected) + 1:03d}",
                            "book": book_key,
                            "book_title": book_meta["title"],
                            "chapter_id": cid,
                            "chapter_name": chapter["name"],
                            "section": item["section"],
                            "pdf_pages": item["pdf_pages"],
                            "printed_pages": res.get("printed_pages", []),
                            "problem_num": str(norm_prob.get("problem_num", "")).strip(),
                            "kind": str(norm_prob.get("kind", "example")).strip(),
                            "marks": norm_prob.get("marks", []),
                            "lean_friendly": int(norm_prob.get("lean_friendly", 3)),
                            "ocr_confidence": str(norm_prob.get("ocr_confidence", "high")),
                            "domain_hint": str(norm_prob.get("domain_hint", "")).strip(),
                            "statement_zh": str(norm_prob.get("statement_zh", "")).strip(),
                            "statement_en": str(norm_prob.get("statement_en", "")).strip(),
                            "proof_sketch_zh": str(norm_prob.get("proof_sketch_zh", "")).strip(),
                        }
                    )

            uncached: list[dict[str, Any]] = []
            for item in candidates:
                ck = f"{book_key}:{item['pdf_pages'][0]}-{item['pdf_pages'][-1]}"
                if ck in cache:
                    pairs_scanned += 1
                    _ingest(item, cache[ck])
                    if len(collected) >= per_chapter:
                        break
                else:
                    uncached.append(item)

            wave_size = max(workers, 4)
            idx = 0
            while len(collected) < per_chapter and idx < len(uncached):
                needed = per_chapter - len(collected)
                take = min(len(uncached) - idx, max(2, min(wave_size, needed)))
                batch = uncached[idx : idx + take]
                idx += take

                def _worker(it: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
                    imgs = [
                        render_page_jpg(
                            pdf_path,
                            book_key,
                            pg,
                            dpi=dpi,
                            page_cache_dir=page_cache_dir,
                        )
                        for pg in it["pdf_pages"]
                    ]
                    res = call_vlm_on_pair(
                        cfg,
                        imgs,
                        book_title=book_meta["title"],
                        chapter_name=chapter["name"],
                        section_name=it["section"],
                        pdf_pages=it["pdf_pages"],
                        model=model,
                    )
                    return it, res

                with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as pool:
                    futs = [pool.submit(_worker, it) for it in batch]
                    for fut in as_completed(futs):
                        it, res = fut.result()
                        pairs_scanned += 1
                        api_calls += 1
                        ck = f"{book_key}:{it['pdf_pages'][0]}-{it['pdf_pages'][-1]}"
                        record = {
                            "cache_key": ck,
                            "book": book_key,
                            "chapter_id": cid,
                            "section": it["section"],
                            "pdf_pages": it["pdf_pages"],
                            **res,
                        }
                        if res.get("ok"):
                            with cache_lock:
                                with cache_path.open("a", encoding="utf-8") as f:
                                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                cache[ck] = record
                            _ingest(it, res)
                        else:
                            errors += 1
                            print(f"[warn] {ck} failed: {res.get('error', '')[:120]}", flush=True)

            selected = collected[:per_chapter]
            for i, row in enumerate(selected, start=1):
                row["id"] = f"{cid}_{i:03d}"
            all_clean.extend(selected)
            chapter_stats.append(
                {
                    "book": book_key,
                    "chapter_id": cid,
                    "chapter_name": chapter["name"],
                    "target": per_chapter,
                    "extracted": len(selected),
                    "raw_clean_found": len(collected),
                    "pairs_scanned": pairs_scanned,
                    "api_calls": api_calls,
                    "errors": errors,
                }
            )
            print(
                f"[{cid}] {chapter['name']}: got {len(selected)}/{per_chapter} clean proofs "
                f"(pairs={pairs_scanned}, new_api={api_calls}, err={errors})",
                flush=True,
            )

    with output_path.open("w", encoding="utf-8") as f:
        for row in all_clean:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_problems": len(all_clean),
        "with_proof_sketch_zh": sum(1 for r in all_clean if str(r.get("proof_sketch_zh", "")).strip()),
        "output_path": str(output_path),
        "per_chapter_target": per_chapter,
        "min_lean_friendly": min_lean_friendly,
        "dpi": dpi,
        "chapters": chapter_stats,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Extract proof problems from scanned math PDFs via 200-DPI VLM.")
    p.add_argument("--books", nargs="+", choices=["whitebook", "peizhuan", "cmc"], default=["whitebook", "peizhuan"])
    p.add_argument("--chapters", nargs="*", default=None, help="Optional subset of chapter IDs.")
    p.add_argument("--per-chapter", type=int, default=25)
    p.add_argument("--max-pairs-per-chapter", type=int, default=None)
    p.add_argument("--min-lean-friendly", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default=None)
    p.add_argument("--toc", default=str(DEFAULT_TOC_PATH))
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--page-cache-dir", default=str(DEFAULT_PAGE_CACHE_DIR))
    p.add_argument("--cache-dir", default=str(DEFAULT_EXTRACT_CACHE_DIR))
    p.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    args = p.parse_args()

    run_extraction(
        books=args.books,
        chapters_filter=set(args.chapters) if args.chapters else None,
        per_chapter=args.per_chapter,
        max_pairs_per_chapter=args.max_pairs_per_chapter,
        min_lean_friendly=args.min_lean_friendly,
        workers=args.workers,
        dpi=args.dpi,
        seed=args.seed,
        model=args.model,
        output_path=Path(args.output),
        toc_path=Path(args.toc),
        data_dir=Path(args.data_dir),
        config_path=Path(args.config),
        page_cache_dir=Path(args.page_cache_dir),
        extract_cache_dir=Path(args.cache_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
