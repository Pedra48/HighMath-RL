"""Unit and data-integrity tests for Stage-1 Data Pipeline (`HighMath-RL/data/` and `datasets/`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from data import BOOK_TOC_PATH, HIGHMATH_ROOT, load_book_toc
from data.autoformalize import (
    MATHLIB4_CHEATSHEET,
    build_goedel_formalizer_prompt,
    export_for_goedel,
    formalize_one,
)
from data.extract_vlm import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_DPI,
    SYSTEM_PROMPT,
    build_candidate_pairs,
    disambiguate_fudan_notation,
    extract_json_object,
    is_clean_proof,
    resolve_pdf_path,
)
from data.filter_gates import (
    filter_problem_record,
    gate1_syntax_and_anti_cheat,
    gate2_repl_typecheck,
    gate3_nontriviality_probe,
    gate4_backtranslate_audit,
    run_gate4_batch_audit,
    summarize_4gate_results,
)
from data.make_splits import (
    build_prover_prompt_messages,
    make_splits,
    stratified_chapter_split,
)


class MockLeanRepl:
    """Deterministic in-memory Lean 4 REPL stub for offline Gate 2 & Gate 3 testing."""

    def __init__(self, *, compile_statement: bool = True, trivial_solves: bool = False, err: str = "type mismatch") -> None:
        self.compile_statement = compile_statement
        self.trivial_solves = trivial_solves
        self.err = err
        self.calls: list[tuple[str, bool]] = []

    def check_statement(self, code: str, *, allow_sorry: bool = True, timeout: int = 35) -> tuple[bool, str]:
        self.calls.append((code, allow_sorry))
        if allow_sorry:
            if "UnknownIdent" in code or not self.compile_statement:
                return False, self.err
            return True, ""
        # Triviality probe call (allow_sorry=False)
        if "TrivialStmt" in code or self.trivial_solves:
            return True, ""
        return False, "unsolved goals"


def test_book_toc_schema_and_default_paths() -> None:
    assert DEFAULT_DPI == 200
    assert DEFAULT_DATA_DIR == Path("/Users/bryangonzales/Desktop/研/科研/RLVR/Data")
    assert DEFAULT_CONFIG_PATH == Path("/Users/bryangonzales/Desktop/研/科研/RLVR/config/minimax.json")

    toc = load_book_toc(BOOK_TOC_PATH)
    assert "books" in toc
    assert set(toc["books"].keys()) == {"whitebook", "peizhuan"}
    assert len(toc["books"]["whitebook"]["chapters"]) == 10
    assert len(toc["books"]["peizhuan"]["chapters"]) == 6

    all_ch_ids: list[str] = []
    for bkey, bmeta in toc["books"].items():
        assert int(bmeta["total_pdf_pages"]) > 100
        pdf_p = resolve_pdf_path(bmeta, DEFAULT_DATA_DIR)
        assert pdf_p.name.endswith(".pdf")
        for ch in bmeta["chapters"]:
            all_ch_ids.append(ch["id"])
            assert ch["book_range"][0] <= ch["book_range"][1]
            assert len(ch["proof_sections"]) >= 1
            pairs = build_candidate_pairs(bmeta, ch, seed=42)
            assert len(pairs) >= 1
            assert pairs == build_candidate_pairs(bmeta, ch, seed=42)

    assert len(all_ch_ids) == 16
    assert len(set(all_ch_ids)) == 16
    assert "transpose" in toc["books"]["whitebook"]["notation_conventions"]
    assert "adjugate" in toc["books"]["whitebook"]["notation_conventions"]

    # Extensible CMC competition schema
    assert "cmc" in toc
    assert toc["cmc"]["split_policy"] == "eval_only_zero_contamination"
    assert isinstance(toc["cmc"]["entries"], list)


def test_migrated_datasets_counts_and_integrity() -> None:
    raw_path = HIGHMATH_ROOT / "datasets" / "raw" / "proofs_mvp.jsonl"
    raw_sum_path = HIGHMATH_ROOT / "datasets" / "raw" / "proofs_mvp.summary.json"
    aud_path = HIGHMATH_ROOT / "datasets" / "audited" / "proofs_mvp_goedel_audited.jsonl"
    aud_sum_path = HIGHMATH_ROOT / "datasets" / "audited" / "proofs_mvp_goedel_summary.json"
    splits_dir = HIGHMATH_ROOT / "datasets" / "splits"
    cmc_readme = HIGHMATH_ROOT / "datasets" / "cmc" / "README.md"

    assert cmc_readme.exists() and "eval_only_zero_contamination" in cmc_readme.read_text(encoding="utf-8")

    # 1. Raw dataset: 393 total, 373 with proof_sketch_zh, 16 chapters
    raw_rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_rows) == 393
    sketch_count = sum(1 for r in raw_rows if str(r.get("proof_sketch_zh", "")).strip())
    assert sketch_count == 373
    raw_ids = [r["id"] for r in raw_rows]
    assert len(set(raw_ids)) == 393
    assert len({r["chapter_id"] for r in raw_rows}) == 16
    raw_sum = json.loads(raw_sum_path.read_text(encoding="utf-8"))
    assert raw_sum["total_problems"] == 393

    # 2. Audited dataset: 218 4-gate verified problems
    aud_rows = [json.loads(l) for l in aud_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(aud_rows) == 218
    aud_ids = {r["id"] for r in aud_rows}
    assert len(aud_ids) == 218
    assert aud_ids.issubset(set(raw_ids))
    assert len({r["chapter_id"] for r in aud_rows}) == 16
    for r in aud_rows:
        assert r["compile_ok"] is True
        assert r["is_trivial"] is False
        assert r["verified_ready"] is True
        assert r["audit_verdict"] in ("pass", "minor_fix")
        assert f"theorem {r['id']}" in r["lean_code"]

    aud_sum = json.loads(aud_sum_path.read_text(encoding="utf-8"))
    assert aud_sum["total"] == 393
    assert aud_sum["audited_verified"] == 218

    # 3. Splits: 173 train + 45 val = 218, 16 chapters each, 0 ID overlap
    tr_jsonl = [json.loads(l) for l in (splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_jsonl = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(tr_jsonl) == 173
    assert len(va_jsonl) == 45

    tr_ids = {r["id"] for r in tr_jsonl}
    va_ids = {r["id"] for r in va_jsonl}
    assert len(tr_ids) == 173
    assert len(va_ids) == 45
    assert tr_ids.isdisjoint(va_ids)
    assert (tr_ids | va_ids) == aud_ids
    assert len({r["chapter_id"] for r in tr_jsonl}) == 16
    assert len({r["chapter_id"] for r in va_jsonl}) == 16
    for key_val_id in ("wb_ch03_020", "wb_ch02_015", "pz_ch01_019"):
        assert key_val_id in va_ids

    df_tr = pd.read_parquet(splits_dir / "train.parquet")
    df_va = pd.read_parquet(splits_dir / "val.parquet")
    assert len(df_tr) == 173
    assert len(df_va) == 45
    for col in ("data_source", "prompt", "ability", "reward_model", "extra_info"):
        assert col in df_tr.columns
        assert col in df_va.columns
    assert set(df_tr["extra_info"].apply(lambda x: x["id"])) == tr_ids
    assert set(df_va["extra_info"].apply(lambda x: x["id"])) == va_ids


def test_phase1_baseline_archive() -> None:
    p1 = HIGHMATH_ROOT / "outputs" / "phase1_baselines"
    zs = json.loads((p1 / "goedel8b_zeroshot_12k_summary.json").read_text(encoding="utf-8"))
    g8 = json.loads((p1 / "g8b_ep1_v2" / "eval_summary.json").read_text(encoding="utf-8"))
    g8_tr = json.loads((p1 / "g8b_ep1_v2" / "train_metrics.json").read_text(encoding="utf-8"))
    q8 = json.loads((p1 / "q8b_ep1" / "eval_summary.json").read_text(encoding="utf-8"))
    q8_tr = json.loads((p1 / "q8b_ep1" / "train_metrics.json").read_text(encoding="utf-8"))
    readme = (p1 / "README.md").read_text(encoding="utf-8")

    assert zs["overall"]["problems"] == 45
    assert zs["overall"]["solved_any"] == 1
    assert g8["overall"]["solved_any"] == 0
    assert q8["overall"]["solved_any"] == 0
    assert g8_tr["train_samples"] == 9394
    assert q8_tr["train_samples"] == 9394
    assert "wb_ch02_015" in readme and "unknown_identifier" in readme


def test_vlm_extraction_helpers_and_fudan_disambiguation() -> None:
    assert "A'" in SYSTEM_PROMPT and "A^*" in SYSTEM_PROMPT
    parsed = extract_json_object(
        r'<think>checking transpose</think>```json' + "\n"
        + r'{"printed_pages": [80], "problems": [{"statement_zh": "设 $A\in M_n$，证明 $\det(A^*)=\det(A)^{n-1}$"}]}'
        + "\n```"
    )
    assert parsed["printed_pages"] == [80]

    wb_prob = {
        "is_proof": True,
        "self_contained": True,
        "truncated_at_end": False,
        "lean_friendly": 4,
        "statement_zh": "设 $A$ 为 $n$ 阶实方阵，满足 $A'A = I$，求证 $(A^*)' = (A')^*$。",
        "statement_en": "Let A be an n x n real orthogonal matrix. Prove adj(A)^T = adj(A^T).",
        "domain_hint": "实 n 阶方阵",
    }
    assert is_clean_proof(wb_prob)
    norm_wb = disambiguate_fudan_notation(wb_prob, "whitebook")
    assert "transpose" in norm_wb["domain_hint"]
    assert "adjugate" in norm_wb["domain_hint"]
    # Pei Zhuan item untouched
    norm_pz = disambiguate_fudan_notation(wb_prob, "peizhuan")
    assert norm_pz["domain_hint"] == "实 n 阶方阵"


def test_goedel_prompt_export_and_minimax_formalize_mock(tmp_path: Path) -> None:
    assert "Matrix.adjugate" in MATHLIB4_CHEATSHEET
    sample = {
        "id": "wb_ch02_015",
        "book": "whitebook",
        "chapter_id": "wb_ch02",
        "problem_num": "例 2.15",
        "statement_zh": "证明伴随矩阵性质",
        "statement_en": "Prove that adj(adj(A)) = det(A)^(n - 2) • A for n >= 2.",
        "domain_hint": "n x n matrix over CommRing, n >= 2",
        "proof_sketch_zh": "利用 A * adj(A) = det(A) I",
    }
    prompt = build_goedel_formalizer_prompt(sample)
    assert "Use the following theorem name: wb_ch02_015" in prompt
    assert "Domain context: n x n matrix over CommRing, n >= 2" in prompt
    assert "Think before you provide the lean statement." in prompt

    in_p = tmp_path / "raw.jsonl"
    out_p = tmp_path / "for_goedel.jsonl"
    in_p.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    exported = export_for_goedel(in_p, out_p)
    assert len(exported) == 1
    assert out_p.exists()
    loaded = json.loads(out_p.read_text(encoding="utf-8").strip())
    assert loaded["goedel_prompt"] == prompt

    calls: list[str] = []

    def fake_chat(cfg: dict[str, str], system: str, user: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        calls.append(system)
        if "strict mathematical referee" in system:
            return (
                {
                    "back_translation": "For n >= 2 and n x n matrix A, adj(adj(A)) = det(A)^(n-2) • A.",
                    "semantically_equivalent": True,
                    "issues": [],
                    "verdict": "pass",
                },
                {},
            )
        return (
            {
                "lean_code": "import Mathlib\ntheorem wb_ch02_015 (n : ℕ) (hn : 2 ≤ n) : n ≥ 2 :=",
                "assumptions_notes": "CommRing",
            },
            {},
        )

    res = formalize_one(
        {"api_key": "dummy", "base_url": "https://example.invalid/v1", "model": "mock"},
        sample,
        do_backtrans=True,
        chat_fn=fake_chat,
    )
    assert len(calls) == 2
    assert res["formalize_ok"] is True
    assert res["lean_code"].endswith("sorry")
    assert res["audit_verdict"] == "pass"


def test_4gate_filter_logic_with_mocks() -> None:
    # Gate 1: valid CoT + fenced lean4 statement -> passes & injects deduplicated header
    valid_raw = (
        "<think>Formalizing limit problem.</think>\n"
        "```lean4\n"
        "import Mathlib\n"
        "/- note: sorry inside comment is harmless -/\n"
        "theorem pz_ch01_001 (u : ℕ → ℝ) (h : ∀ n, u n > 0) : ∃ x : ℝ, x > 0 := by\n"
        "```"
    )
    ok, norm_code, reason = gate1_syntax_and_anti_cheat(valid_raw, expected_theorem_name="pz_ch01_001")
    assert ok is True and reason == "ok"
    assert "open BigOperators Real Nat Topology Rat" in norm_code
    assert norm_code.count("open BigOperators Real Nat Topology Rat") == 1
    assert norm_code.rstrip().endswith("sorry")

    # Gate 1 rejections: banned tokens (`axiom`, `admit`, `unsafe`, `sorry` inside signature, name mismatch)
    for bad_snippet, expected_tag in [
        ("theorem pz_ch01_001 (h : sorry) : True := by sorry", "banned_token:sorry"),
        ("axiom cheat_ax : False\ntheorem pz_ch01_001 : False := by sorry", "banned_token:axiom"),
        ("theorem pz_ch01_001 : True := by admit", "banned_token:admit"),
        ("unsafe def bad : Nat := 0\ntheorem pz_ch01_001 : True := by sorry", "banned_token:unsafe"),
        ("import Evil.Module\ntheorem pz_ch01_001 : True := by sorry", "non_standard_import"),
        ("theorem wrong_name (n : ℕ) : n = n := by sorry", "theorem_name_mismatch"),
    ]:
        g1_ok, _, g1_reason = gate1_syntax_and_anti_cheat(bad_snippet, expected_theorem_name="pz_ch01_001")
        assert g1_ok is False
        assert expected_tag in g1_reason

    # Gate 2: REPL compile failure vs success
    bad_repl = MockLeanRepl(compile_statement=False, err="unknown identifier 'Matrix.fake'")
    g2_ok, g2_err = gate2_repl_typecheck(norm_code, bad_repl)
    assert g2_ok is False and "unknown identifier" in g2_err

    good_repl = MockLeanRepl(compile_statement=True, trivial_solves=False)
    g2_ok2, _ = gate2_repl_typecheck(norm_code, good_repl)
    assert g2_ok2 is True

    # Gate 3: non-triviality probe rejects trivial 1-liner and accepts non-trivial theorem
    triv_repl = MockLeanRepl(compile_statement=True, trivial_solves=True)
    g3_triv_ok, g3_triv_reason = gate3_nontriviality_probe(norm_code, triv_repl)
    assert g3_triv_ok is False and g3_triv_reason == "trivial_one_liner"

    g3_good_ok, g3_good_reason = gate3_nontriviality_probe(norm_code, good_repl)
    assert g3_good_ok is True and g3_good_reason == "ok"

    # End-to-end 4-Gate candidate selection + Gate 4 back-translation audit
    problem_row = {
        "id": "pz_ch01_099",
        "book": "peizhuan",
        "chapter_id": "pz_ch01",
        "statement_zh": "设数列极限……",
        "statement_en": "Let u_n be a positive sequence ...",
        "candidates": [
            {"lean_code": "theorem pz_ch01_099 : UnknownIdent := by sorry"},  # fails Gate 2
            {"lean_code": "theorem pz_ch01_099 (n : ℕ) : TrivialStmt = TrivialStmt := by sorry"},  # fails Gate 3
            {"lean_code": "theorem pz_ch01_099 (u : ℕ → ℝ) (h : ∀ n, u n > 1) : ∀ n, u n > 0 := by sorry"},  # passes Gates 1-3
        ],
    }

    def fake_gate4_chat(cfg: dict[str, str], system: str, user: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            {
                "back_translation": "If u_n > 1 for all n, then u_n > 0 for all n.",
                "semantically_equivalent": False,
                "issues": ["minor domain notation difference"],
                "verdict": "minor_fix",
            },
            {},
        )

    filtered = filter_problem_record(
        problem_row,
        good_repl,
        cfg={"api_key": "dummy", "base_url": "https://example.invalid/v1", "model": "mock"},
        run_gate4=True,
        expected_theorem_name="pz_ch01_099",
        chat_fn=fake_gate4_chat,
    )
    assert filtered["num_candidates_checked"] == 3
    assert filtered["compile_ok"] is True
    assert filtered["is_trivial"] is False
    assert filtered["verified_ready"] is True
    assert filtered["audit_verdict"] == "minor_fix"
    assert filtered["gate4_ok"] is True
    assert filtered["passed_all_4_gates"] is True

    # Uncompiled record is skipped by Gate 4
    uncomp = gate4_backtranslate_audit(
        {**problem_row, "id": "pz_ch01_100", "verified_ready": False, "compile_ok": False},
        {"api_key": "dummy", "base_url": "https://example.invalid/v1", "model": "mock"},
        chat_fn=fake_gate4_chat,
    )
    assert uncomp["audit_verdict"] == "skipped_uncompiled"
    assert uncomp["passed_all_4_gates"] is False

    batch = run_gate4_batch_audit(
        [{**filtered, "audit_verdict": None}, uncomp],
        {"api_key": "dummy", "base_url": "https://example.invalid/v1", "model": "mock"},
        workers=2,
        only_keep_passed=True,
        chat_fn=fake_gate4_chat,
    )
    assert len(batch) == 1 and batch[0]["id"] == "pz_ch01_099"
    summary = summarize_4gate_results([filtered, uncomp])
    assert summary["total"] == 2 and summary["audited_verified"] == 1


def test_deterministic_stratified_splitting_and_prompt_modes(tmp_path: Path) -> None:
    aud_path = HIGHMATH_ROOT / "datasets" / "audited" / "proofs_mvp_goedel_audited.jsonl"
    splits_dir = HIGHMATH_ROOT / "datasets" / "splits"

    aud_rows = [json.loads(l) for l in aud_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_a, va_a, stats_a = stratified_chapter_split(aud_rows, seed=42)
    tr_b, va_b, stats_b = stratified_chapter_split(aud_rows, seed=42)
    assert [r["id"] for r in tr_a] == [r["id"] for r in tr_b]
    assert [r["id"] for r in va_a] == [r["id"] for r in va_b]
    assert stats_a == stats_b
    assert len(tr_a) == 173 and len(va_a) == 45

    # Exact match with migrated canonical splits
    orig_tr_ids = [
        json.loads(l)["id"]
        for l in (splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    orig_va_ids = [
        json.loads(l)["id"]
        for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert [r["id"] for r in tr_a] == orig_tr_ids
    assert [r["id"] for r in va_a] == orig_va_ids

    # Test reasoning-preserving prompt styles ("goedel", "cot_think", "kimina")
    sample_row = aud_rows[0]
    msgs_goedel = build_prover_prompt_messages(sample_row, style="goedel")
    assert "detailed proof plan" in msgs_goedel[0]["content"]
    msgs_cot = build_prover_prompt_messages(sample_row, style="cot_think")
    assert "<think>...</think>" in msgs_cot[0]["content"]
    msgs_kimina = build_prover_prompt_messages(sample_row, style="kimina")
    assert msgs_kimina[0]["role"] == "system"
    assert "step by step" in msgs_kimina[1]["content"]
    with pytest.raises(ValueError):
        build_prover_prompt_messages(sample_row, style="code_only_bad")

    out_tmp = tmp_path / "splits_goedel"
    summary = make_splits(aud_path, out_tmp, prompt_style="goedel", seed=42)
    assert summary["train_count"] == 173
    assert summary["val_count"] == 45
    df_out = pd.read_parquet(out_tmp / "train.parquet")
    assert len(df_out) == 173
    assert "detailed proof plan" in df_out.iloc[0]["prompt"][0]["content"]


def test_resumable_vlm_extraction_and_package_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import data
    from data import autoformalize, extract_vlm, filter_gates, make_splits as ms_mod

    assert hasattr(data, "load_book_toc")
    assert hasattr(extract_vlm, "run_extraction")
    assert hasattr(autoformalize, "export_for_goedel")
    assert hasattr(filter_gates, "gate1_syntax_and_anti_cheat")
    assert hasattr(ms_mod, "make_splits")

    # Indented fenced Lean 4 block works cleanly through Gate 1 (delegating to lean.parser)
    indented_raw = (
        "Here is the formal statement:\n"
        "    ```lean4\n"
        "    theorem wb_ch01_999 (n : ℕ) (hn : n ≥ 1) : n > 0 := by sorry\n"
        "    ```\n"
    )
    g1_ok, g1_code, g1_reason = filter_gates.gate1_syntax_and_anti_cheat(
        indented_raw,
        expected_theorem_name="wb_ch01_999",
    )
    assert g1_ok is True and g1_reason == "ok"
    assert "import Mathlib" in g1_code

    # End-to-end resumable run_extraction with mocked PDF rendering and VLM calls
    mini_toc = {
        "schema_version": "1.1",
        "books": {
            "whitebook": {
                "title": "复旦白皮书测试",
                "pdf_path": "dummy_wb.pdf",
                "page_offset": 0,
                "total_pdf_pages": 10,
                "chapters": [
                    {
                        "id": "wb_ch01",
                        "name": "第1章 行列式",
                        "book_range": [1, 4],
                        "proof_sections": [{"section": "§1.1", "book_range": [1, 4], "priority": "high"}],
                    }
                ],
            }
        },
        "cmc": {"entries": []},
    }
    toc_file = tmp_path / "toc.json"
    toc_file.write_text(json.dumps(mini_toc, ensure_ascii=False), encoding="utf-8")
    data_dir = tmp_path / "Data"
    data_dir.mkdir()
    (data_dir / "dummy_wb.pdf").write_bytes(b"%PDF-1.4 mock")
    cfg_file = tmp_path / "minimax.json"
    cfg_file.write_text(
        json.dumps({"api_key": "test_placeholder", "base_url": "https://example.invalid/v1", "model": "mock-vlm"}),
        encoding="utf-8",
    )

    fake_jpg = tmp_path / "fake.jpg"
    fake_jpg.write_bytes(b"\xff\xd8\xff" + b"0" * 2048)
    vlm_call_count = 0

    def fake_render(pdf_path: Path, book_key: str, pdf_page: int, **kwargs: Any) -> Path:
        assert kwargs.get("dpi") == 200
        return fake_jpg

    def fake_vlm(cfg: dict[str, str], img_paths: list[Path], **kwargs: Any) -> dict[str, Any]:
        nonlocal vlm_call_count
        vlm_call_count += 1
        pg = kwargs["pdf_pages"][0]
        return {
            "ok": True,
            "printed_pages": kwargs["pdf_pages"],
            "problems": [
                {
                    "problem_num": f"例 1.{pg}",
                    "kind": "example",
                    "marks": [],
                    "is_proof": True,
                    "self_contained": True,
                    "truncated_at_end": False,
                    "lean_friendly": 4,
                    "ocr_confidence": "high",
                    "domain_hint": "实矩阵",
                    "statement_zh": f"设 $A' = A$，求证第 {pg} 题性质。",
                    "statement_en": f"Let A^T = A. Prove property {pg}.",
                    "proof_sketch_zh": "直接转置验证",
                }
            ],
            "usage": {},
        }

    monkeypatch.setattr(extract_vlm, "render_page_jpg", fake_render)
    monkeypatch.setattr(extract_vlm, "call_vlm_on_pair", fake_vlm)

    out_jsonl = tmp_path / "out" / "extracted.jsonl"
    cache_dir = tmp_path / "cache"
    sum1 = extract_vlm.run_extraction(
        books=["whitebook"],
        per_chapter=2,
        workers=2,
        dpi=200,
        output_path=out_jsonl,
        toc_path=toc_file,
        data_dir=data_dir,
        config_path=cfg_file,
        page_cache_dir=tmp_path / "pages",
        extract_cache_dir=cache_dir,
    )
    assert sum1["total_problems"] == 2
    assert vlm_call_count == 2

    # Second run reuses cache with ZERO new VLM API calls
    sum2 = extract_vlm.run_extraction(
        books=["whitebook"],
        per_chapter=2,
        workers=2,
        dpi=200,
        output_path=out_jsonl,
        toc_path=toc_file,
        data_dir=data_dir,
        config_path=cfg_file,
        page_cache_dir=tmp_path / "pages",
        extract_cache_dir=cache_dir,
    )
    assert sum2["total_problems"] == 2
    assert vlm_call_count == 2

