"""CPU-only unit tests for `sft/build_micro_tactic_sft.py` (micro-tactic SFT builder & REPL verifier)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest

from lean.retriever import MathlibRetriever
from sft.build_large_scale_sft_v2 import (
    TURN2_WITH_REFS_TMPL,
    TURN3_WITH_REFS_TMPL,
    format_retrieved_hits_bullets,
)
from sft.build_micro_tactic_sft import (
    DRY_RUN_ERROR_PLACEHOLDER,
    build_micro_tactic_sft,
    check_nl_leakage,
    has_forbidden_apply_q,
    load_raw_exemplars,
    main,
)
from sft.build_nl_lean_sft import TURN1_USER_TMPL, TURN2_USER_TMPL
from sft.dataset import CoTSFTDataset
from tests.test_sft_eval import MockChatTokenizer

SAMPLE_TRAIN_ROWS: dict[str, dict[str, Any]] = {
    "pz_ch02_023": {
        "id": "pz_ch02_023",
        "book": "peizhuan",
        "chapter_id": "pz_ch02",
        "statement_zh": "设 $f:[a,b]\\to[a,b]$ 为连续函数，证明：存在 $\\xi\\in[a,b]$，使得 $f(\\xi)=\\xi$。",
        "lean_code": (
            "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\n"
            "open BigOperators Real Nat Topology Rat\n\n"
            "theorem pz_ch02_023 (a b : ℝ) (hab : a ≤ b) (f : ℝ → ℝ)\n"
            "  (hf_cont : ContinuousOn f (Set.Icc a b))\n"
            "  (hf_maps : ∀ x ∈ Set.Icc a b, f x ∈ Set.Icc a b) :\n"
            "  ∃ ξ ∈ Set.Icc a b, f ξ = ξ := by sorry"
        ),
    },
    "wb_ch05_001": {
        "id": "wb_ch05_001",
        "book": "whitebook",
        "chapter_id": "wb_ch05",
        "statement_zh": "设 $f(x),g(x)$ 是数域 $K$ 上的互素多项式，$A$ 是 $K$ 上的 $n$ 阶方阵，满足 $f(A)=O$，证明：$g(A)$ 是可逆矩阵。",
        "lean_code": (
            "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\n"
            "open BigOperators Real Nat Topology Rat\n\n"
            "theorem wb_ch05_001 (K : Type*) [Field K] (n : ℕ) (hn : n ≥ 1)\n"
            "  (f g : Polynomial K) (hf_coprime_g : IsCoprime f g)\n"
            "  (A : Matrix (Fin n) (Fin n) K) (hf_zero : Polynomial.aeval A f = 0) :\n"
            "  IsUnit (Polynomial.aeval A g) := by sorry"
        ),
    },
}


def _make_mini_retriever() -> MathlibRetriever:
    records = [
        {
            "full_name": "intermediate_value_Icc'",
            "kind": "theorem",
            "signature": "{f : ℝ → ℝ} {a b : ℝ} (hab : a ≤ b) (hf : ContinuousOn f (Set.Icc a b)) : Set.Icc (f b) (f a) ⊆ f '' Set.Icc a b",
            "module": "Mathlib.Topology.Order.IntermediateValue",
            "docstring": "Intermediate value theorem for continuous functions on closed intervals.",
            "domain": "topology",
        },
        {
            "full_name": "isUnit_of_mul_eq_one",
            "kind": "theorem",
            "signature": "{M : Type*} [CommMonoid M] (a b : M) (h : a * b = 1) : IsUnit a",
            "module": "Mathlib.Algebra.Group.Units",
            "docstring": "An element with a right inverse in a commutative monoid is a unit.",
            "domain": "algebra",
        },
        {
            "full_name": "Polynomial.aeval_add",
            "kind": "theorem",
            "signature": "(p q : Polynomial K) : Polynomial.aeval A (p + q) = Polynomial.aeval A p + Polynomial.aeval A q",
            "module": "Mathlib.Algebra.Polynomial.AlgebraMap",
            "docstring": "aeval preserves addition.",
            "domain": "linear_algebra",
        },
    ]
    return MathlibRetriever(records)


def _make_valid_entry(pid: str = "pz_ch02_023") -> dict[str, Any]:
    if pid == "pz_ch02_023":
        return {
            "id": "pz_ch02_023",
            "book": "peizhuan",
            "chapter": "pz_ch02",
            "nl_proof_zh": (
                "令辅助函数 $g(x) = f(x) - x$。由于 $f$ 在闭区间 $[a,b]$ 上连续，"
                "故 $g$ 也在 $[a,b]$ 上连续。又由值域条件知 $f(a) \\ge a$ 且 $f(b) \\le b$，"
                "从而 $g(a) \\ge 0$ 而 $g(b) \\le 0$。由闭区间上连续函数的介值定理，"
                "必存在 $\\xi \\in [a,b]$ 使得 $g(\\xi) = 0$，即 $f(\\xi) = \\xi$。"
            ),
            "think_turn2_zh": (
                "定义辅助函数 g(x) = f(x) - x，分解为连续性、端点符号以及介值定理三个子目标，"
                "用窄目标 `have ... := by exact?` 搜索连续性引理并用 `linarith` 与 `aesop` 闭合。"
            ),
            "lean_proof_body": (
                "theorem pz_ch02_023 (a b : ℝ) (hab : a ≤ b) (f : ℝ → ℝ)\n"
                "  (hf_cont : ContinuousOn f (Set.Icc a b))\n"
                "  (hf_maps : ∀ x ∈ Set.Icc a b, f x ∈ Set.Icc a b) :\n"
                "  ∃ ξ ∈ Set.Icc a b, f ξ = ξ := by\n"
                "  have hg_cont : ContinuousOn (fun x => f x - x) (Set.Icc a b) := by exact?\n"
                "  have h0 : (0 : ℝ) ∈ Set.Icc (f b - b) (f a - a) := by\n"
                "    have ha := hf_maps a ⟨le_rfl, hab⟩\n"
                "    have hb := hf_maps b ⟨hab, le_rfl⟩\n"
                "    constructor <;> linarith [ha.1, hb.2]\n"
                "  obtain ⟨ξ, hξ, hval⟩ := intermediate_value_Icc' hab hg_cont h0\n"
                "  exact ⟨ξ, hξ, by linarith⟩"
            ),
            "tactic_tags": ["have", "exact?", "linarith", "obtain"],
            "broken_attempt_lean": (
                "theorem pz_ch02_023 (a b : ℝ) (hab : a ≤ b) (f : ℝ → ℝ)\n"
                "  (hf_cont : ContinuousOn f (Set.Icc a b))\n"
                "  (hf_maps : ∀ x ∈ Set.Icc a b, f x ∈ Set.Icc a b) :\n"
                "  ∃ ξ ∈ Set.Icc a b, f ξ = ξ := by\n"
                "  exact nonexistent_fixed_point_thm hab hf_cont hf_maps"
            ),
            "think_turn3_zh": (
                "编译器报错 `unknown identifier 'nonexistent_fixed_point_thm'`，不应臆造一步到位定理。"
                "改为构造辅助函数 g(x)=f(x)-x，先用 `have` + `exact?` 建立连续性，再调用 `intermediate_value_Icc'` 并用 `linarith` 闭合。"
            ),
            "repair_pattern": "unknown_lemma_to_have_exact_q",
        }
    return {
        "id": "wb_ch05_001",
        "book": "whitebook",
        "chapter": "wb_ch05",
        "nl_proof_zh": (
            "因为多项式 $f(x)$ 与 $g(x)$ 互素，由贝祖等式存在多项式 $u(x), v(x)$ 使得 "
            "$u(x)f(x) + v(x)g(x) = 1$。将矩阵 $A$ 代入该多项式恒等式，利用 $f(A) = O$ "
            "得到 $v(A)g(A) = I_n$ 且 $g(A)v(A) = I_n$，从而 $g(A)$ 可逆。"
        ),
        "think_turn2_zh": (
            "拆解互素条件 `hf_coprime_g` 得到贝祖多项式 `u, v`，用 `have` 对等式应用 `Polynomial.aeval A`，"
            "利用 `hf_zero` 化简得到乘积为单位阵，最后用 `isUnit_of_mul_eq_one` 闭合。"
        ),
        "lean_proof_body": (
            "theorem wb_ch05_001 (K : Type*) [Field K] (n : ℕ) (hn : n ≥ 1)\n"
            "  (f g : Polynomial K) (hf_coprime_g : IsCoprime f g)\n"
            "  (A : Matrix (Fin n) (Fin n) K) (hf_zero : Polynomial.aeval A f = 0) :\n"
            "  IsUnit (Polynomial.aeval A g) := by\n"
            "  obtain ⟨u, v, huv⟩ := hf_coprime_g\n"
            "  have h1 : Polynomial.aeval A (u * f + v * g) = 1 := by simp [huv]\n"
            "  have h2 : Polynomial.aeval A v * Polynomial.aeval A g = 1 := by simp_all\n"
            "  have h3 : Polynomial.aeval A g * Polynomial.aeval A v = 1 := by\n"
            "    have hcomm : v * g = g * v := mul_comm v g\n"
            "    aesop\n"
            "  exact isUnit_of_mul_eq_one_right _ _ h3"
        ),
        "tactic_tags": ["have", "obtain", "simp_all", "aesop"],
        "broken_attempt_lean": (
            "theorem wb_ch05_001 (K : Type*) [Field K] (n : ℕ) (hn : n ≥ 1)\n"
            "  (f g : Polynomial K) (hf_coprime_g : IsCoprime f g)\n"
            "  (A : Matrix (Fin n) (Fin n) K) (hf_zero : Polynomial.aeval A f = 0) :\n"
            "  IsUnit (Polynomial.aeval A g) := by\n"
            "  simp [hf_coprime_g, hf_zero]"
        ),
        "think_turn3_zh": (
            "直接 `simp` 无法自动展开 `IsCoprime` 的存在量词并构造逆矩阵。"
            "改为先 `obtain ⟨u, v, huv⟩ := hf_coprime_g`，通过 `have` 逐步代入 `Polynomial.aeval A` 并给出左右逆。"
        ),
        "repair_pattern": "bare_simp_to_obtain_have",
    }


class MockRepl:
    """Deterministic mock Lean 4 REPL matching `PersistentLeanRepl.check_statement`."""

    def __init__(self, responses: dict[str, tuple[bool, str]], delay_sec: float = 0.0) -> None:
        self.responses = responses
        self.delay_sec = delay_sec
        self.calls: list[tuple[str, bool, int]] = []
        self.closed = False

    def check_statement(self, code: str, *, allow_sorry: bool = True, timeout: int = 35) -> tuple[bool, str]:
        self.calls.append((code, allow_sorry, timeout))
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        for needle, resp in self.responses.items():
            if needle in code:
                return resp
        return False, "mock_unmatched_error"

    def close(self) -> None:
        self.closed = True


def test_zero_val_leakage_and_train_membership(tmp_path: Path) -> None:
    retriever = _make_mini_retriever()
    entry = _make_valid_entry("pz_ch02_023")

    # 1. Problem present in val.jsonl MUST ALWAYS fail (even with allow_partial=True)
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        build_micro_tactic_sft(
            [entry],
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids={"pz_ch02_023"},
            retriever=retriever,
            output_jsonl=tmp_path / "out.jsonl",
            mode="dry_build",
            allow_partial=True,
        )

    # 2. Problem absent from train.jsonl MUST fail
    unknown_entry = {**entry, "id": "pz_ch99_999"}
    with pytest.raises(ValueError, match="not found in train.jsonl"):
        build_micro_tactic_sft(
            [unknown_entry],
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids=set(),
            retriever=retriever,
            output_jsonl=tmp_path / "out.jsonl",
            mode="dry_build",
            allow_partial=True,
        )


def test_zero_nl_leakage_gate(tmp_path: Path) -> None:
    clean_nl = _make_valid_entry("pz_ch02_023")["nl_proof_zh"]
    assert check_nl_leakage(clean_nl) == []

    leaky_samples = [
        "先构造辅助函数，然后用 ```lean4\nsimp\n``` 完成。",
        "由定理得 theorem foo := by rfl。",
        "在头部加入 import Mathlib 后直接应用。",
        "这一步调用 exact? 搜索引理即可。",
        "用 aesop 和 linarith 闭合不等式。",
        "通过 simp_all 化简假设。",
        "由 Filter.Tendsto 的极限性质立得。",
        "利用 Matrix.det 的乘法性质可得。",
    ]
    for s in leaky_samples:
        assert check_nl_leakage(s), f"Expected leakage detection for: {s!r}"

    bad_entry = {**_make_valid_entry("pz_ch02_023"), "nl_proof_zh": "用 linarith 和 exact? 证明。"}
    with pytest.raises(RuntimeError, match="nl_leakage"):
        build_micro_tactic_sft(
            [bad_entry],
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids=set(),
            retriever=_make_mini_retriever(),
            output_jsonl=tmp_path / "out.jsonl",
            mode="dry_build",
            allow_partial=False,
        )
    report = json.loads((tmp_path / "verify_report.json").read_text(encoding="utf-8"))
    assert report["items"][0]["ok"] is False
    assert "nl_leakage" in report["items"][0]["err"]


def test_apply_question_mark_and_anti_cheat_gates(tmp_path: Path) -> None:
    assert has_forbidden_apply_q("theorem t : True := by\n  apply?\n")
    assert not has_forbidden_apply_q("theorem t : True := by\n  -- apply? in comment\n  exact?\n")
    assert not has_forbidden_apply_q("theorem t : True := by\n  /- apply? -/\n  exact trivial\n")

    # `apply?` inside proof body must be rejected
    entry_apply = _make_valid_entry("pz_ch02_023")
    entry_apply["lean_proof_body"] = entry_apply["lean_proof_body"].replace("exact?", "apply?")
    with pytest.raises(RuntimeError, match="forbidden_apply_question_mark"):
        build_micro_tactic_sft(
            [entry_apply],
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids=set(),
            retriever=_make_mini_retriever(),
            output_jsonl=tmp_path / "out_apply.jsonl",
            mode="dry_build",
        )

    # `sorry` inside proof body must be rejected via bind_and_validate_proof
    entry_sorry = _make_valid_entry("pz_ch02_023")
    entry_sorry["lean_proof_body"] = entry_sorry["lean_proof_body"].replace("exact?", "sorry")
    with pytest.raises(RuntimeError, match="bind_failed:banned_token"):
        build_micro_tactic_sft(
            [entry_sorry],
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids=set(),
            retriever=_make_mini_retriever(),
            output_jsonl=tmp_path / "out_sorry.jsonl",
            mode="dry_build",
        )


def test_dry_build_harness_alignment_and_cot_dataset_compatibility(tmp_path: Path) -> None:
    retriever = _make_mini_retriever()
    entries = [_make_valid_entry("pz_ch02_023"), _make_valid_entry("wb_ch05_001")]
    out_jsonl = tmp_path / "qwen3_micro_tactic_sft.jsonl"

    summary, report = build_micro_tactic_sft(
        entries,
        train_by_id=SAMPLE_TRAIN_ROWS,
        val_ids=set(),
        retriever=retriever,
        output_jsonl=out_jsonl,
        mode="dry_build",
        top_k=15,
        shuffle=False,
    )

    assert summary["mode"] == "dry_build"
    assert summary["verified_problems"] == 2
    assert summary["failed_problems"] == 0
    assert summary["verified_pass_rate"] == 1.0
    assert summary["total_dialogues"] == 6
    assert summary["by_task_type"] == {
        "turn2_with_refs": 2,
        "turn2_no_refs": 2,
        "turn3_real_repair": 2,
    }
    assert summary["problems_by_book"] == {"peizhuan": 1, "whitebook": 1}
    assert report["verified_problems"] == 2
    assert out_jsonl.with_suffix(".summary.json").exists()
    assert (tmp_path / "verify_report.json").exists()

    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 6

    # Check exact Harness template alignment on pz_ch02_023
    pz_rec = SAMPLE_TRAIN_ROWS["pz_ch02_023"]
    expected_u1 = TURN1_USER_TMPL.format(statement_zh=pz_rec["statement_zh"])
    expected_q2 = f"{pz_rec['lean_code'].strip()}\n{pz_rec['statement_zh']}\n{entries[0]['nl_proof_zh'][:1200]}"
    expected_refs_2 = format_retrieved_hits_bullets(retriever.retrieve(expected_q2, top_k=15))
    expected_u2_refs = TURN2_WITH_REFS_TMPL.format(
        lean_statement=pz_rec["lean_code"].strip(),
        retrieved_refs=expected_refs_2,
    )
    expected_u2_norefs = TURN2_USER_TMPL.format(lean_statement=pz_rec["lean_code"].strip())
    expected_q3 = f"{DRY_RUN_ERROR_PLACEHOLDER}\n{pz_rec['lean_code'].strip()}\n{pz_rec['statement_zh']}\n{entries[0]['nl_proof_zh'][:800]}"
    expected_refs_3 = format_retrieved_hits_bullets(retriever.retrieve(expected_q3, top_k=15))
    expected_u3_refs = TURN3_WITH_REFS_TMPL.format(
        compiler_error=DRY_RUN_ERROR_PLACEHOLDER,
        retrieved_refs=expected_refs_3,
    )

    t2_refs, t2_norefs, t3_rep = rows[0], rows[1], rows[2]
    assert t2_refs["task_type"] == "turn2_with_refs"
    assert [m["role"] for m in t2_refs["messages"]] == ["user", "assistant", "user", "assistant"]
    assert t2_refs["messages"][0]["content"] == expected_u1
    assert t2_refs["messages"][1]["content"] == entries[0]["nl_proof_zh"]
    assert t2_refs["messages"][2]["content"] == expected_u2_refs
    assert t2_refs["messages"][3]["content"].startswith("<think>\n")
    assert "```lean4\n" in t2_refs["messages"][3]["content"]

    assert t2_norefs["task_type"] == "turn2_no_refs"
    assert t2_norefs["messages"][2]["content"] == expected_u2_norefs

    assert t3_rep["task_type"] == "turn3_real_repair"
    assert [m["role"] for m in t3_rep["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert t3_rep["messages"][2]["content"] == expected_u2_refs
    assert t3_rep["messages"][3]["content"].startswith("```lean4\n")
    assert t3_rep["messages"][4]["content"] == expected_u3_refs
    assert DRY_RUN_ERROR_PLACEHOLDER in t3_rep["messages"][4]["content"]

    # Confirm emitted JSONL loads cleanly into CoTSFTDataset with require_cot=True
    tok = MockChatTokenizer()
    ds = CoTSFTDataset(rows, tok, max_len=4096, require_cot=True)
    assert len(ds) == 6
    assert ds.truncated_count == 0
    assert ds.skipped_empty_count == 0
    for sample in ds.samples:
        assert any(lbl == -100 for lbl in sample["labels"])
        assert any(lbl != -100 for lbl in sample["labels"])


def test_verify_repl_mode_real_errors_truncation_and_allow_partial(tmp_path: Path) -> None:
    long_err = "unknown identifier 'nonexistent_fixed_point_thm'\n" + ("E" * 2000)
    mock_repl = MockRepl(
        responses={
            # pz_ch02_023 valid proof passes, broken proof fails with >1500-char error
            "intermediate_value_Icc'": (True, ""),
            "nonexistent_fixed_point_thm": (False, long_err),
            # wb_ch05_001 valid proof fails REPL
            "isUnit_of_mul_eq_one_right": (False, "unknown identifier 'isUnit_of_mul_eq_one_right'"),
        }
    )

    entries = [_make_valid_entry("pz_ch02_023"), _make_valid_entry("wb_ch05_001")]
    out_jsonl = tmp_path / "verified.jsonl"

    # 1. Strict mode (allow_partial=False) raises RuntimeError AND still writes verify_report.json
    with pytest.raises(RuntimeError, match="1/2 exemplar"):
        build_micro_tactic_sft(
            entries,
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids=set(),
            retriever=_make_mini_retriever(),
            output_jsonl=out_jsonl,
            mode="verify_repl",
            repl=mock_repl,
            error_max_chars=1500,
            allow_partial=False,
        )
    strict_report = json.loads((tmp_path / "verify_report.json").read_text(encoding="utf-8"))
    assert strict_report["verified_problems"] == 1
    assert strict_report["failed_problems"] == 1
    assert strict_report["items"][0]["ok"] is True
    assert strict_report["items"][1]["ok"] is False
    assert "isUnit_of_mul_eq_one_right" in strict_report["items"][1]["err"]

    # 2. allow_partial=True skips failed wb_ch05_001 and emits pz_ch02_023 with real 1500-char truncated error
    summary, partial_report = build_micro_tactic_sft(
        entries,
        train_by_id=SAMPLE_TRAIN_ROWS,
        val_ids=set(),
        retriever=_make_mini_retriever(),
        output_jsonl=out_jsonl,
        mode="verify_repl",
        repl=mock_repl,
        error_max_chars=1500,
        allow_partial=True,
        shuffle=False,
    )
    assert summary["verified_problems"] == 1
    assert summary["failed_problems"] == 1
    assert summary["total_dialogues"] == 3
    assert summary["by_task_type"] == {
        "turn2_with_refs": 1,
        "turn2_no_refs": 1,
        "turn3_real_repair": 1,
    }
    assert len(partial_report["items"][0]["broken_err"]) == 1500
    assert all(allow_sorry is False for _, allow_sorry, _ in mock_repl.calls)

    emitted = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t3 = [d for d in emitted if d["task_type"] == "turn3_real_repair"][0]
    u3 = t3["messages"][4]["content"]
    assert "unknown identifier 'nonexistent_fixed_point_thm'" in u3
    assert DRY_RUN_ERROR_PLACEHOLDER not in u3
    assert len(long_err) > 1500 and ("E" * 1600) not in u3


def test_verify_repl_skips_turn3_if_broken_attempt_compiles_and_flags_slow_proof(tmp_path: Path) -> None:
    mock_repl = MockRepl(
        responses={
            "intermediate_value_Icc'": (True, ""),
            "nonexistent_fixed_point_thm": (True, ""),  # Unexpectedly compiles!
        },
        delay_sec=0.02,
    )
    out_jsonl = tmp_path / "slow.jsonl"
    summary, report = build_micro_tactic_sft(
        [_make_valid_entry("pz_ch02_023")],
        train_by_id=SAMPLE_TRAIN_ROWS,
        val_ids=set(),
        retriever=_make_mini_retriever(),
        output_jsonl=out_jsonl,
        mode="verify_repl",
        repl=mock_repl,
        max_proof_sec=0.005,
        strict_max_proof_sec=False,
        shuffle=False,
    )
    assert summary["verified_problems"] == 1
    assert summary["total_dialogues"] == 2
    assert "turn3_real_repair" not in summary["by_task_type"]
    assert report["items"][0]["broken_status"] == "unexpectedly_compiled"
    assert report["items"][0]["exceeded_max_proof_sec"] is True

    # With strict_max_proof_sec=True, slow proof is rejected
    with pytest.raises(RuntimeError, match="exceeded_max_proof_sec"):
        build_micro_tactic_sft(
            [_make_valid_entry("pz_ch02_023")],
            train_by_id=SAMPLE_TRAIN_ROWS,
            val_ids=set(),
            retriever=_make_mini_retriever(),
            output_jsonl=out_jsonl,
            mode="verify_repl",
            repl=mock_repl,
            max_proof_sec=0.005,
            strict_max_proof_sec=True,
        )


def test_cli_dry_build_with_raw_dir(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "micro_tactic_analysis_raw.json").write_text(
        json.dumps([_make_valid_entry("pz_ch02_023")], ensure_ascii=False),
        encoding="utf-8",
    )
    (raw_dir / "micro_tactic_algebra_raw.json").write_text(
        json.dumps([_make_valid_entry("wb_ch05_001")], ensure_ascii=False),
        encoding="utf-8",
    )

    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in SAMPLE_TRAIN_ROWS.values()) + "\n",
        encoding="utf-8",
    )
    val_p = tmp_path / "val.jsonl"
    val_p.write_text(
        json.dumps({"id": "wb_ch02_015", "statement_zh": "val", "lean_code": "theorem wb_ch02_015 : True := by sorry"})
        + "\n",
        encoding="utf-8",
    )

    idx_p = tmp_path / "declarations.jsonl"
    idx_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in _make_mini_retriever().records) + "\n",
        encoding="utf-8",
    )
    out_p = tmp_path / "out" / "micro.jsonl"

    rc = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--dry-build",
            "--train-jsonl",
            str(train_p),
            "--val-jsonl",
            str(val_p),
            "--retriever-index",
            str(idx_p),
            "--output",
            str(out_p),
        ]
    )
    assert rc == 0
    assert out_p.exists()
    assert out_p.with_suffix(".summary.json").exists()
    assert (out_p.parent / "verify_report.json").exists()
    loaded = load_raw_exemplars(
        [raw_dir / "micro_tactic_analysis_raw.json", raw_dir / "micro_tactic_algebra_raw.json"]
    )
    assert len(loaded) == 2
