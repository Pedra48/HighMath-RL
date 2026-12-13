"""Comprehensive unit and integration tests for the shared Lean 4 v4.9.0 package (`lean/`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import urllib.request

import pytest

import lean
from lean.parser import (
    BANNED_RE,
    bind_and_validate_proof,
    ensure_header,
    extract_fenced_blocks,
    extract_gt_header,
    extract_last_lean_block,
    extract_theorem_signature,
    has_reasoning_trace,
    strip_comments,
)
from lean.repl import (
    DEFAULT_HEADER,
    PersistentLeanRepl,
    ReplPool,
    create_repl_http_server,
    ensure_sorry_ending,
    make_trivial_probe,
    strip_standard_imports,
)
from lean.retriever import DEFAULT_INDEX_PATH, MathlibRetriever

REPO_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_GT_BIGOPS = """import Mathlib
import Aesop

set_option maxHeartbeats 0

open BigOperators Real Nat Topology Rat

set_option maxHeartbeats 0

open BigOperators Real Nat Topology Rat

theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by sorry
"""

SAMPLE_GT_LET = """import Mathlib
import Aesop

set_option maxHeartbeats 0

open BigOperators Real Nat Topology Rat

theorem wb_ch01_010 (n : ℕ) (hn : n ≥ 1) (K : Type*) [Field K] (A : Matrix (Fin n) (Fin n) K) :
  let f : Polynomial K := Matrix.charpoly A
  f.degree = n ∧
  f.leadingCoeff = 1 ∧
  f.coeff (n - 1) = -(Matrix.trace A) := by sorry
"""


def _load_val_theorems() -> dict[str, dict]:
    """Load real val.jsonl records from HighMath-RL splits."""
    path = REPO_ROOT / "datasets" / "splits" / "val.jsonl"
    if path.exists():
        rows = [
            json.loads(ln)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        return {r["id"]: r for r in rows}
    return {}


def test_package_thin_exports_and_setup_script() -> None:
    assert "bind_and_validate_proof" in lean.__all__
    assert "PersistentLeanRepl" in lean.__all__
    assert "MathlibRetriever" in lean.__all__

    setup_sh = REPO_ROOT / "lean" / "setup_lean49.sh"
    assert setup_sh.exists()
    assert os.access(setup_sh, os.X_OK), "setup_lean49.sh must be executable (chmod +x)"
    content = setup_sh.read_text(encoding="utf-8")
    assert "leanprover/lean4:v4.9.0" in content
    assert '"https://github.com/leanprover-community/mathlib4.git" @ "v4.9.0"' in content
    assert "require REPL from git" in content
    assert '"https://github.com/leanprover-community/repl.git" @ "v4.9.0"' in content


def test_strip_comments_line_block_and_nested() -> None:
    raw = """
import Mathlib -- sorry in line comment is fine
/- block comment with sorry and axiom -/
/- outer /- deeply nested sorry & admit -/ still comment -/
theorem clean_thm (n : ℕ) : n = n := by
  -- do not use sorry
  rfl
"""
    stripped = strip_comments(raw)
    assert BANNED_RE.search(stripped) is None
    assert "theorem clean_thm" in stripped
    assert "rfl" in stripped


def test_indented_fences_and_think_extraction() -> None:
    response = """<think>
Let us draft the problem first:
```lean4
theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by sorry
```
Wait, `Finset.sum_const` and `Finset.card_range` simplify this directly via `simp`.
</think>

### Proof Plan
1. Apply `Finset.sum_const` over `Finset.range n` so the sum becomes `(Finset.range n).card • 1`.
2. Simplify using `Finset.card_range`.

  - Final formal proof (indented inside list item):
    ```lean4
    import Mathlib

    theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by
      simp
    ```
"""
    blocks = extract_fenced_blocks(response.split("</think>", 1)[1])
    assert len(blocks) == 1
    lang, code = blocks[0]
    assert lang == "lean4"
    assert code.startswith("import Mathlib"), "Common indentation should be cleanly dedented"

    extracted = extract_last_lean_block(response)
    assert "sorry" not in extracted
    assert "theorem sum_const_one" in extracted
    assert extracted.splitlines()[0] == "import Mathlib"


def test_unclosed_truncated_think_returns_no_code_block() -> None:
    truncated = """<think>
We want to prove:
```lean4
theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by sorry
```
Still thinking when max_tokens hit..."""
    assert extract_last_lean_block(truncated) == ""
    bound, reason = bind_and_validate_proof(truncated, SAMPLE_GT_BIGOPS)
    assert bound is None
    assert reason == "no_code_block"


def test_header_deduplication_and_injection() -> None:
    gt_header = extract_gt_header(SAMPLE_GT_BIGOPS, "sum_const_one")
    assert gt_header.count("set_option maxHeartbeats 0") == 1
    assert gt_header.count("open BigOperators Real Nat Topology Rat") == 1

    # Candidate omitted `import Aesop`, `set_option maxHeartbeats 0`, and `open BigOperators ...`
    cand_missing_header = """```lean4
import Mathlib

lemma helper_zero : (0 : ℕ) = 0 := rfl

theorem sum_const_one (n : ℕ) :
    ∑ k in Finset.range n, (1 : ℕ) = n := by
  -- sorry inside comment is allowed!
  /- nested /- sorry -/ comment allowed too -/
  simp
```"""
    bound, reason = bind_and_validate_proof(cand_missing_header, SAMPLE_GT_BIGOPS)
    assert reason == "ok"
    assert bound is not None
    lines = [ln.strip() for ln in bound.splitlines() if ln.strip()]
    # All imports must remain strictly at the very top of the Lean file
    assert lines[0] == "import Mathlib"
    assert lines[1] == "import Aesop"
    assert "set_option maxHeartbeats 0" in bound
    assert "open BigOperators Real Nat Topology Rat" in bound
    assert "lemma helper_zero" in bound
    # Directives must appear before helper_zero and theorem
    assert bound.index("open BigOperators") < bound.index("lemma helper_zero")


@pytest.mark.parametrize(
    "cheat_snippet",
    [
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by sorry",
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by admit",
        "axiom magic : ∀ n : ℕ, ∑ k in Finset.range n, (1 : ℕ) = n\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := magic n",
        "unsafe def loop : False := loop\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp",
        "partial def bad (n : ℕ) : ℕ := bad n\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp",
        '@[extern "c_cheat"] opaque c_ax : False\n'
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := c_ax.elim",
        "def f : Prop := True\n@[implemented_by f] def g : Prop := False\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp",
    ],
)
def test_anti_cheat_rejects_all_banned_tokens(cheat_snippet: str) -> None:
    bound, reason = bind_and_validate_proof(cheat_snippet, SAMPLE_GT_BIGOPS)
    assert bound is None
    assert reason == "banned_token"


@pytest.mark.parametrize(
    "weakened_candidate",
    [
        # Weakened conclusion to True
        "theorem sum_const_one (n : ℕ) : True := by trivial",
        # Added extra hypothesis
        "theorem sum_const_one (n : ℕ) (h_extra : n = 0) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp [h_extra]",
        # Altered constant in conclusion
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n + 0 := by simp",
        # Different theorem with unrelated statement
        "theorem unrelated_thm (n : ℕ) : n = n := by rfl",
        # Sneaky top-level `variable (h : False)` mutating target signature
        "variable (h_cheat : False)\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := h_cheat.elim",
        # Sneaky enclosing namespace changing qualified theorem name
        "namespace FakeScope\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp\n"
        "end FakeScope",
    ],
)
def test_anti_cheat_rejects_weakened_or_tampered_signatures(weakened_candidate: str) -> None:
    bound, reason = bind_and_validate_proof(weakened_candidate, SAMPLE_GT_BIGOPS)
    assert bound is None
    assert reason == "sig_mismatch"


def test_let_binding_inside_theorem_signature_prevents_post_let_weakening() -> None:
    sig = extract_theorem_signature(SAMPLE_GT_LET)
    assert sig is not None
    name, norm_sig = sig
    assert name == "wb_ch01_010"
    assert "Matrix.trace A" in norm_sig, "Signature parser must not stop early at `let f := ...`"

    # Cheater keeps `let f : Polynomial K := Matrix.charpoly A` identical but weakens conclusion to `True`
    cheater_post_let = """```lean4
theorem wb_ch01_010 (n : ℕ) (hn : n ≥ 1) (K : Type*) [Field K] (A : Matrix (Fin n) (Fin n) K) :
  let f : Polynomial K := Matrix.charpoly A
  True := by
  trivial
```"""
    bound, reason = bind_and_validate_proof(cheater_post_let, SAMPLE_GT_LET)
    assert bound is None
    assert reason == "sig_mismatch"

    # Honest proof keeping full `let` + 3-part conjunction
    honest_let = """```lean4
theorem wb_ch01_010 (n : ℕ) (hn : n ≥ 1) (K : Type*) [Field K] (A : Matrix (Fin n) (Fin n) K) :
  let f : Polynomial K := Matrix.charpoly A
  f.degree = n ∧ f.leadingCoeff = 1 ∧ f.coeff (n - 1) = -(Matrix.trace A) := by
  simp
```"""
    bound_ok, reason_ok = bind_and_validate_proof(honest_let, SAMPLE_GT_LET)
    assert reason_ok == "ok"
    assert bound_ok is not None


def test_has_reasoning_trace_cot_enforcement() -> None:
    bare_fenced = """```lean4
import Mathlib

theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by
  simp
```"""
    assert has_reasoning_trace(bare_fenced) is False

    raw_unfenced_with_comments = """import Mathlib
-- This is a long Lean comment inside raw code that is over forty characters long.
theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp
"""
    assert has_reasoning_trace(raw_unfenced_with_comments) is False

    tiny_think = "<think>too short</think>\n" + bare_fenced
    assert has_reasoning_trace(tiny_think) is False

    two_code_blocks_no_prose = (
        "```lean4\nlemma h : True := trivial\n```\n\n" + bare_fenced
    )
    assert has_reasoning_trace(two_code_blocks_no_prose) is False

    valid_think = (
        "<think>We use Finset.sum_const to evaluate the sum of 1 over Finset.range n, "
        "which reduces directly to Finset.card_range n = n.</think>\n" + bare_fenced
    )
    assert has_reasoning_trace(valid_think) is True

    valid_proof_plan = (
        "### Detailed Proof Plan\n"
        "By `Finset.sum_const` and `Finset.card_range`, summing the constant `1` over "
        "`Finset.range n` yields `n • 1 = n`.\n\n" + bare_fenced
    )
    assert has_reasoning_trace(valid_proof_plan) is True


def test_repl_helpers_and_http_server_roundtrip() -> None:
    body, ok = strip_standard_imports(DEFAULT_HEADER + "\ntheorem t : True := by trivial")
    assert ok is True
    assert "import Mathlib" not in body
    assert "open BigOperators" in body

    _, bad_ok = strip_standard_imports("import UnknownExternalPkg\ntheorem t : True := by trivial")
    assert bad_ok is False

    skel = ensure_sorry_ending("theorem t : True := by")
    assert skel.endswith("sorry")
    skel_with_comment = ensure_sorry_ending("-- no sorry yet\ntheorem t : True :=")
    assert skel_with_comment.endswith(":= by sorry")

    probe = make_trivial_probe("theorem t (n : ℕ) : n + 0 = n := by sorry")
    assert "sorry" not in probe
    assert "first |" in probe
    assert "aesop" in probe
    assert "simp" in probe

    # Test incremental JSON raw_decode buffer handling on PersistentLeanRepl without spawning Lean
    dummy = object.__new__(PersistentLeanRepl)
    dummy._buf = bytearray(b'noise {"env": 0, "messages": []}\n\n{"env": 1}')
    first = dummy._pop_json_from_buf()
    second = dummy._pop_json_from_buf()
    assert first == {"env": 0, "messages": []}
    assert second == {"env": 1}
    assert dummy._pop_json_from_buf() is None

    # Test ReplPool + HTTP /health & /verify endpoints on localhost ephemeral port
    class _MockReplWorker:
        def __init__(self, mathlib_dir: str, lake_bin: str, shard_id: int = 0) -> None:
            self.shard_id = shard_id

        def check_statement(
            self, code: str, *, allow_sorry: bool = True, timeout: int = 35
        ) -> tuple[bool, str]:
            if "sorry" in strip_comments(code) and not allow_sorry:
                return False, "contains sorry"
            if "theorem" not in strip_comments(code):
                return False, "missing theorem declaration"
            return True, ""

        def close(self) -> None:
            pass

    pool = ReplPool(2, "/tmp/mock_mathlib", "/tmp/mock_lake", repl_factory=_MockReplWorker)
    server, _ = create_repl_http_server(host="127.0.0.1", port=0, pool=pool)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["free_workers"] == 2

        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/verify",
            data=json.dumps(
                {"code": "theorem t : True := by trivial", "allow_sorry": False, "timeout": 10}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp:
            res_ok = json.loads(resp.read().decode("utf-8"))
            assert res_ok["ok"] is True
            assert res_ok["error"] == ""

        req_fail = urllib.request.Request(
            f"http://127.0.0.1:{port}/verify",
            data=json.dumps(
                {"code": "theorem t : True := by sorry", "allow_sorry": False, "timeout": 10}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_fail, timeout=5) as resp:
            res_fail = json.loads(resp.read().decode("utf-8"))
            assert res_fail["ok"] is False
            assert "sorry" in res_fail["error"]
    finally:
        server.shutdown()
        server.server_close()
        pool.close()


def test_real_mathlib_retriever_on_val_theorems() -> None:
    assert DEFAULT_INDEX_PATH.exists(), f"Expected built index at {DEFAULT_INDEX_PATH}"
    retriever = MathlibRetriever.build_or_load(DEFAULT_INDEX_PATH)
    assert retriever.n_docs >= 30000

    val_rows = _load_val_theorems()

    # 1. wb_ch03_020 -> Submodule.exists_isCompl
    wb_03_020_query = (
        val_rows["wb_ch03_020"]["lean_code"]
        if "wb_ch03_020" in val_rows
        else (
            "theorem wb_ch03_020 (K : Type*) [Field K] (V : Type*) [AddCommGroup V] [Module K V] "
            "[FiniteDimensional K V] (U : Submodule K V) : "
            "∃ W : Submodule K V, U ⊔ W = ⊤ ∧ U ⊓ W = ⊥ := by sorry"
        )
    )
    hits_submod = retriever.retrieve(wb_03_020_query, top_k=15)
    assert len(hits_submod) == 15
    required_keys = {"full_name", "kind", "signature", "module", "docstring", "score"}
    assert all(required_keys.issubset(h.keys()) for h in hits_submod)
    submod_names = [h["full_name"] for h in hits_submod]
    assert "Submodule.exists_isCompl" in submod_names[:5]

    # 2. wb_ch02_015 -> Matrix.adjugate_adjugate
    wb_02_015_query = (
        val_rows["wb_ch02_015"]["lean_code"]
        if "wb_ch02_015" in val_rows
        else (
            "theorem wb_ch02_015 (n : ℕ) (hn : n > 2) (A : Matrix (Fin n) (Fin n) ℂ) : "
            "Matrix.adjugate (Matrix.adjugate A) = (Matrix.det A) ^ (n - 2) • A := by sorry"
        )
    )
    hits_adj = retriever.retrieve(wb_02_015_query, top_k=15)
    adj_names = [h["full_name"] for h in hits_adj]
    assert "Matrix.adjugate_adjugate" in adj_names[:5]

    # 3. pz_ch01_019 -> tendsto_iff_tendsto_subseq_of_monotone
    pz_01_019_query = (
        val_rows["pz_ch01_019"]["lean_code"]
        if "pz_ch01_019" in val_rows
        else (
            "theorem pz_ch01_019 (a : ℕ → ℝ) (h_mono : Monotone a) "
            "(n : ℕ → ℕ) (h_subseq : StrictMono n) "
            "(a_limit : ℝ) (h_conv : Filter.Tendsto (a ∘ n) Filter.atTop (nhds a_limit)) : "
            "Filter.Tendsto a Filter.atTop (nhds a_limit) := by sorry"
        )
    )
    hits_mono = retriever.retrieve(pz_01_019_query, top_k=15)
    mono_names = [h["full_name"] for h in hits_mono]
    assert "tendsto_iff_tendsto_subseq_of_monotone" in mono_names[:5]

    # Domain filtering and prompt formatting
    linalg_only = retriever.retrieve(wb_02_015_query, top_k=10, domains=("LinearAlgebra", "Data/Matrix"))
    assert linalg_only
    assert all(
        h["module"].startswith(("Mathlib.LinearAlgebra", "Mathlib.Data.Matrix"))
        for h in linalg_only
    )

    formatted = retriever.format_for_prompt(hits_adj[:3])
    assert "Matrix.adjugate_adjugate" in formatted
    assert "Mathlib.LinearAlgebra.Matrix.Adjugate" in formatted


def test_prompt_opened_think_stripping_and_unclosed_guard() -> None:
    # Case 1: Qwen3 `enable_thinking=True` output has orphan `</think>` (no opening `<think>`).
    qwen_out = (
        "Draft inside thought:\n"
        "```lean4\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by sorry\n"
        "```\n"
        "</think>\n\n"
        "```lean4\n"
        "import Mathlib\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by\n"
        "  simp\n"
        "```"
    )
    extracted = extract_last_lean_block(qwen_out)
    assert "sorry" not in extracted
    assert "simp" in extracted
    bound, reason = bind_and_validate_proof(qwen_out, SAMPLE_GT_BIGOPS)
    assert reason == "ok" and bound is not None

    # Case 2: Orphan `</think>` followed by NO Lean block must NOT fall back to draft inside thought.
    qwen_no_final_code = (
        "Draft inside thought:\n"
        "```lean4\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp\n"
        "```\n"
        "</think>\n"
        "Sorry, I could not finish."
    )
    assert extract_last_lean_block(qwen_no_final_code) == ""
    bound_none, reason_none = bind_and_validate_proof(qwen_no_final_code, SAMPLE_GT_BIGOPS)
    assert bound_none is None and reason_none == "no_code_block"

    # Case 3: Unclosed prompt-opened thought (truncated before `</think>`, no `<think>` in output).
    unclosed_prompt_think = (
        "Still reasoning...\n"
        "```lean4\n"
        "theorem sum_const_one (n : ℕ) : ∑ k in Finset.range n, (1 : ℕ) = n := by simp\n"
        "```\n"
        "Let me double check..."
    )
    assert extract_last_lean_block(unclosed_prompt_think, prompt_opened_think=True) == ""
    b_unclosed, r_unclosed = bind_and_validate_proof(
        unclosed_prompt_think, SAMPLE_GT_BIGOPS, prompt_opened_think=True
    )
    assert b_unclosed is None and r_unclosed == "no_code_block"

    # Default `prompt_opened_think=False` still accepts raw responses without any think tags.
    b_raw, r_raw = bind_and_validate_proof(unclosed_prompt_think, SAMPLE_GT_BIGOPS)
    assert r_raw == "ok" and b_raw is not None


def test_repl_error_truncation_limit_2000() -> None:
    dummy = object.__new__(PersistentLeanRepl)
    dummy.env_id = 0
    long_err = ("x" * 1600) + " GOAL_TAIL_MARKER " + ("y" * 600)
    dummy._send = lambda payload, timeout=35: {  # type: ignore[method-assign]
        "messages": [{"severity": "error", "data": long_err}]
    }
    ok, err = dummy.check_statement("theorem t : True := by trivial", allow_sorry=False, timeout=10)
    assert ok is False
    assert len(err) == 2000
    assert "GOAL_TAIL_MARKER" in err

