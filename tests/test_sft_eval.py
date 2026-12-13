"""Comprehensive CPU-only pytest suite for Stage-2 CoT-SFT (`sft/`) and Stage-4 Eval (`eval/`).

Mocks vLLM, API endpoints, and Lean 4 REPL processes so all invariants and state machines run
deterministically in <2s with zero GPU or network calls.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tarfile
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from eval.evaluate import (
    COMPILE_ERR_SUBBUCKETS,
    TAXONOMY_BUCKETS,
    classify_compile_error,
    classify_result_bucket,
    detect_and_configure_blackwell_vllm,
    pass_at_k,
    run_chunked_generation,
    run_evaluation,
    summarize_verified_records,
)
from sft.dataset import (
    CoTSFTDataset,
    LengthBucketBatchSampler,
    PadCollator,
    apply_chat_preserving_cot,
)
from sft.synthesize_cot import (
    build_distillation_prompt,
    build_self_correction_prompt,
    synthesize_cot_dataset,
)
from sft.train_lora import (
    build_filtered_training_arguments,
    filter_training_args_kwargs,
    merge_lora_with_interpolation,
    resolve_training_device,
    save_compact_bf16_lora,
)

SAMPLE_GT_1 = """import Mathlib
import Aesop

set_option maxHeartbeats 0

open BigOperators Real Nat Topology Rat

theorem pz_ch01_019 (a : ℕ → ℝ) (h_mono : Monotone a)
  (n : ℕ → ℕ) (h_subseq : StrictMono n)
  (a_limit : ℝ) (h_conv : Filter.Tendsto (a ∘ n) Filter.atTop (nhds a_limit)) :
  Filter.Tendsto a Filter.atTop (nhds a_limit) := by sorry"""

SAMPLE_GT_2 = """import Mathlib

open BigOperators Matrix

theorem wb_ch02_015 (n : ℕ) (A : Matrix (Fin n) (Fin n) ℝ) :
  A.transpose.transpose = A := by sorry"""

SAMPLE_GT_3 = """import Mathlib

theorem alg_demo_003 (x y : ℝ) (h : x = y) :
  x + 1 = y + 1 := by sorry"""


class MockChatTokenizer:
    """Deterministic word/symbol tokenizer with ChatML formatting for testing `-100` label masking."""

    def __init__(self, *, preopen_think_on_gen: bool = False, inject_empty_think: bool = False) -> None:
        self.preopen_think_on_gen = preopen_think_on_gen
        self.inject_empty_think = inject_empty_think
        self.eos_token = "<|im_end|>"
        self.pad_token = "<|pad|>"
        self._vocab: dict[str, int] = {self.pad_token: 0, self.eos_token: 1}
        self._inv_vocab: dict[int, str] = {0: self.pad_token, 1: self.eos_token}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> str:
        if kwargs.get("enable_thinking", True) is False:
            raise AssertionError("Disabling thinking mode is forbidden!")
        assert not tokenize
        parts: list[str] = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "assistant" and self.inject_empty_think and "<think>" not in content:
                content = f"<think>\n\n</think>\n\n{content}"
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            suffix = "<|im_start|>assistant\n<think>\n" if self.preopen_think_on_gen else "<|im_start|>assistant\n"
            parts.append(suffix)
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens = re.findall(r"<\|im_start\|>|<\|im_end\|>|</?think>|\S+|\n", text)
        ids: list[int] = []
        for tok in tokens:
            if tok not in self._vocab:
                idx = len(self._vocab)
                self._vocab[tok] = idx
                self._inv_vocab[idx] = tok
            ids.append(self._vocab[tok])
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for idx in ids:
            tok = self._inv_vocab.get(idx, "")
            if out and tok != "\n" and out[-1] != "\n":
                out.append(" ")
            out.append(tok)
        return "".join(out)


class MockMathlibRetriever:
    """Lightweight deterministic mock matching `lean.retriever.MathlibRetriever` interface."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 15,
        domains: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        self.queries.append(query)
        return [
            {
                "full_name": "tendsto_nhds_of_mono_of_tendsto_subseq",
                "kind": "theorem",
                "signature": "theorem Monotone.tendsto_nhds_of_tendsto_subseq (ha : Monotone a) ...",
                "module": "Mathlib.Topology.Order.MonotoneConvergence",
                "docstring": "A monotone sequence with a convergent subsequence converges to the same limit.",
                "score": 12.5,
            }
        ][:top_k]

    def format_for_prompt(self, hits: list[dict[str, Any]]) -> str:
        return "\n".join(f"- `{h['full_name']}` ({h['module']}): `{h['signature']}`" for h in hits)


# ---------------------------------------------------------------------------
# 1. CoTSFTDataset Invariant 3 & Label Masking Tests
# ---------------------------------------------------------------------------


def test_cotsft_dataset_rejects_code_only_and_short_think_samples() -> None:
    tok = MockChatTokenizer()

    bare_fenced_row = {
        "id": "bare_code_01",
        "messages": [
            {"role": "user", "content": "Prove theorem alg_demo_003"},
            {
                "role": "assistant",
                "content": "```lean4\nimport Mathlib\ntheorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by linarith\n```",
            },
        ],
    }
    with pytest.raises(ValueError, match="reasoning trace"):
        CoTSFTDataset([bare_fenced_row], tok, max_len=2048, require_cot=True)

    empty_think_row = {
        "id": "empty_think_02",
        "messages": [
            {"role": "user", "content": "Prove theorem alg_demo_003"},
            {
                "role": "assistant",
                "content": "<think>   </think>\n```lean4\nimport Mathlib\ntheorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by linarith\n```",
            },
        ],
    }
    with pytest.raises(ValueError, match="reasoning trace"):
        CoTSFTDataset([empty_think_row], tok, max_len=2048, require_cot=True)

    short_plan_row = {
        "id": "short_plan_03",
        "messages": [
            {"role": "user", "content": "Prove theorem alg_demo_003"},
            {
                "role": "assistant",
                "content": "Quick proof:\n```lean4\nimport Mathlib\ntheorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by linarith\n```",
            },
        ],
    }
    with pytest.raises(ValueError, match="reasoning trace"):
        CoTSFTDataset([short_plan_row], tok, max_len=2048, require_cot=True)


def test_cotsft_dataset_accepts_think_and_proof_plan_and_masks_only_prompt() -> None:
    # Pre-opening `<think>` on generation prompt simulates Qwen3 templates: `<think>` must STILL stay in labels!
    tok = MockChatTokenizer(preopen_think_on_gen=True, inject_empty_think=True)

    think_assistant = (
        "<think>\n"
        "We need to show x + 1 = y + 1 given h : x = y over real numbers.\n"
        "Rewriting x with y via `rw [h]` immediately reduces both sides to y + 1.\n"
        "</think>\n\n"
        "```lean4\n"
        "import Mathlib\n"
        "theorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by\n"
        "  rw [h]\n"
        "```"
    )
    plan_assistant = (
        "### Proof Plan\n"
        "1. Observe that matrix transposition is an involution entry-by-entry.\n"
        "2. Apply `Matrix.transpose_transpose` (or `rfl`) directly to close the goal.\n\n"
        "```lean4\n"
        "import Mathlib\n"
        "open BigOperators Matrix\n"
        "theorem wb_ch02_015 (n : ℕ) (A : Matrix (Fin n) (Fin n) ℝ) : A.transpose.transpose = A := by\n"
        "  exact Matrix.transpose_transpose A\n"
        "```"
    )

    rows = [
        {
            "id": "cot_think",
            "messages": [
                {"role": "user", "content": "UNIQUE_USER_MARKER_ALPHA Prove alg_demo_003"},
                {"role": "assistant", "content": think_assistant},
            ],
        },
        {
            "id": "cot_plan",
            "messages": [
                {"role": "user", "content": "UNIQUE_USER_MARKER_BETA Prove wb_ch02_015"},
                {"role": "assistant", "content": plan_assistant},
            ],
        },
    ]

    ds = CoTSFTDataset(rows, tok, max_len=2048, require_cot=True)
    assert len(ds) == 2

    # Verify sample 0 (`<think>` format): user prompt masked with -100, `<think>` and code supervised
    s0 = ds[0]
    assert len(s0["input_ids"]) == len(s0["labels"]) == len(s0["attention_mask"])
    supervised_0 = [tid for tid in s0["labels"] if tid != -100]
    decoded_0 = tok.decode(supervised_0)
    assert "UNIQUE_USER_MARKER_ALPHA" not in decoded_0
    assert "<think>" in decoded_0
    assert "Rewriting" in decoded_0
    assert "</think>" in decoded_0
    assert "alg_demo_003" in decoded_0

    # Verify sample 1 (`### Proof Plan` format): bogus empty `<think></think>` stripped, Proof Plan supervised
    s1 = ds[1]
    supervised_1 = [tid for tid in s1["labels"] if tid != -100]
    decoded_1 = tok.decode(supervised_1)
    assert "UNIQUE_USER_MARKER_BETA" not in decoded_1
    assert "###" in decoded_1 and "Proof" in decoded_1 and "Plan" in decoded_1
    assert "<think>" not in decoded_1
    assert "transpose_transpose" in decoded_1

    # Verify PadCollator pads to multiple of 8 with -100 on labels and 0 on attention_mask
    collator = PadCollator(pad_token_id=tok.pad_token_id, pad_to_multiple_of=8)
    batch = collator([s0, s1])
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] % 8 == 0
    shorter_len = min(len(s0["input_ids"]), len(s1["input_ids"]))
    shorter_row = 0 if len(s0["input_ids"]) == shorter_len else 1
    if batch["input_ids"].shape[1] > shorter_len:
        assert torch.all(batch["labels"][shorter_row, shorter_len:] == -100)
        assert torch.all(batch["attention_mask"][shorter_row, shorter_len:] == 0)


# ---------------------------------------------------------------------------
# 2. LengthBucketBatchSampler Coverage & Epoch Determinism
# ---------------------------------------------------------------------------


def test_length_bucket_batch_sampler_exact_coverage_no_duplicates() -> None:
    lengths = [(i * 37) % 1500 + 64 for i in range(173)]
    sampler = LengthBucketBatchSampler(lengths, batch_size=8, seed=123)

    assert len(sampler) == math.ceil(173 / 8)

    epoch0_batches = list(sampler)
    flat0 = [idx for b in epoch0_batches for idx in b]
    assert len(flat0) == 173
    assert set(flat0) == set(range(173))
    assert all(1 <= len(b) <= 8 for b in epoch0_batches)
    # Within each full batch, lengths must be monotonically non-increasing
    for b in epoch0_batches:
        b_lens = [lengths[i] for i in b]
        assert b_lens == sorted(b_lens, reverse=True)

    epoch1_batches = list(sampler)
    flat1 = [idx for b in epoch1_batches for idx in b]
    assert len(flat1) == 173
    assert set(flat1) == set(range(173))
    assert flat0 != flat1


# ---------------------------------------------------------------------------
# 3. LoRA Weight Interpolation, BF16 Compact Archive, and TrainingArgs Filter
# ---------------------------------------------------------------------------


def test_merge_lora_with_interpolation_exact_math() -> None:
    # 1) Separate base_model (theta_0) and sft_model (theta_sft)
    base = nn.Sequential(nn.Linear(6, 4, bias=True), nn.Linear(4, 2, bias=False))
    sft = nn.Sequential(nn.Linear(6, 4, bias=True), nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        base[0].weight.fill_(2.0)
        base[0].bias.fill_(-1.0)
        base[1].weight.fill_(4.0)

        sft[0].weight.fill_(12.0)
        sft[0].bias.fill_(9.0)
        sft[1].weight.fill_(-6.0)

    merged = merge_lora_with_interpolation(base, sft, alpha=0.7)
    # (1 - 0.7) * 2 + 0.7 * 12 = 0.6 + 8.4 = 9.0
    assert torch.allclose(merged[0].weight, torch.full_like(merged[0].weight, 9.0), atol=1e-6)
    # (1 - 0.7) * (-1) + 0.7 * 9 = -0.3 + 6.3 = 6.0
    assert torch.allclose(merged[0].bias, torch.full_like(merged[0].bias, 6.0), atol=1e-6)
    # (1 - 0.7) * 4 + 0.7 * (-6) = 1.2 - 4.2 = -3.0
    assert torch.allclose(merged[1].weight, torch.full_like(merged[1].weight, -3.0), atol=1e-6)
    # Input models remain uncorrupted
    assert torch.allclose(base[0].weight, torch.full_like(base[0].weight, 2.0))
    assert torch.allclose(sft[0].weight, torch.full_like(sft[0].weight, 12.0))

    # 2) Mock PEFT wrapper mutating `base_layer.weight` in-place inside `merge_and_unload()`
    class _MockLoraLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = nn.Linear(4, 3, bias=False)
            self.lora_A = nn.Parameter(torch.ones(2, 4))
            self.lora_B = nn.Parameter(torch.ones(3, 2))
            with torch.no_grad():
                self.base_layer.weight.fill_(10.0)

    class _MockPeftModel(nn.Module):
        def __init__(self, wrapped: _MockLoraLayer) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = wrapped

        def merge_and_unload(self) -> nn.Module:
            # Simulates PEFT adding Delta_W = +5.0 directly into base_layer.weight and unwrapping
            unwrapped = nn.Module()
            lin = self.base_model.model.base_layer
            with torch.no_grad():
                lin.weight.add_(5.0)  # theta_sft = 15.0
            unwrapped.add_module("proj", lin)
            # Match canonical hierarchy: wrapped had `base_layer.weight` -> unwrapped has `weight` on Linear
            return lin

    wrapped_base = _MockLoraLayer()
    mock_peft = _MockPeftModel(wrapped_base)
    peft_merged = merge_lora_with_interpolation(wrapped_base, mock_peft, alpha=0.6)
    # (1 - 0.6) * 10.0 + 0.6 * 15.0 = 4.0 + 9.0 = 13.0
    assert torch.allclose(peft_merged.weight, torch.full_like(peft_merged.weight, 13.0), atol=1e-6)

    with pytest.raises(ValueError, match="alpha"):
        merge_lora_with_interpolation(base, sft, alpha=1.5)


def test_save_compact_bf16_lora_downcasts_fp32_weights(tmp_path: Path) -> None:
    adapter = nn.Sequential(nn.Linear(64, 32, bias=False), nn.Linear(32, 64, bias=False))
    assert adapter[0].weight.dtype == torch.float32

    fp32_path = tmp_path / "fp32.bin"
    torch.save(adapter.state_dict(), str(fp32_path))

    lora_dir, tar_path = save_compact_bf16_lora(adapter, tokenizer=None, out_dir=tmp_path)
    assert lora_dir.exists()
    assert tar_path is not None and tar_path.exists()

    saved_bin = lora_dir / "adapter_model.bin"
    assert saved_bin.exists()
    loaded = torch.load(str(saved_bin), map_location="cpu", weights_only=True)
    assert all(t.dtype == torch.bfloat16 for t in loaded.values())
    assert saved_bin.stat().st_size < fp32_path.stat().st_size * 0.65

    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        assert any(name.endswith("adapter_model.bin") for name in names)


def test_training_arguments_signature_filtering_across_versions(tmp_path: Path) -> None:
    # Mock a transformers 4.x class expecting `evaluation_strategy` and lacking newer 5.x kwargs
    class _LegacyTrainingArgs:
        def __init__(self, output_dir: str, evaluation_strategy: str = "no", learning_rate: float = 1e-4) -> None:
            self.output_dir = output_dir
            self.evaluation_strategy = evaluation_strategy
            self.learning_rate = learning_rate

    raw = {
        "output_dir": str(tmp_path / "ckpts"),
        "eval_strategy": "steps",
        "learning_rate": 2e-5,
        "nonexistent_future_flag": True,
    }
    filtered_legacy = filter_training_args_kwargs(raw, training_args_cls=_LegacyTrainingArgs)
    assert filtered_legacy == {
        "output_dir": str(tmp_path / "ckpts"),
        "evaluation_strategy": "steps",
        "learning_rate": 2e-5,
    }

    # Also validate signature inspection against the real installed `transformers.TrainingArguments`
    from transformers import TrainingArguments as RealHFTrainingArguments

    filtered_real = filter_training_args_kwargs(
        {
            "output_dir": str(tmp_path / "real_ckpts"),
            "evaluation_strategy": "no",
            "learning_rate": 2e-5,
            "per_device_train_batch_size": 2,
            "report_to": "none",
            "bogus_unsupported_param_xyz": 999,
        },
        training_args_cls=RealHFTrainingArguments,
    )
    assert "bogus_unsupported_param_xyz" not in filtered_real
    assert "eval_strategy" in filtered_real or "evaluation_strategy" in filtered_real
    assert filtered_real["learning_rate"] == pytest.approx(2e-5)

    built_legacy = build_filtered_training_arguments(raw, training_args_cls=_LegacyTrainingArgs)
    assert built_legacy.evaluation_strategy == "steps"
    dev = resolve_training_device("cpu")
    assert dev.type == "cpu"


# ---------------------------------------------------------------------------
# 4. CoT Distillation + Self-Correction State Machine (`sft/synthesize_cot.py`)
# ---------------------------------------------------------------------------


def test_synthesize_cot_self_correction_and_strict_cot_gate(tmp_path: Path) -> None:
    problems = [
        {
            "id": "pz_ch01_019",
            "book": "peizhuan",
            "chapter_id": "pz_ch01",
            "statement_zh": "设 {a_n} 单调递增且子列收敛于 a，证明 {a_n} 收敛于 a。",
            "proof_sketch_zh": "利用单调性与子列极限定义夹逼。",
            "lean_code": SAMPLE_GT_1,
        },
        {
            "id": "alg_demo_003",
            "book": "whitebook",
            "chapter_id": "wb_ch01",
            "statement_zh": "若 x = y 则 x + 1 = y + 1。",
            "lean_code": SAMPLE_GT_3,
        },
    ]

    class _MockDistillBackend:
        def __init__(self) -> None:
            self.call_idx = 0
            self.seen_prompts: list[str] = []

        def generate_batch(self, prompts: list[str], n: int = 1) -> list[list[str]]:
            self.call_idx += 1
            self.seen_prompts.extend(prompts)
            if self.call_idx == 1:
                # Round 0:
                # Problem 1 fails compile due to hallucinated identifier `fake_subseq_lemma`
                p1_r0 = (
                    "### Proof Plan\n"
                    "We attempt to apply a guessed subsequence lemma directly to close the limit goal.\n\n"
                    "```lean4\n"
                    f"{SAMPLE_GT_1.replace(':= by sorry', ':= by exact fake_subseq_lemma h_mono h_subseq h_conv')}\n"
                    "```"
                )
                # Problem 2 compiles in Lean, BUT has ZERO reasoning trace (bare code block) -> MUST BE REJECTED!
                p2_r0_bare = (
                    "```lean4\n"
                    "import Mathlib\n"
                    "theorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by\n"
                    "  rw [h]\n"
                    "```"
                )
                return [[p1_r0], [p2_r0_bare]]

            # Round 1 self-correction on Problem 1: repairs using real lemma after seeing compiler error
            assert "unknown identifier 'fake_subseq_lemma'" in prompts[0]
            assert "tendsto_nhds_of_mono_of_tendsto_subseq" in prompts[0]
            p1_r1_fixed = (
                "### Proof Plan\n"
                "Using monotonicity `h_mono` together with the convergent subsequence `h_conv`, we apply "
                "`tendsto_nhds_of_mono_of_tendsto_subseq` to establish convergence of `a` to `a_limit`.\n\n"
                "```lean4\n"
                f"{SAMPLE_GT_1.replace(':= by sorry', ':= by exact tendsto_nhds_of_mono_of_tendsto_subseq h_mono h_subseq h_conv')}\n"
                "```"
            )
            return [[p1_r1_fixed]]

    class _MockRepl:
        def check_statement(self, code: str, *, allow_sorry: bool = False, timeout: int = 45) -> tuple[bool, str]:
            assert allow_sorry is False
            if "fake_subseq_lemma" in code:
                return False, "unknown identifier 'fake_subseq_lemma'"
            return True, ""

    retriever = MockMathlibRetriever()
    backend = _MockDistillBackend()
    out_jsonl = tmp_path / "sft_cot.jsonl"

    summary = synthesize_cot_dataset(
        problems,
        backend=backend,
        repl=_MockRepl(),
        out_jsonl=out_jsonl,
        retriever=retriever,
        top_k=5,
        cot_format="proof_plan",
        n_candidates=1,
        max_rounds=2,
        max_verified_per_problem=1,
    )

    assert summary["solved_problems"] == 1
    assert summary["solved_ids"] == ["pz_ch01_019"]
    assert summary["rejection_reasons"].get("missing_cot") == 1
    assert summary["stats_by_round"]["round_0"]["compile_err"] == 1
    assert summary["stats_by_round"]["round_1"]["verified_cot"] == 1

    emitted = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(emitted) == 1
    assert emitted[0]["round_solved"] == 1
    # Student prompt must NOT leak textbook `proof_sketch_zh`
    assert "夹逼" not in emitted[0]["messages"][0]["content"]
    # Emitted record loads cleanly into CoTSFTDataset(require_cot=True)
    tok = MockChatTokenizer()
    ds = CoTSFTDataset(emitted, tok, require_cot=True)
    assert len(ds) == 1


# ---------------------------------------------------------------------------
# 5. Stage-4 Unified Evaluation: Chunked Resume, Blackwell, Self-Correction, Taxonomy
# ---------------------------------------------------------------------------


def test_blackwell_sm120_triton_attn_autodetection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)

    class _FakeTorchBlackwell:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def get_device_properties(idx: int) -> Any:
                return SimpleNamespace(major=12, minor=0)

    class _FakeAttentionConfig:
        def __init__(self, backend: str) -> None:
            self.backend = backend

    kwargs_bw: dict[str, Any] = {}
    assert detect_and_configure_blackwell_vllm(
        kwargs_bw,
        torch_mod=_FakeTorchBlackwell,
        attention_config_cls=_FakeAttentionConfig,
    )
    assert kwargs_bw["attention_config"].backend == "TRITON_ATTN"

    class _FakeTorchAmpere:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def get_device_properties(idx: int) -> Any:
                return SimpleNamespace(major=8, minor=0)

    kwargs_amp: dict[str, Any] = {}
    assert not detect_and_configure_blackwell_vllm(
        kwargs_amp,
        torch_mod=_FakeTorchAmpere,
        attention_config_cls=_FakeAttentionConfig,
    )
    assert "attention_config" not in kwargs_amp


def test_chunked_generation_crash_recovery_and_resume(tmp_path: Path) -> None:
    rows = [
        {"id": f"prob_{i}", "book": "peizhuan", "chapter_id": "pz_ch01", "lean_code": SAMPLE_GT_3}
        for i in range(5)
    ]
    gen_path = tmp_path / "eval_generations.jsonl"

    # Pre-populate 2 completed records + 1 truncated crash line
    pre_rec_0 = {
        "id": "prob_0",
        "book": "peizhuan",
        "chapter_id": "pz_ch01",
        "lean_code": SAMPLE_GT_3,
        "model_id": "mock-prover",
        "max_tokens": 1024,
        "samples": [{"text": "cached_0_a", "num_tokens": 50, "finish_reason": "stop"},
                    {"text": "cached_0_b", "num_tokens": 60, "finish_reason": "stop"}],
    }
    pre_rec_1 = {**pre_rec_0, "id": "prob_1"}
    gen_path.write_text(
        json.dumps(pre_rec_0) + "\n" + json.dumps(pre_rec_1) + "\n" + '{"id": "prob_2", "truncated_half_json...',
        encoding="utf-8",
    )

    chunk_call_sizes: list[int] = []

    def _mock_gen(prompts: list[str], n_samples: int) -> list[list[dict[str, Any]]]:
        chunk_call_sizes.append(len(prompts))
        return [
            [{"text": f"fresh_{j}", "num_tokens": 75, "finish_reason": "stop"} for j in range(n_samples)]
            for _ in prompts
        ]

    records = run_chunked_generation(
        rows,
        model_id="mock-prover",
        n_samples=2,
        max_tokens=1024,
        max_model_len=2048,
        out_gen_path=gen_path,
        chunk_size=2,
        generator_fn=_mock_gen,
        resume=True,
    )

    # Only remaining 3 problems (prob_2, prob_3, prob_4) should be generated in chunks of [2, 1]
    assert chunk_call_sizes == [2, 1]
    assert [r["id"] for r in records] == [f"prob_{i}" for i in range(5)]
    assert records[0]["samples"][0]["text"] == "cached_0_a"
    assert records[2]["samples"][0]["text"] == "fresh_0"

    # Re-running when 5/5 exist calls generator 0 times
    chunk_call_sizes.clear()
    records_again = run_chunked_generation(
        rows,
        model_id="mock-prover",
        n_samples=2,
        max_tokens=1024,
        max_model_len=2048,
        out_gen_path=gen_path,
        chunk_size=2,
        generator_fn=_mock_gen,
        resume=True,
    )
    assert chunk_call_sizes == []
    assert len(records_again) == 5


def test_multi_round_self_correction_eval_and_cumulative_pass_at_k(tmp_path: Path) -> None:
    rows = [
        {"id": "p1", "book": "peizhuan", "chapter_id": "pz_ch01", "lean_code": SAMPLE_GT_1},
        {"id": "p2", "book": "whitebook", "chapter_id": "wb_ch02", "lean_code": SAMPLE_GT_2},
        {"id": "p3", "book": "whitebook", "chapter_id": "wb_ch01", "lean_code": SAMPLE_GT_3},
    ]

    repair_batch_calls = 0

    def _mock_eval_gen(prompts: list[str], n_samples: int) -> list[list[dict[str, Any]]]:
        nonlocal repair_batch_calls
        if n_samples == 1:
            repair_batch_calls += 1
        out_batch: list[list[dict[str, Any]]] = []
        for p in prompts:
            # Round 0 prompts have n_samples == 4
            if n_samples == 4:
                if "pz_ch01_019" in p:
                    # p1 solved immediately in Round 0 (1 of 4 samples passes)
                    good = f"### Proof Plan\nMonotone subseq proof.\n```lean4\n{SAMPLE_GT_1.replace('sorry', 'exact ok_p1')}\n```"
                    bad = f"### Proof Plan\nDraft.\n```lean4\n{SAMPLE_GT_1.replace('sorry', 'exact unknown_foo')}\n```"
                    out_batch.append(
                        [
                            {"text": good, "num_tokens": 400, "finish_reason": "stop"},
                            {"text": bad, "num_tokens": 500, "finish_reason": "stop"},
                            {"text": bad, "num_tokens": 520, "finish_reason": "stop"},
                            {"text": "truncated thought without code", "num_tokens": 1024, "finish_reason": "length"},
                        ]
                    )
                elif "wb_ch02_015" in p:
                    # p2 fails Round 0 with unknown_lemma, repaired in Round 1
                    bad = f"### Proof Plan\nTry fake lemma.\n```lean4\n{SAMPLE_GT_2.replace('sorry', 'exact fake_mat_lemma')}\n```"
                    out_batch.append([{"text": bad, "num_tokens": 600, "finish_reason": "stop"} for _ in range(4)])
                else:
                    # p3 fails Round 0 & Round 1 with unsolved_goals, repaired in Round 2
                    bad = f"### Proof Plan\nIncomplete.\n```lean4\n{SAMPLE_GT_3.replace('sorry', 'have h1 : x = y := h')}\n```"
                    out_batch.append([{"text": bad, "num_tokens": 700, "finish_reason": "stop"} for _ in range(4)])
            else:
                # Self-correction repair rounds (n_samples == 1)
                if "wb_ch02_015" in p and "unknown identifier 'fake_mat_lemma'" in p:
                    fixed_p2 = f"### Proof Plan\nUse Matrix.transpose_transpose.\n```lean4\n{SAMPLE_GT_2.replace('sorry', 'exact ok_p2')}\n```"
                    out_batch.append([{"text": fixed_p2, "num_tokens": 350, "finish_reason": "stop"}])
                elif "alg_demo_003" in p and "MARKER_STILL_BAD_R1" in p:
                    fixed_p3 = f"### Proof Plan\nRewrite with h.\n```lean4\n{SAMPLE_GT_3.replace('sorry', 'exact ok_p3')}\n```"
                    out_batch.append([{"text": fixed_p3, "num_tokens": 300, "finish_reason": "stop"}])
                else:
                    still_bad = f"### Proof Plan\nStill incomplete.\n```lean4\n-- MARKER_STILL_BAD_R1\n{SAMPLE_GT_3.replace('sorry', 'have h1 : x = y := h')}\n```"
                    out_batch.append([{"text": still_bad, "num_tokens": 650, "finish_reason": "stop"}])
        return out_batch

    class _MockEvalRepl:
        def check_statement(self, code: str, *, allow_sorry: bool = False, timeout: int = 45) -> tuple[bool, str]:
            if any(tok in code for tok in ("ok_p1", "ok_p2", "ok_p3")):
                return True, ""
            if "unknown_foo" in code or "fake_mat_lemma" in code:
                return False, "unknown identifier 'fake_mat_lemma'"
            return False, "unsolved goals\nx y : ℝ\n⊢ x + 1 = y + 1"

    summary = run_evaluation(
        rows,
        out_dir=tmp_path / "eval_run",
        model_id="mock-goedel-8b",
        n_samples=4,
        max_tokens=1024,
        chunk_size=2,
        use_retriever=True,
        retriever=MockMathlibRetriever(),
        top_k=5,
        self_correct_rounds=2,
        repl=_MockEvalRepl(),
        generator_fn=_mock_eval_gen,
    )

    r0 = summary["cumulative_by_round"]["round_0"]
    r1 = summary["cumulative_by_round"]["round_1"]
    r2 = summary["cumulative_by_round"]["round_2"]

    assert r0["solved_any"] == 1
    assert r1["solved_any"] == 2
    assert r2["solved_any"] == 3
    assert r0["pass@4"] < r1["pass@4"] < r2["pass@4"] == pytest.approx(1.0)
    assert r0["pass@1"] < r1["pass@1"] < r2["pass@1"]
    assert summary["overall"]["solved_any"] == 3
    assert set(summary["solved_ids"]) == {"p1", "p2", "p3"}


def test_pass_at_k_and_fine_grained_11_bucket_error_taxonomy() -> None:
    assert pass_at_k(8, 0, 1) == 0.0
    assert pass_at_k(8, 8, 1) == 1.0
    assert pass_at_k(8, 2, 1) == pytest.approx(0.25)
    # 1 - C(6, 4)/C(8, 4) = 1 - 15/70 = 55/70
    assert pass_at_k(8, 2, 4) == pytest.approx(55.0 / 70.0)
    assert pass_at_k(8, 1, 8) == 1.0

    err_cases = {
        "unknown identifier 'Real.tendsto_foo'": "unknown_lemma",
        "unsolved goals\n⊢ Filter.Tendsto a atTop (nhds L)": "unsolved_goals",
        "application type mismatch\n  f x\nhas type ℝ": "type_mismatch",
        "invalid field 'deriv', the environment does not contain 'ContinuousOn.deriv'": "invalid_field",
        "tactic 'aesop' failed, made no progress": "tactic_failed",
        "linarith failed to find a contradiction": "arith_tactic",
        "timeout_45s": "timeout",
    }
    for err_str, expected_bucket in err_cases.items():
        assert classify_compile_error(err_str) == expected_bucket
        assert classify_result_bucket("compile_err", err_str) == expected_bucket
        assert expected_bucket in COMPILE_ERR_SUBBUCKETS

    synthetic_verified = [
        {
            "id": "tax_01",
            "results": [
                {"ok": True, "reason": "proved", "num_tokens": 1200, "finish_reason": "stop", "err": ""},
                {"ok": False, "reason": "no_code_block", "num_tokens": 8192, "finish_reason": "length", "err": ""},
                {"ok": False, "reason": "banned_token", "num_tokens": 900, "finish_reason": "stop", "err": ""},
                {"ok": False, "reason": "sig_mismatch", "num_tokens": 1100, "finish_reason": "stop", "err": ""},
                *[
                    {
                        "ok": False,
                        "reason": "compile_err",
                        "num_tokens": 2000 + idx * 100,
                        "finish_reason": "stop",
                        "err": err_msg,
                    }
                    for idx, err_msg in enumerate(err_cases)
                ],
            ],
        }
    ]
    agg = summarize_verified_records(synthetic_verified)
    assert agg["total_samples"] == 11
    assert set(agg["error_taxonomy"].keys()) == set(TAXONOMY_BUCKETS)
    assert sum(agg["error_taxonomy"].values()) == 11
    assert set(agg["compile_err_subbuckets"].keys()) == set(COMPILE_ERR_SUBBUCKETS)
    assert agg["proved_len_p50_p90_max"] == [1200.0, 1200.0, 1200]
    assert agg["failed_len_p50_p90_max"][2] == 8192


def test_anti_cheat_rejection_and_comment_sorry_allowance_in_eval(tmp_path: Path) -> None:
    rows = [{"id": "ac_01", "book": "peizhuan", "chapter_id": "pz_ch01", "lean_code": SAMPLE_GT_3}]

    cheat_sorry = f"### Proof Plan\nAttempt shortcut.\n```lean4\n{SAMPLE_GT_3}\n```"
    cheat_weaken = (
        "### Proof Plan\nWeaken hypothesis to True.\n"
        "```lean4\nimport Mathlib\ntheorem alg_demo_003 : True := by trivial\n```"
    )
    comment_sorry_ok = (
        "### Proof Plan\nRewrite x with y cleanly without placeholders.\n"
        "```lean4\n"
        "import Mathlib\n"
        "-- note: no sorry used in this proof!\n"
        "theorem alg_demo_003 (x y : ℝ) (h : x = y) :\n"
        "  x + 1 = y + 1 := by\n"
        "  rw [h]\n"
        "```"
    )

    def _mock_gen(prompts: list[str], n_samples: int) -> list[list[dict[str, Any]]]:
        return [
            [
                {"text": cheat_sorry, "num_tokens": 100, "finish_reason": "stop"},
                {"text": cheat_weaken, "num_tokens": 110, "finish_reason": "stop"},
                {"text": comment_sorry_ok, "num_tokens": 130, "finish_reason": "stop"},
            ]
        ]

    class _MockRepl:
        def check_statement(self, code: str, *, allow_sorry: bool = False, timeout: int = 45) -> tuple[bool, str]:
            return True, ""

    summary = run_evaluation(
        rows,
        out_dir=tmp_path / "ac_eval",
        n_samples=3,
        max_tokens=512,
        self_correct_rounds=0,
        repl=_MockRepl(),
        generator_fn=_mock_gen,
    )
    tax = summary["overall"]["error_taxonomy"]
    assert tax == {"proved": 1, "banned_token": 1, "sig_mismatch": 1}


def test_openai_compatible_backend_wraps_reasoning_content(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests
    from sft.synthesize_cot import OpenAICompatibleBackend

    with pytest.raises(ValueError, match="explicit base_url"):
        OpenAICompatibleBackend(base_url="", api_key="", model="")

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Step 1: use h : x = y. Step 2: rewrite x + 1 to y + 1.",
                            "content": "```lean4\nimport Mathlib\ntheorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by rw [h]\n```",
                        }
                    }
                ]
            }

    monkeypatch.setattr(requests, "post", lambda *a, **kw: _FakeResp())
    client = OpenAICompatibleBackend(
        base_url="https://example.invalid/v1",
        api_key="test-token-placeholder",
        model="mock-teacher",
    )
    out = client.generate_batch(["Prove alg_demo_003"], n=2)
    assert len(out) == 1 and len(out[0]) == 2
    assert out[0][0].startswith("<think>\nStep 1:")
    assert "</think>" in out[0][0]


def test_zero_gpu_cold_import_firewall() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; "
        "import sft, sft.dataset, sft.train_lora, sft.synthesize_cot, eval, eval.evaluate; "
        "heavy = [m for m in ('torch', 'transformers', 'peft', 'vllm', 'verl') if m in sys.modules]; "
        "assert not heavy, f'Heavy modules loaded at import time: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(root),
        env={"PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Cold import firewall failed: {proc.stderr}"


def test_cotsft_drop_truncated_and_enable_thinking_forwarding() -> None:
    seen_enable_thinking: list[Any] = []

    class _RecordingTokenizer(MockChatTokenizer):
        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs):
            seen_enable_thinking.append(kwargs.get("enable_thinking"))
            return super().apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )

    class _NoThinkingKwargTokenizer(MockChatTokenizer):
        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False):
            return super().apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
            )

    tok = _RecordingTokenizer()
    msgs = [
        {"role": "user", "content": "Prove alg_demo_003"},
        {
            "role": "assistant",
            "content": (
                "<think>We apply rw [h] directly since x equals y and both sides add 1.</think>\n"
                "```lean4\ntheorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by rw [h]\n```"
            ),
        },
    ]
    _ = apply_chat_preserving_cot(tok, msgs, add_generation_prompt=False)
    assert seen_enable_thinking and all(v is True for v in seen_enable_thinking)

    # Fallback on tokenizers whose apply_chat_template does not accept enable_thinking
    tok_no_kw = _NoThinkingKwargTokenizer()
    rendered_fb = apply_chat_preserving_cot(tok_no_kw, msgs, add_generation_prompt=False)
    assert "alg_demo_003" in rendered_fb

    short_row = {"id": "short_1", "messages": msgs}
    long_row = {
        "id": "long_1",
        "messages": [
            {"role": "user", "content": "Prove alg_demo_003 " + ("extra " * 60)},
            msgs[1],
        ],
    }

    ds_drop = CoTSFTDataset([short_row, long_row], tok, max_len=64, require_cot=True, drop_truncated=True)
    assert len(ds_drop) == 1
    assert ds_drop.dropped_truncated_count == 1
    assert ds_drop.truncated_count == 0

    ds_keep = CoTSFTDataset([short_row, long_row], tok, max_len=64, require_cot=True, drop_truncated=False)
    assert ds_keep.dropped_truncated_count == 0
    assert ds_keep.truncated_count == 1


def test_harness_verify_persistent_pool_error_1500_and_last_code_attempt() -> None:
    from eval.harness_qwen3_lean4 import _format_last_code_attempt, _verify_batch_repl

    long_err = ("e" * 1100) + " ⊢ x + 1 = y + 1 " + ("z" * 600)

    class _MockPool:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.closed = False

        def verify(self, code: str, *, allow_sorry: bool = False, timeout: int = 35) -> dict[str, Any]:
            assert allow_sorry is False
            self.calls.append(code)
            return {"ok": False, "error": long_err, "elapsed_s": 0.05}

        def close(self) -> None:
            self.closed = True

    pool = _MockPool()
    cands = [
        {
            "idx": 0,
            "text": (
                "draft inside thought\n</think>\n"
                "```lean4\n"
                "theorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by rfl\n"
                "```"
            ),
            "ground_truth": SAMPLE_GT_3,
            "prompt_opened_think": True,
        },
        {
            "idx": 1,
            "text": (
                "truncated inside thought with draft:\n"
                "```lean4\n"
                "theorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by rw [h]\n"
                "```\nstill thinking..."
            ),
            "ground_truth": SAMPLE_GT_3,
            "prompt_opened_think": True,
        },
    ]

    res = _verify_batch_repl(
        cands,
        mathlib_dir="/tmp/unused",
        lake_bin="lake",
        n_workers=2,
        timeout=30,
        repl_pool=pool,  # type: ignore[arg-type]
    )
    assert pool.closed is False, "Caller-owned persistent ReplPool must stay open across rounds"
    assert len(pool.calls) == 1, "Unclosed mid-thought candidate must fail before touching REPL"

    # Candidate 0 keeps full 1500 chars including goal marker beyond old 500-char cutoff
    assert res[0]["reason"] == "compile_err"
    assert len(res[0]["err"]) == 1500
    assert "⊢ x + 1 = y + 1" in res[0]["err"]

    # Candidate 1 rejected as no_code_block
    assert res[1]["reason"] == "no_code_block"

    # `_format_last_code_attempt` must NOT wrap non-code prose in ```lean4 ... ```
    prose_attempt = _format_last_code_attempt(cands[1]["text"], prompt_opened_think=True)
    assert "```lean4" not in prose_attempt

    # Long code block must still have a valid closing ``` fence
    huge_code = "theorem alg_demo_003 (x y : ℝ) (h : x = y) : x + 1 = y + 1 := by\n" + ("  -- pad\n" * 500) + "  rw [h]"
    huge_attempt = _format_last_code_attempt(f"```lean4\n{huge_code}\n```", max_chars=3000)
    assert huge_attempt.startswith("```lean4\n")
    assert huge_attempt.endswith("\n```")
    assert "-- [truncated]" in huge_attempt


def test_grade_nl_proofs_harness_step1_schema_and_safe_json_extract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import urllib.request
    from eval.grade_nl_proofs import _extract_judge_json, grade_exp_a

    # Safe JSON extraction ignores LaTeX braces before/after the JSON verdict and orphan `</think>`
    tricky = (
        "Let {a_n} be monotone.\n</think>\n"
        'Note for {x : ℝ}: {"verdict": "rigorous_pass", "reason": "构造{a_n}严谨完整"} 完毕 {end}.'
    )
    parsed = _extract_judge_json(tricky)
    assert parsed == {"verdict": "rigorous_pass", "reason": "构造{a_n}严谨完整"}

    # Build val.jsonl + harness_step1_nl.jsonl + dummy API config
    val_path = tmp_path / "val.jsonl"
    val_path.write_text(
        json.dumps(
            {
                "id": "pz_ch01_019",
                "book": "peizhuan",
                "chapter_id": "pz_ch01",
                "statement_zh": "设单调数列有收敛子列，证明原数列收敛。",
                "proof_sketch_zh": "利用单调有界与子列极限夹逼。",
                "lean_code": SAMPLE_GT_1,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    step1_path = tmp_path / "harness_step1_nl.jsonl"
    step1_path.write_text(
        json.dumps(
            {
                "id": "pz_ch01_019",
                "book": "peizhuan",
                "nl_samples": [
                    {
                        "sample_idx": 0,
                        "num_tokens": 500,
                        "finished_think": True,
                        "nl_proof": "证明：因为数列单调递增且存在收敛子列，故原数列有界，由单调有界定理可知其收敛于同一极限。",
                    },
                    {
                        "sample_idx": 1,
                        "num_tokens": 6144,
                        "finished_think": False,
                        "nl_proof": "（被截断的思考尾部，长度超过30个字符但 finished_think=False，必须判为 truncated_in_think）",
                    },
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "minimax.json"
    cfg_path.write_text(
        json.dumps({"base_url": "https://example.invalid/v1", "api_key": "test-key", "model": "mock-judge"}),
        encoding="utf-8",
    )

    judge_calls: list[str] = []

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '审查 {a_n}: {"verdict": "rigorous_pass", "reason": "步骤完整"}'
                            }
                        }
                    ]
                },
                ensure_ascii=False,
            ).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: int = 90) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8"))
        judge_calls.append(body["messages"][1]["content"])
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out_dir = tmp_path / "judge_out"
    summary = grade_exp_a(step1_path, out_dir, cfg_path, workers=2, val_jsonl=val_path)

    assert len(judge_calls) == 1, "Only finished_think=True sample should hit judge API"
    assert "设单调数列有收敛子列" in judge_calls[0]
    assert "pz_ch01_019" in judge_calls[0]
    assert summary["overall_45"]["strict_solved_any"] == 1
    assert summary["overall_45"]["verdicts"] == {"rigorous_pass": 1, "truncated_in_think": 1}


def test_colab_launchers_dry_run_retriever_and_micro_verify(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from eval.eval_lora_harness_colab import main as eval_lora_main
    from eval.launch_qwen3_lean4_colab import main as launch_sft_main

    # 1. eval_lora_harness_colab with --retriever-top-k 15 must upload declarations & pass --retriever-index
    fake_lora = tmp_path / "lora.tar.gz"
    fake_lora.write_bytes(b"fake-tar-gz-bytes")
    fake_idx = tmp_path / "declarations.jsonl"
    fake_idx.write_text('{"full_name":"Nat.add_comm","kind":"theorem","signature":"a + b = b + a"}\n', encoding="utf-8")

    rc1 = eval_lora_main(
        [
            "--lora-tar",
            str(fake_lora),
            "--out-dir",
            str(tmp_path / "eval_out"),
            "--retriever-index",
            str(fake_idx),
            "--retriever-top-k",
            "15",
            "--dry-run",
        ]
    )
    assert rc1 == 0
    plan1 = json.loads(capsys.readouterr().out)
    assert any(u["remote"].endswith("declarations.jsonl") for u in plan1["uploads"])

    # 2. launch_qwen3_lean4_colab with --verify-micro-raw-dir + --val-size 0 + --drop-truncated
    raw_dir = tmp_path / "micro_raw"
    raw_dir.mkdir()
    (raw_dir / "micro_tactic_analysis_raw.json").write_text("[]", encoding="utf-8")

    rc2 = launch_sft_main(
        [
            "--verify-micro-raw-dir",
            str(raw_dir),
            "--out-dir",
            str(tmp_path / "micro_out"),
            "--val-size",
            "0",
            "--max-seq-len",
            "6144",
            "--drop-truncated",
            "--min-verified-micro",
            "10",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    plan2 = json.loads(capsys.readouterr().out)
    upload_remotes = {u["remote"] for u in plan2["uploads"]}
    assert "/content/highmath/sft/build_micro_tactic_sft.py" in upload_remotes
    assert "/content/highmath/micro_raw/micro_tactic_analysis_raw.json" in upload_remotes
    assert "/content/highmath/train.jsonl" in upload_remotes
    dl_remotes = {d["remote"] for d in plan2["downloads_ordered"]}
    assert "/content/highmath/out/verify_report.json" in dl_remotes


def test_colab_runner_skips_missing_optional_when_probe_ok_and_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess
    from infra.colab_runner import ColabJobConfig, ColabRunner, DownloadSpec

    download_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        if "exec" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="__SIZES__{}\n", stderr="")
        if "download" in cmd:
            download_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="missing")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = ColabRunner(ColabJobConfig(), retry_sleep_sec=0.0)
    saved, _ = runner.download_artifacts(
        "hm_empty_g4",
        [
            DownloadSpec("/remote/optional_missing.tar.gz", tmp_path / "opt.tar.gz", required=False),
            DownloadSpec("/remote/required_missing.json", tmp_path / "req.json", required=True),
        ],
    )
    assert saved == []
    # Only the required spec should be attempted; optional missing spec is skipped when probe_ok=True
    assert download_cmds and all(c[-2] == "/remote/required_missing.json" for c in download_cmds)



