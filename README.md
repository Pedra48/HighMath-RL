# HighMath-RL

**HighMath-RL** is an end-to-end Lean 4 (`v4.9.0` + Mathlib4 `v4.9.0`) formal theorem proving framework for Chinese undergraduate mathematics textbooks and competitions, built cleanly atop [`RLVR-Library`](../RLVR-Library/ARCHITECTURE.md) and `veRL 0.9.1`.

It unifies:
1. **Stage 1 (`data/`)**: 200-DPI VLM extraction + Goedel-Formalizer-V2 autoformalization + 4-Gate semantic/non-triviality verification across Pei Liewen (*裴礼文《数学分析中的典型问题与方法》*) and the Fudan Higher Algebra White Book (*谢启鸿《高等代数》白皮书*).
2. **Stage 2 (`sft/`)**: Reasoning-preserving Chain-of-Thought LoRA SFT (`CoTSFTDataset(require_cot=True)`) with compiler-guided CoT distillation, compact `bfloat16` adapter archival, and Goedel-Prover-V2 weight interpolation ($\alpha = 0.7$).
3. **Stage 3 (`rl/`)**: Anti-cheat Lean 4 REPL verification reward (`rl/reward.py`), 50/50 whole-proof + single-round compiler-feedback repair RL environment (`rl/self_correct_env.py`), and zero-vendoring `RLVR-Library` recipes (`Dr. GRPO`, `DAPO`, `VIP`).
4. **Stage 4 (`eval/`)**: Chunked, resumable vLLM evaluation with local BM25 + math-identifier Mathlib4 `v4.9.0` retrieval (`lean/retriever.py`) and multi-round compiler-guided self-correction.
5. **Infrastructure (`infra/colab_runner.py`)**: A single hardened Colab GPU runner featuring `H100` budget protection, pruned-session auto-rebind, wall/CU circuit breakers, small-files-first (`<5MB` JSON/JSONL before `.tar.gz`) downloads, and guaranteed `finally:` + server-side `unassign` GPU teardown.

---

## Dataset Statistics

| Dataset Split / Asset | Path | Count | Coverage & Details |
| :--- | :--- | ---: | :--- |
| Raw VLM Extracted | `datasets/raw/proofs_mvp.jsonl` | **393** | 16 chapters (6 Pei Zhuan + 10 White Book), 200 DPI, 373 with book `proof_sketch_zh` |
| 4-Gate Audited Lean 4 | `datasets/audited/proofs_mvp_goedel_audited.jsonl` | **218** | Passed syntax/anti-cheat, Lean `v4.9.0` typecheck, non-triviality probe & back-translation audit |
| Stratified RL/Eval Train | `datasets/splits/train.{jsonl,parquet}` | **173** | 88 Pei Zhuan + 85 White Book across all 16 chapters (0 ID overlap with `val`) |
| Stratified Held-Out Val | `datasets/splits/val.{jsonl,parquet}` | **45** | 22 Pei Zhuan + 23 White Book across all 16 chapters (`Pass@1/4/8` benchmark) |
| Mathlib4 `v4.9.0` Index | `datasets/mathlib4_index/declarations.jsonl` | Local BM25 | Official `v4.9.0` theorem/lemma/def signatures across Analysis, LinearAlgebra, Topology, Matrix, Algebra |
| CMC Competition Holdout | `datasets/cmc/README.md` | Extensible | Zero-contamination Chinese Mathematics Competition evaluation schema |

---

## Phase-1 Diagnostic Findings (`outputs/phase1_baselines/`)

Phase-1 baseline experiments on the 45-problem held-out validation split (`n = 8` samples/problem) exposed three concrete failure modes that directly shaped HighMath-RL's Phase-2 architecture:

| Model / Setting | Max Tokens | Solved (`Pass@8`) | `Pass@1` | Truncated Rate | Dominant Failure Modes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Goedel-Prover-V2-8B` (Zero-Shot CoT) | 12,288 | **1 / 45** (`2.22%`, `wb_ch02_015`) | `0.28%` | `65.28%` | `compile_err` (125), `no_code_block` (122), `sig_mismatch` (68), `banned_token` (44) |
| `Goedel-Prover-V2-8B` + Code-Only SFT | 4,096 | **0 / 45** (`0.00%`) | `0.00%` | `7.50%` | `compile_err` (360 / 360) — reasoning trace erased by bare-code SFT |
| `Qwen3-8B` + Code-Only SFT | 4,096 | **0 / 45** (`0.00%`) | `0.00%` | `34.72%` | `compile_err` (360 / 360) — forced `enable_thinking=False` + Mathlib4 API mismatch |

### Root-Cause Diagnosis & Phase-2 Architectural Fixes
1. **Code-Only SFT Reasoning Collapse (`1/45 -> 0/45`)**: Training on bare ` ```lean4 ... ``` ` targets and forcing `enable_thinking=False` eliminated truncation (`65.3% -> 7.5%`) at the cost of destroying multi-step proof planning. **Fix**: `sft/dataset.py` enforces `require_cot=True` via `has_reasoning_trace`, and `sft/train_lora.py` applies weight interpolation $\alpha = 0.7$.
2. **Mathlib4 `v4.9.0` Identifier Hallucination**: Models frequently guessed Lean 3 or newer Mathlib names absent from `v4.9.0` (e.g., missing exact `Matrix.adjugate_adjugate` or `Submodule.exists_isCompl` signatures). **Fix**: `lean/retriever.py` injects top-$K$ real `v4.9.0` declarations into synthesis, RL repair, and evaluation prompts.
3. **12K Reasoning Runaway & Open-Loop Fragility**: Failed zero-shot rollouts hit the 12,288-token cap (`failed_len` P50 = 12,288 vs. 3,615 on solved `wb_ch02_015`), or failed on one-line Lean 4 type mismatches without feedback. **Fix**: `eval/evaluate.py` runs iterative compiler-guided self-correction rounds, and `rl/self_correct_env.py` trains directly on a 50/50 mix of whole-proof generation and compiler-error repair.

---

## Unified CLI Usage

### 1. Run Local CPU Test Suite (0 GPU / 0 Colab CU)
```bash
PYTHONPATH=. /opt/anaconda3/bin/python -m pytest tests/ -v
```

### 2. Dry-Run Hardened Colab Execution Plan
```bash
PYTHONPATH=. /opt/anaconda3/bin/python -m infra.colab_runner \
  --config configs/colab.yaml \
  --run-name sft_cot_g8b \
  --script "python3 -m eval.evaluate --config configs/eval.yaml" \
  --download /content/highmath_work/eval_summary.json:outputs/eval/eval_summary.json \
  --download /content/highmath_work/lora_adapter.tar.gz:outputs/sft_cot/lora_adapter.tar.gz \
  --dry-run
```

### 3. Validate & Dry-Run RLVR-Library Recipes (`Dr. GRPO`, `DAPO`, `VIP`)
```bash
PYTHONPATH=. /opt/anaconda3/bin/python -m rl.run_rlvr \
  --config configs/rl/lean_dr_grpo.yaml \
  --dry-run

PYTHONPATH=. /opt/anaconda3/bin/python -m rl.run_rlvr \
  --config configs/rl/lean_vip.yaml \
  --blackwell \
  --dry-run
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for full module contracts and the 4 non-negotiable invariants.
