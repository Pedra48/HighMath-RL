# Phase-1 Baseline Archive & Diagnostic Ablation Summary

This directory archives the compact evaluation and training summaries from **Phase 1** on the 45-problem held-out validation benchmark (`datasets/splits/val.jsonl`, stratified across all 16 chapters: 22 Pei Zhuan real analysis + 23 Fudan White Book linear algebra problems, verified against Lean 4 `v4.9.0` + Mathlib4 `v4.9.0`).

## Archived Files

- `goedel8b_zeroshot_12k_summary.json` — Zero-shot `Goedel-LM/Goedel-Prover-V2-8B` evaluation (`n=8`, `max_tokens=12288`, natural-language Proof Plan CoT enabled).
- `g8b_ep1_v2/train_metrics.json` & `g8b_ep1_v2/eval_summary.json` — `Goedel-Prover-V2-8B` + 1-epoch LoRA (`r=32, alpha=64`, 9,394 undergraduate bare-code examples, `enable_thinking=False`, `max_tokens=4096`).
- `q8b_ep1/train_metrics.json` & `q8b_ep1/eval_summary.json` — `Qwen/Qwen3-8B` + 1-epoch LoRA (`r=32, alpha=64`, 9,394 undergraduate bare-code examples, `enable_thinking=False`, `max_tokens=4096`).
- `rl_pilot_kimina17b_drgrpo/summary.json`, `metrics.jsonl`, `config_snapshot.yaml` — Initial cold-start RLVR pilot with `Kimina-Prover-Distill-1.7B` using Dr.GRPO.

## Quantitative Comparison (`val.jsonl`, 45 Problems × 8 Rollouts = 360 Trajectories)

| Run | Base Model | Training Setup | Max Tokens | Solved (`Pass@8`) | `Pass@1` | Truncated Rate | `no_code_block` | `sig_mismatch` | `banned_token` | `compile_err` | Failed Len P50 / P90 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `goedel8b_zeroshot_12k` | `Goedel-Prover-V2-8B` | Zero-shot (Proof-Plan CoT) | 12,288 | **1 / 45** (`2.22%`, `wb_ch02_015`) | `0.28%` | `65.28%` | 122 | 68 | 44 | 125 | `12288 / 12288` |
| `g8b_ep1_v2` | `Goedel-Prover-V2-8B` | Code-only LoRA SFT (1 ep, loss `0.2701`) | 4,096 | **0 / 45** (`0.00%`) | `0.00%` | `7.50%` | 0 | 0 | 0 | 360 | `407 / 2179` |
| `q8b_ep1` | `Qwen3-8B` | Code-only LoRA SFT (1 ep, loss `0.2921`) | 4,096 | **0 / 45** (`0.00%`) | `0.00%` | `34.72%` | 0 | 0 | 0 | 360 | `729 / 4096` |
| `rl_pilot_kimina17b` | `Kimina-Prover-1.7B` | Cold-start Dr.GRPO pilot | 4,096 | **0 / 45** (`0.00%`) | `0.00%` | — | — | — | — | — | — |

### Fine-Grained `compile_err` Breakdown

| Run | Total `compile_err` | `unknown_identifier` | `type_mismatch` | `invalid_field` | `unsolved_goals` | Other Tactic Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `goedel8b_zeroshot_12k` | 125 | 30 (`24.0%`) | 13 (`10.4%`) | 13 (`10.4%`) | 35 (`28.0%`) | 34 (`27.2%`) |
| `g8b_ep1_v2` (Code-only SFT) | 360 | **150 (`41.7%`)** | 49 (`13.6%`) | 17 (`4.7%`) | 26 (`7.2%`) | 118 (`32.8%`) |
| `q8b_ep1` (Code-only SFT) | 360 | **133 (`36.9%`)** | 31 (`8.6%`) | 28 (`7.8%`) | 41 (`11.4%`) | 127 (`35.3%`) |

## Three Key Phase-1 Diagnostic Lessons (Motivating the `HighMath-RL` Architecture)

1. **Why Code-Only SFT Regressed `1/45 -> 0/45` (Catastrophic Reasoning Collapse)**:
   - Although bare-code LoRA SFT converged cleanly in cross-entropy (`eval_loss = 0.2701` on Goedel-8B) and achieved **100% syntactic format & signature compliance** (`0` missing code blocks, `0` signature mismatches, `0` banned tokens across all 360 rollouts), forcing `enable_thinking=False` and training on bare `import Mathlib ... theorem ... := by ...` targets without `<think>...</think>` or `### Proof Plan` prose destroyed the model's multi-step mathematical planning capability.
   - Median output length collapsed from `12,288` tokens (`3,615` tokens on the solved `wb_ch02_015` adjugate-matrix proof) down to just `407` tokens of direct tactic guessing, causing `wb_ch02_015` to regress from solved to `compile_err`.
   - **Architectural Fix in `HighMath-RL`**: `sft/dataset.py` enforces a non-negotiable `CoTSFTDataset(..., require_cot=True)` invariant (calling `lean.parser.has_reasoning_trace` and raising `ValueError` on any bare-code example), while `sft/train_lora.py` uses Goedel-Prover-V2 weight interpolation `(1 - alpha) * theta_0 + alpha * theta_sft` (`alpha = 0.7`) to inject undergraduate Mathlib4 knowledge without washing out long-horizon reasoning priors.

2. **Why Mathlib4 API Hallucination Dominated (`unknown_identifier` = `41.7%` / `36.9%`)**:
   - Undergraduate real analysis (Pei Zhuan) and linear algebra (Fudan White Book) rely heavily on exact Mathlib4 `v4.9.0` declaration names (`Submodule.exists_isCompl`, `Matrix.adjugate_adjugate`, `Filter.Tendsto`, `IntervalIntegrable`, etc.).
   - In open-loop single-turn generation without declaration retrieval or compiler feedback, over `46%` of all SFT failures (`167/360` on Goedel-8B+SFT, `161/360` on Qwen3-8B+SFT combining `unknown_identifier` + `invalid_field`) came from hallucinating plausible-sounding or version-shifted Mathlib lemma names.
   - **Architectural Fix in `HighMath-RL`**: `lean/retriever.py` indexes the exact local Mathlib4 `v4.9.0` source tree so prompts are grounded in real `v4.9.0` theorem signatures (`--use-retriever --top-k 15`), and `sft/synthesize_cot.py`, `rl/self_correct_env.py`, and `eval/evaluate.py` add iterative **Compiler-Guided Self-Correction** using exact Lean 4 REPL error messages.

3. **Why Zero-Shot 12K Truncation (`65.28%`) & Header Stripping Occurred**:
   - On difficult Chinese undergraduate proofs (especially Pei Zhuan $\varepsilon$-$N$ / mean-value / integral-inequality problems, where truncation hit `73.30%`), `Goedel-Prover-V2-8B`'s unconstrained Proof Plan often looped in natural-language exploration until hitting the `12,288`-token cutoff (`122/360` `no_code_block`), and early reward parsing occasionally dropped `open BigOperators` headers from `ground_truth`.
   - **Architectural Fix in `HighMath-RL`**: `lean/parser.py` serves as the single source of truth guaranteeing deduplicated `import`/`set_option`/`open` header preservation (`bind_and_validate_proof`), while Stage-2 CoT distillation (`sft/synthesize_cot.py`) and Stage-3 8B RLVR (`rl/`) train concise, verified reasoning traces paired with compiler-feedback repair rather than unbounded single-turn monologues or cold-start 1.7B rollouts.
