# HighMath-RL Architecture

`HighMath-RL` is a modular, hardware-neutral formal theorem proving pipeline for undergraduate Chinese mathematics textbooks (Pei Liewen Mathematical Analysis & Fudan Higher Algebra White Book) and Chinese Mathematics Competitions (CMC) in **Lean 4 `v4.9.0` + Mathlib4 `v4.9.0`**, designed as a zero-vendoring companion to `RLVR-Library`.

## Package Layout

```text
HighMath-RL/
├── lean/        # Lean 4 v4.9.0 foundation: single-source parser/anti-cheat, PTY REPL + HTTP pool, BM25 MathlibRetriever
├── data/        # Stage 1: 200-DPI VLM extraction, Goedel autoformalization, 4-gate filter, stratified Parquet/JSONL splits
├── sft/         # Stage 2: CoT-enforced SFT dataset, BF16 LoRA trainer, alpha-interpolated merge, compiler-guided CoT distillation
├── rl/          # Stage 3: veRL 0.9.1 / RLVR-Library reward bridge, single-round compiler-error repair env, RLVR launcher
├── eval/        # Stage 4: Chunked/resumable vLLM evaluator, retrieval augmentation, multi-round self-correction, error taxonomy
├── infra/       # Single hardened Colab GPU execution engine (retry, auto-rebind, CU circuit breaker, small-first download, teardown)
├── configs/     # Declarative YAMLs for colab, data, sft_cot, eval, and RLVR-Library recipes (Dr. GRPO, DAPO, VIP)
├── datasets/    # Raw (393), 4-gate audited (218), stratified splits (173 train / 45 val), Mathlib4 index, CoT-SFT & CMC schemas
├── outputs/     # Archived Phase-1 diagnostic summaries & runtime experiment artifacts
└── tests/       # Local CPU-only mocked pytest suites across all 6 packages (0 GPU / 0 Colab CU required)
```

---

## The 4 Non-Negotiable Architectural Invariants

### Invariant 1 — Hardware Neutrality & Dependency Firewall
- **Zero implicit CUDA tensor method calls** anywhere in the repository; all device placement routes explicitly through `torch.device` / `.to(device)`.
- Heavy runtime libraries (`torch`, `transformers`, `peft`, `vllm`, `verl`, `ray`) are lazy-imported strictly inside GPU execution entrypoints.
- `import lean.parser`, `import lean.retriever`, `import sft.dataset`, `import rl.reward`, and `import infra.colab_runner` succeed instantaneously on CPU-only hosts without GPU packages installed.

### Invariant 2 — Single Source of Truth for Lean 4 Parsing & Anti-Cheat (`lean/parser.py`)
- All fenced-block extraction (`extract_fenced_blocks`, `extract_last_lean_block`), comment stripping (`strip_comments`), cheat-token detection (`BANNED_RE`: `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, `extern`, `partial`), header injection (`extract_gt_header`, `ensure_header`), theorem signature binding (`bind_and_validate_proof`), and reasoning-trace validation (`has_reasoning_trace`) live **exclusively** in `lean/parser.py`.
- Downstream packages (`data/`, `sft/`, `rl/`, `eval/`) import these functions rather than duplicating regexes or fence extractors.

### Invariant 3 — Reasoning-Preserving CoT-Only SFT & Weight Interpolation (`sft/`)
- `CoTSFTDataset(..., require_cot=True)` invokes `lean.parser.has_reasoning_trace` on every assistant target and raises `ValueError` on bare code-only completions (` ```lean4 ... ``` ` without `<think>...</think>` or pre-code `### Proof Plan` prose).
- Chat formatting never forces `enable_thinking=False`, and user prompt tokens are masked with `-100` (assistant-only loss).
- LoRA adapters are cast to `bfloat16` prior to archival (~170 MB) and merged via Goedel-Prover-V2 weight interpolation $\theta_{\text{merged}} = (1 - \alpha)\theta_0 + \alpha\theta_{\text{sft}}$ ($\alpha = 0.7$) to inject Mathlib4 `v4.9.0` API knowledge without washing out multi-step proof planning.

### Invariant 4 — Hardened Colab Runner & Reward/Correctness Separation (`infra/` & `rl/`)
- **Single Colab Engine (`infra/colab_runner.py`)**:
  1. `run_retry(cmd, check=False, ...)` **never** raises on `subprocess.TimeoutExpired` or non-zero exit codes (returns `CompletedProcess(cmd, last_rc)`).
  2. Blocks `H100` by default unless `allow_h100=True` is explicitly passed.
  3. Auto-rebinds pruned local session state after restarts by querying `colab_cli.common.state.client.list_assignments()` and re-adopting the live `endpoint` and `runtime_proxy_info` token.
  4. Executes remote jobs via detached `nohup` with periodic polling (`poll_sec`), wall-clock (`max_wall_sec`) & estimated CU (`max_cu_budget`) circuit breakers, and mid-run stage checkpointing.
  5. Enforces `sort_downloads_small_first(downloads)`: `<5MB` JSON/JSONL summaries, verified traces, and logs are downloaded and verified on local disk **before** large `.tar.gz` weight archives.
  6. Installs `SIGTERM`/`SIGINT` -> `SystemExit` handlers and guarantees `colab stop -s <session>` plus server-side `client.unassign(endpoint)` fallback in `finally:`.
- **Reward vs. Correctness Separation (`rl/reward.py`)**:
  - `compute_detailed_score(...)` returns separable scalar `score` (`float`) and pure boolean `is_correct` (`bool`, plus `acc`), while `compute_score(...) -> float` satisfies `veRL 0.9.1`'s scalar reward signature, preserving `RLVR-Library`'s invariant for `PromptBelief`, DAPO zero-variance filtering, and unbiased `Pass@k`.

---

## Cross-Module Contracts

| Package | Key Exports | Upstream / Peer Dependencies |
| :--- | :--- | :--- |
| `lean.parser` | `BANNED_RE`, `strip_comments`, `extract_fenced_blocks`, `extract_last_lean_block`, `extract_theorem_signature`, `extract_gt_header`, `ensure_header`, `bind_and_validate_proof`, `has_reasoning_trace` | Python stdlib only |
| `lean.repl` | `PersistentLeanRepl` (PTY line-buffered + `raw_decode`), `strip_standard_imports`, `ensure_sorry_ending`, `make_trivial_probe`, `run_repl_http_server` | `lean.parser`, Lean 4 `v4.9.0` + `REPL` |
| `lean.retriever` | `MathlibRetriever.build_or_load`, `.retrieve`, `.format_for_prompt` | Python stdlib + `datasets/mathlib4_index/declarations.jsonl` |
| `data.*` | `extract_vlm`, `autoformalize`, `filter_gates` (Gates 1–4), `make_splits` | `lean.parser`, `lean.repl` |
| `sft.*` | `CoTSFTDataset`, `LengthBucketBatchSampler`, `PadCollator`, `apply_chat_preserving_cot`, `merge_lora_with_interpolation`, `synthesize_cot` | `lean.parser`, `lean.repl`, `lean.retriever` |
| `rl.*` | `compute_score`, `compute_detailed_score`, `build_self_correction_prompt`, `mix_whole_and_correction_dataset`, `run_rlvr` | `lean.parser`, `lean.repl`, `lean.retriever`, `RLVR-Library` |
| `eval.evaluate` | Chunked/resumable vLLM generation, retrieval-augmented prompts, $K$-round compiler-guided self-correction, fine-grained error taxonomy | `lean.parser`, `lean.repl`, `lean.retriever` |
| `infra.colab_runner` | `ColabJobConfig`, `DownloadSpec`, `ColabRunner`, `run_retry`, `validate_allowed_gpus`, `sort_downloads_small_first`, `rebind_pruned_session` | `RLVR-Library/scripts/grab_colab_gpu.py`, `colab_cli` |
