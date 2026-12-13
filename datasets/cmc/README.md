# CMC (Chinese Mathematics Competition / 全国大学生数学竞赛) Evaluation Benchmark

This directory hosts held-out competition proof benchmarks from the **Chinese Mathematics Competition (CMC)** (mathematics-major preliminary & final exams) for end-to-end formal Lean 4 v4.9.0 evaluation via `eval/evaluate.py`.

## Zero-Contamination Protocol (Non-Negotiable)

1. **Evaluation-Only Quarantine**:
   - Every file under `datasets/cmc/` carries `"split_policy": "eval_only_zero_contamination"` (matching `data/book_toc.json["cmc"]`).
   - CMC records **MUST NEVER** be ingested into `datasets/splits/train.*`, `datasets/sft_cot/`, or any RL rollout prompt pool.
2. **Textbook Deduplication Gate Against Training Splits**:
   - Because Pei Zhuan (*裴礼文《数学分析中的典型问题与方法》*) and Fudan White Book (*谢启鸿《高等代数学习指导书》*) occasionally include historical CMC problems as worked examples or exercises, every newly formalized CMC problem MUST be checked against `datasets/splits/train.jsonl` before benchmarking:
     - **Informal overlap check**: flag and quarantine any CMC item whose normalized `statement_zh` or `statement_en` shares high character/word 5-gram Jaccard similarity ($\ge 0.55$) with any training problem.
     - **Formal signature check**: normalize Lean 4 theorem types via `lean.parser.extract_theorem_signature` and verify zero exact/alpha-renamed proposition overlap with `datasets/splits/train.jsonl`.
   - Items flagged as overlapping with `train.jsonl` must be marked `"contaminated_with_train_id": "<train_id>"` and excluded from reported zero-contamination CMC `Pass@k` metrics (or reported separately in an overlap subset).
3. **4-Gate Autoformalization Standard**:
   - Upcoming CMC exam PDFs must pass the exact same 4-Gate pipeline (`data/filter_gates.py`) as textbook benchmarks before entering `datasets/cmc/*.jsonl`:
     1. **Gate 1**: Header & syntax normalization + zero banned tokens (`sorry` outside the single trailing `:= by sorry` stub, `admit`, `axiom`, `unsafe`, `implemented_by`, `extern`, `partial`).
     2. **Gate 2**: Lean 4 `v4.9.0` + Mathlib4 `v4.9.0` REPL statement typecheck (`compile_ok = true`).
     3. **Gate 3**: One-liner non-triviality probe rejecting vacuous/trivialized formalizations (`is_trivial = false`).
     4. **Gate 4**: Independent back-translation semantic equivalence audit (`audit_verdict` in `{"pass", "minor_fix"}`) plus human review on competition finals.

## Expected JSONL Schema (`datasets/cmc/cmc_<year>_<round>.jsonl`)

Each line is a UTF-8 JSON object conforming to the unified `HighMath-RL` audited problem schema plus CMC competition metadata:

```json
{
  "id": "cmc_2025_prelim_mathA_03",
  "book": "cmc",
  "competition": "CMC",
  "year": 2025,
  "round": "preliminary",
  "group": "math_major_A",
  "subject": "mathematical_analysis",
  "chapter_id": "cmc_2025_prelim",
  "problem_num": "三",
  "statement_zh": "设 $f: [0, 1] \\to \\mathbb{R}$ 连续可微……求证：……",
  "statement_en": "Let $f : [0, 1] \\to \\mathbb{R}$ be continuously differentiable ... Prove that ...",
  "domain_hint": "f ∈ C^1([0, 1], ℝ)",
  "proof_sketch_zh": "",
  "lean_code": "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\ntheorem cmc_2025_prelim_mathA_03 ... := by\n  sorry",
  "compile_ok": true,
  "is_trivial": false,
  "verified_ready": true,
  "back_translation": "Literal natural-language reading of the compiled Lean 4 statement",
  "semantically_equivalent": true,
  "audit_verdict": "pass",
  "audit_issues": [],
  "contaminated_with_train_id": null
}
```

### Required Fields for `eval/evaluate.py`

| Field | Type | Requirement |
| :--- | :--- | :--- |
| `id` | `str` | Globally unique identifier (`cmc_<year>_<round>_<group>_<num>`), valid Lean 4 theorem suffix. |
| `book` | `str` | Always `"cmc"` for competition test sets. |
| `chapter_id` | `str` | Exam partition identifier (e.g. `"cmc_2025_prelim"`, `"cmc_2025_final"`). |
| `statement_zh` | `str` | Exact Chinese competition problem statement (LaTeX preserved). |
| `statement_en` | `str` | Self-contained English mathematical theorem statement with explicit domain hypotheses. |
| `lean_code` | `str` | Standalone Mathlib4 `v4.9.0` theorem statement ending with `:= by sorry`. |
| `verified_ready` | `bool` | Must be `true` (passed Gates 1–3). |
| `audit_verdict` | `str` | Must be `"pass"` or `"minor_fix"` (passed Gate 4). |
| `contaminated_with_train_id` | `str \| null` | Must be `null` for official held-out evaluation items. |

## End-to-End Ingestion Workflow for New CMC PDFs

1. Register the scanned PDF metadata under `"cmc.entries"` in `data/book_toc.json` (with PDF stored in `/Users/bryangonzales/Desktop/研/科研/RLVR/Data/cmc/`).
2. Run 200-DPI VLM extraction (`python -m data.extract_vlm --books cmc ...`).
3. Export Goedel-Formalizer-V2 prompts (`python -m data.autoformalize --mode export-goedel ...`) and run the 4-Gate filter (`python -m data.filter_gates ...`).
4. Run deduplication check against `datasets/splits/train.jsonl` and save clean test items to `datasets/cmc/cmc_<year>_<round>.jsonl`.
