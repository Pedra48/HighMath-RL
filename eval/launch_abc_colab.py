#!/usr/bin/env python3
"""Launch controlled Qwen3-8B Exp A/B/C ablation on ONE Colab GPU via HighMath-RL's ColabRunner,
then automatically grade Exp A natural-language proofs locally (0 extra CU).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from eval.grade_nl_proofs import grade_exp_a  # noqa: E402
from infra.colab_runner import ColabJobConfig, ColabRunner, DownloadSpec  # noqa: E402

ELAN_TAR = Path(
    "/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/elan-linux.tar.gz"
)


def main() -> int:
    p = argparse.ArgumentParser(description="Run Exp A/B/C on one Colab GPU + local NL judge.")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--gpus", default="G4,A100")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=12288)
    p.add_argument("--chunk-size", type=int, default=15)
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "outputs" / "ablation_qwen3_8b_abc"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    uploads: list[tuple[Path, str]] = [
        (HIGHMATH_ROOT / "lean" / "__init__.py", "/content/highmath/lean/__init__.py"),
        (HIGHMATH_ROOT / "lean" / "parser.py", "/content/highmath/lean/parser.py"),
        (HIGHMATH_ROOT / "lean" / "repl.py", "/content/highmath/lean/repl.py"),
        (HIGHMATH_ROOT / "lean" / "retriever.py", "/content/highmath/lean/retriever.py"),
        (HIGHMATH_ROOT / "lean" / "setup_lean49.sh", "/content/highmath/lean/setup_lean49.sh"),
        (HIGHMATH_ROOT / "sft" / "__init__.py", "/content/highmath/sft/__init__.py"),
        (HIGHMATH_ROOT / "sft" / "dataset.py", "/content/highmath/sft/dataset.py"),
        (HIGHMATH_ROOT / "sft" / "synthesize_cot.py", "/content/highmath/sft/synthesize_cot.py"),
        (HIGHMATH_ROOT / "eval" / "__init__.py", "/content/highmath/eval/__init__.py"),
        (HIGHMATH_ROOT / "eval" / "evaluate.py", "/content/highmath/eval/evaluate.py"),
        (HIGHMATH_ROOT / "eval" / "ablation_abc.py", "/content/highmath/eval/ablation_abc.py"),
        (HIGHMATH_ROOT / "datasets" / "splits" / "val.jsonl", "/content/highmath/val.jsonl"),
    ]
    if ELAN_TAR.exists():
        uploads.append((ELAN_TAR, "/content/lean_work/elan-linux.tar.gz"))

    downloads = [
        DownloadSpec(
            remote_path="/content/highmath/abc_out/lean_bc_summary.json",
            local_path=out_dir / "lean_bc_summary.json",
        ),
        DownloadSpec(
            remote_path="/content/highmath/abc_out/exp_a_generations.jsonl",
            local_path=out_dir / "exp_a_generations.jsonl",
            stage_marker="__EXP_A_GEN_DONE__",
        ),
        DownloadSpec(
            remote_path="/content/highmath/abc_out/exp_b_generations.jsonl",
            local_path=out_dir / "exp_b_generations.jsonl",
            stage_marker="__EXP_B_GEN_DONE__",
        ),
        DownloadSpec(
            remote_path="/content/highmath/abc_out/exp_c_generations.jsonl",
            local_path=out_dir / "exp_c_generations.jsonl",
            stage_marker="__EXP_C_GEN_DONE__",
        ),
        DownloadSpec(
            remote_path="/content/highmath/abc_out/exp_b_verified.jsonl",
            local_path=out_dir / "exp_b_verified.jsonl",
        ),
        DownloadSpec(
            remote_path="/content/highmath/abc_out/exp_c_verified.jsonl",
            local_path=out_dir / "exp_c_verified.jsonl",
        ),
    ]

    remote_bash = f"""
mkdir -p /content/highmath/lean /content/highmath/sft /content/highmath/eval /content/highmath/abc_out /content/lean_work
echo "[STAGE 0] Ensuring vllm is installed..."
python3 -c "import vllm" 2>/dev/null || pip install -q vllm

echo "[STAGE 1] Generating Exp A / B / C on {args.model} (Thinking ON, n={args.n_samples}, max_tokens={args.max_tokens})..."
PYTHONPATH=/content/highmath python3 /content/highmath/eval/ablation_abc.py \\
  --input /content/highmath/val.jsonl \\
  --out-dir /content/highmath/abc_out \\
  --model "{args.model}" \\
  --n-samples {args.n_samples} \\
  --max-tokens {args.max_tokens} \\
  --chunk-size {args.chunk_size} \\
  --only-gen

echo "[STAGE 2] Installing Lean 4 v4.9.0 + Mathlib4 + REPL..."
bash /content/highmath/lean/setup_lean49.sh /content/lean49_env

echo "[STAGE 3] Verifying Exp B & Exp C against Lean 4 v4.9.0..."
PYTHONPATH=/content/highmath python3 /content/highmath/eval/ablation_abc.py \\
  --input /content/highmath/val.jsonl \\
  --out-dir /content/highmath/abc_out \\
  --skip-gen \\
  --mathlib-dir /content/lean49_env/project \\
  --lean-workers 6 \\
  --lean-timeout 45
"""

    cfg = ColabJobConfig(
        gpus=[g.strip() for g in args.gpus.split(",") if g.strip()],
        allow_h100=False,
        poll_sec=30.0,
        max_wall_sec=9000.0,
        max_cu_budget=30.0,
        remote_work_dir="/content/highmath",
    )
    runner = ColabRunner(cfg)
    # Ensure remote subdirectories exist prior to file uploads by creating them in work_dir
    # Wait: `colab upload` auto-creates parent dirs? Let's double check!
    res = runner.run_job(
        run_name="abc_q8b",
        bash_script=remote_bash,
        uploads=uploads,
        downloads=downloads,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    print("[ColabRunner Result]", json.dumps(asdict(res), indent=2, ensure_ascii=False), flush=True)

    exp_a_gen = out_dir / "exp_a_generations.jsonl"
    if exp_a_gen.exists() and exp_a_gen.stat().st_size > 0:
        print("[STAGE 4] Running local strict Mathematical Proof Judge on Exp A (0 Colab CU)...", flush=True)
        grade_exp_a(
            exp_a_gen,
            out_dir,
            HIGHMATH_ROOT.parent / "config" / "minimax.json",
            workers=8,
        )

    return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
