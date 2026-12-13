#!/usr/bin/env python3
"""Colab launcher for benchmarking `DeepSeek-Prover-V2-7B`, `Kimina-Prover-Distill-8B`, and
`Goedel-Prover-V2-8B` inside the Zero-Retriever Single-Model + Compiler-Repair Harness.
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

from eval.benchmark_pretrained_provers import DEFAULT_MODEL_SPECS  # noqa: E402
from infra.colab_runner import ColabJobConfig, ColabRunner, DownloadSpec  # noqa: E402

ELAN_TAR = Path(
    "/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/elan-linux.tar.gz"
)


def main() -> int:
    p = argparse.ArgumentParser(description="Launch zero-retriever benchmark of pre-trained Lean 4 provers on Colab.")
    p.add_argument("--gpus", default="G4,A100")
    p.add_argument(
        "--models",
        default="deepseek_prover_v2_7b,kimina_prover_distill_8b,goedel_prover_v2_8b",
    )
    p.add_argument("--val-jsonl", default=str(HIGHMATH_ROOT / "datasets" / "splits" / "val.jsonl"))
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "outputs" / "pretrained_provers_harness"))
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--repair-rounds", type=int, default=2)
    p.add_argument("--max-wall-sec", type=float, default=18000.0)
    p.add_argument("--max-cu-budget", type=float, default=45.0)
    p.add_argument("--run-name", default="pretrained_provers")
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
        (HIGHMATH_ROOT / "sft" / "train_lora.py", "/content/highmath/sft/train_lora.py"),
        (HIGHMATH_ROOT / "sft" / "synthesize_cot.py", "/content/highmath/sft/synthesize_cot.py"),
        (HIGHMATH_ROOT / "sft" / "build_nl_lean_sft.py", "/content/highmath/sft/build_nl_lean_sft.py"),
        (HIGHMATH_ROOT / "sft" / "build_large_scale_sft_v2.py", "/content/highmath/sft/build_large_scale_sft_v2.py"),
        (HIGHMATH_ROOT / "eval" / "__init__.py", "/content/highmath/eval/__init__.py"),
        (HIGHMATH_ROOT / "eval" / "evaluate.py", "/content/highmath/eval/evaluate.py"),
        (HIGHMATH_ROOT / "eval" / "harness_qwen3_lean4.py", "/content/highmath/eval/harness_qwen3_lean4.py"),
        (HIGHMATH_ROOT / "eval" / "benchmark_pretrained_provers.py", "/content/highmath/eval/benchmark_pretrained_provers.py"),
        (Path(args.val_jsonl), "/content/highmath/val.jsonl"),
    ]
    if ELAN_TAR.exists():
        uploads.append((ELAN_TAR, "/content/lean_work/elan-linux.tar.gz"))

    wanted_list = [m.strip() for m in args.models.split(",") if m.strip()]
    by_slug = {s["slug"]: s for s in DEFAULT_MODEL_SPECS}
    selected_specs = [by_slug[m] for m in wanted_list if m in by_slug]
    downloads: list[DownloadSpec] = []
    for spec in selected_specs:
        slug = spec["slug"]
        marker = spec["stage_marker"]
        downloads.append(
            DownloadSpec(
                remote_path=f"/content/highmath/out/{slug}_summary.json",
                local_path=out_dir / f"{slug}_summary.json",
                stage_marker=marker,
            )
        )
        downloads.append(
            DownloadSpec(
                remote_path=f"/content/highmath/out/{slug}_trajectories.jsonl",
                local_path=out_dir / f"{slug}_trajectories.jsonl",
                stage_marker=marker,
            )
        )
    downloads.append(
        DownloadSpec(
            remote_path="/content/highmath/out/leaderboard_summary.json",
            local_path=out_dir / "leaderboard_summary.json",
        )
    )

    slug_list = [s["slug"] for s in selected_specs]
    per_model_cmds = "\n\n".join(
        f'echo "[STAGE 2] Evaluating {slug} in isolated OS process (100% clean GPU VRAM)..."\n'
        f"PYTHONPATH=/content/highmath python3 /content/highmath/eval/benchmark_pretrained_provers.py \\\n"
        f"  --input /content/highmath/val.jsonl \\\n"
        f"  --out-dir /content/highmath/out \\\n"
        f'  --models "{slug}" \\\n'
        f"  --n-samples {args.n_samples} \\\n"
        f"  --max-tokens {args.max_tokens} \\\n"
        f"  --repair-rounds {args.repair_rounds} \\\n"
        f"  --mathlib-dir /content/lean49_env/project \\\n"
        f"  --lean-workers 4 \\\n"
        f"  --lean-timeout 45"
        for slug in slug_list
    )

    remote_bash = f"""
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /content/highmath/out /content/lean_work

echo "[STAGE 0] Ensuring vllm & transformers are installed..."
python3 -c "import vllm" 2>/dev/null || pip install -q vllm

echo "[STAGE 1] Setting up Lean 4 v4.9.0 + Mathlib4 + REPL..."
bash /content/highmath/lean/setup_lean49.sh /content/lean49_env

{per_model_cmds}
"""

    cfg = ColabJobConfig(
        gpus=[g.strip() for g in args.gpus.split(",") if g.strip()],
        allow_h100=False,
        poll_sec=30.0,
        max_wall_sec=args.max_wall_sec,
        max_cu_budget=args.max_cu_budget,
        remote_work_dir="/content/highmath",
    )
    runner = ColabRunner(cfg)
    res = runner.run_job(
        run_name=args.run_name,
        bash_script=remote_bash,
        uploads=uploads,
        downloads=downloads,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    print("[ColabRunner Result]", json.dumps(asdict(res), indent=2, ensure_ascii=False), flush=True)
    return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
