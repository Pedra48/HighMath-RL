#!/usr/bin/env python3
"""Evaluate a saved BF16 LoRA checkpoint (`qwen3_lean4_v2_lora_bf16.tar.gz`) inside the
3-step single-model `Qwen3-Lean4` Harness on Colab (default: pure single-model, NO retriever).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from infra.colab_runner import ColabJobConfig, ColabRunner, DownloadSpec  # noqa: E402

ELAN_TAR = Path(
    "/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/elan-linux.tar.gz"
)


def _split_local_archive(archive_path: Path, stage_dir: Path, chunk_bytes: int = 8 * 1024 * 1024) -> list[Path]:
    parts: list[Path] = []
    with archive_path.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            p = stage_dir / f"lora_upload_{idx:02d}.bin"
            p.write_bytes(buf)
            parts.append(p)
            idx += 1
    return parts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate saved Qwen3-Lean4-v2 LoRA in 3-step Harness.")
    p.add_argument("--base-model", default="Qwen/Qwen3-8B")
    p.add_argument(
        "--lora-tar",
        default=str(HIGHMATH_ROOT / "outputs" / "sft" / "qwen3_lean4_v2" / "qwen3_lean4_v2_lora_bf16.tar.gz"),
    )
    p.add_argument("--model-label", default="Qwen3-8B-Lean4-v2-NoRetriever")
    p.add_argument("--interpolation-alpha", type=float, default=0.75)
    p.add_argument("--gpus", default="G4,A100")
    p.add_argument("--val-jsonl", default=str(HIGHMATH_ROOT / "datasets" / "splits" / "val.jsonl"))
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "outputs" / "sft" / "qwen3_lean4_v2_no_retriever"))
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--step1-max-tokens", type=int, default=6144)
    p.add_argument("--step2-max-tokens", type=int, default=6144)
    p.add_argument("--repair-rounds", type=int, default=2)
    p.add_argument(
        "--retriever-index",
        default=str(HIGHMATH_ROOT / "datasets" / "mathlib4_index" / "declarations.jsonl"),
        help="Path to declarations.jsonl (auto-uploads .jsonl.gz if present when --retriever-top-k > 0)",
    )
    p.add_argument("--retriever-top-k", type=int, default=0, help="0 = disable retriever completely")
    p.add_argument("--max-grab-rounds", type=int, default=180)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    lora_tar = Path(args.lora_tar)
    if not lora_tar.exists():
        raise FileNotFoundError(f"Saved LoRA archive not found: {lora_tar}")

    ret_jsonl = Path(args.retriever_index)
    ret_gz = Path(str(ret_jsonl) + ".gz")
    use_ret_gz = ret_gz.exists()
    if args.retriever_top_k > 0 and not (use_ret_gz or ret_jsonl.exists()):
        raise FileNotFoundError(f"Retriever index requested (--retriever-top-k={args.retriever_top_k}) but missing: {ret_jsonl}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_stage = Path(tempfile.mkdtemp(prefix="hm_lora_up_"))

    try:
        lora_parts = _split_local_archive(lora_tar, tmp_stage)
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
            (Path(args.val_jsonl), "/content/highmath/val.jsonl"),
        ]
        for idx, part_p in enumerate(lora_parts):
            uploads.append((part_p, f"/content/highmath/lora_chunks/part_{idx:02d}.bin"))
        if args.retriever_top_k > 0:
            uploads.append(
                (
                    ret_gz if use_ret_gz else ret_jsonl,
                    "/content/highmath/declarations.jsonl.gz" if use_ret_gz else "/content/highmath/declarations.jsonl",
                )
            )
        if ELAN_TAR.exists():
            uploads.append((ELAN_TAR, "/content/lean_work/elan-linux.tar.gz"))

        downloads = [
            DownloadSpec(
                remote_path="/content/highmath/out/harness/harness_summary.json",
                local_path=out_dir / "harness_summary.json",
            ),
            DownloadSpec(
                remote_path="/content/highmath/out/harness/harness_step1_nl.jsonl",
                local_path=out_dir / "harness_step1_nl.jsonl",
                stage_marker="__HARNESS_STEP1_DONE__",
            ),
            DownloadSpec(
                remote_path="/content/highmath/out/harness/harness_trajectories.jsonl",
                local_path=out_dir / "harness_trajectories.jsonl",
            ),
        ]

        unpack_ret_cmd = (
            "gunzip -kf /content/highmath/declarations.jsonl.gz\n"
            if (args.retriever_top_k > 0 and use_ret_gz)
            else ""
        )
        retriever_flags = (
            f"--retriever-index /content/highmath/declarations.jsonl --retriever-top-k {args.retriever_top_k}"
            if args.retriever_top_k > 0
            else "--retriever-top-k 0"
        )
        ret_label = f"ON (top_k={args.retriever_top_k})" if args.retriever_top_k > 0 else "OFF"

        remote_bash = f"""
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /content/highmath/out/harness /content/lean_work

echo "[STAGE 0] Ensuring peft, accelerate, vllm are installed..."
{unpack_ret_cmd}python3 -c "import peft, accelerate, vllm" 2>/dev/null || pip install -q peft accelerate vllm

echo "[STAGE 1] Reassembling uploaded BF16 LoRA & interpolating with {args.base_model} (alpha={args.interpolation_alpha})..."
cat /content/highmath/lora_chunks/part_*.bin > /content/highmath/out/lora_adapter.tar.gz
tar -xzf /content/highmath/out/lora_adapter.tar.gz -C /content/highmath/out/
rm -rf /content/highmath/lora_chunks /content/highmath/out/lora_adapter.tar.gz

PYTHONPATH=/content/highmath python3 - <<'PY'
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from sft.train_lora import merge_lora_with_interpolation

base_id = "{args.base_model}"
lora_dir = "/content/highmath/out/lora_adapter"
merged_dir = "/content/highmath/out/merged_model"
alpha = float({args.interpolation_alpha})

print(f"[Merge] Loading base model {{base_id}} in BF16...", flush=True)
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
dev_map = {{"": 0}} if torch.cuda.is_available() else "cpu"
try:
    base_m = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map=dev_map, trust_remote_code=True)
except TypeError:
    base_m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map=dev_map, trust_remote_code=True)

peft_m = PeftModel.from_pretrained(base_m, lora_dir)
print(f"[Merge] Applying interpolation ((1 - {{alpha:.2f}}) * theta_0 + {{alpha:.2f}} * theta_sft)...", flush=True)
merged = merge_lora_with_interpolation(base_m, peft_m, alpha=alpha)
merged.save_pretrained(merged_dir, safe_serialization=True)
tok.save_pretrained(merged_dir)
print("[Merge] Saved merged model ->", merged_dir, flush=True)
PY

echo "[STAGE 2] Setting up Lean 4 v4.9.0 + Mathlib4 + REPL..."
bash /content/highmath/lean/setup_lean49.sh /content/lean49_env

echo "[STAGE 3] Evaluating {args.model_label} inside 3-step Harness (Retriever={ret_label})..."
PYTHONPATH=/content/highmath python3 /content/highmath/eval/harness_qwen3_lean4.py \\
  --input /content/highmath/val.jsonl \\
  --out-dir /content/highmath/out/harness \\
  --model-path /content/highmath/out/merged_model \\
  --model-label "{args.model_label}" \\
  --n-samples {args.n_samples} \\
  --step1-max-tokens {args.step1_max_tokens} \\
  --step2-max-tokens {args.step2_max_tokens} \\
  --repair-rounds {args.repair_rounds} \\
  --mathlib-dir /content/lean49_env/project \\
  --lean-workers 4 \\
  --lean-timeout 45 \\
  {retriever_flags}

rm -rf /content/highmath/out/merged_model
echo "[DONE] Finished Harness evaluation (Retriever={ret_label})."
"""

        cfg = ColabJobConfig(
            gpus=[g.strip() for g in args.gpus.split(",") if g.strip()],
            allow_h100=False,
            max_grab_rounds=args.max_grab_rounds,
            poll_sec=25.0,
            max_wall_sec=7200.0,
            max_cu_budget=18.0,
            remote_work_dir="/content/highmath",
        )
        runner = ColabRunner(cfg)
        res = runner.run_job(
            run_name=out_dir.name[:26],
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
    finally:
        shutil.rmtree(tmp_stage, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
