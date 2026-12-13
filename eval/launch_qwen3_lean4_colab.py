#!/usr/bin/env python3
"""End-to-end launcher: Train unified `Qwen3-Lean4-v2` on large-scale Mathlib4 + Lean-Workbook
(NL <-> Lean 4 CoT + API-grounded SFT), archive its BF16 LoRA checkpoint locally via chunked
downloads, and evaluate it in the 3-step Retriever-augmented single-model Harness.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tarfile

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from infra.colab_runner import ColabJobConfig, ColabRunner, DownloadSpec  # noqa: E402

ELAN_TAR = Path(
    "/Users/bryangonzales/.gemini/antigravity/brain/0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/elan-linux.tar.gz"
)


def _reassemble_lora_chunks(out_dir: Path, target_archive: Path, max_parts: int = 12) -> bool:
    """Reassemble split 68MB BF16 LoRA chunks (`lora_part_00.tar.gz` ..) and verify tar integrity."""
    parts = [out_dir / f"lora_part_{i:02d}.tar.gz" for i in range(max_parts)]
    existing = [p for p in parts if p.exists() and p.stat().st_size > 0]
    if not existing:
        return target_archive.exists() and target_archive.stat().st_size > 0

    with target_archive.open("wb") as out_f:
        for part in existing:
            out_f.write(part.read_bytes())

    try:
        with tarfile.open(target_archive, "r:gz") as tf:
            names = tf.getnames()
        ok = any("adapter_config.json" in n for n in names) and any(
            n.endswith((".safetensors", ".bin")) for n in names
        )
    except Exception as exc:
        print(f"[Launcher] WARNING: tar verification failed on {target_archive}: {exc}", flush=True)
        return False

    if ok:
        mb = round(target_archive.stat().st_size / 1e6, 2)
        print(f"[Launcher] Verified BF16 LoRA archive {target_archive} ({mb} MB, {len(names)} entries).", flush=True)
        for part in existing:
            part.unlink(missing_ok=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train Qwen3-Lean4-v2 & evaluate in the 3-step Retriever+Harness.")
    p.add_argument("--base-model", default="Qwen/Qwen3-8B")
    p.add_argument("--model-label", default="Qwen3-8B-Lean4-v2")
    p.add_argument("--run-name", default="", help="Optional Colab run name (defaults to 'qwen3_lean4_v2' or out_dir.name)")
    p.add_argument("--gpus", default="G4,A100")
    p.add_argument(
        "--sft-jsonl",
        default=str(HIGHMATH_ROOT / "datasets" / "sft_cot" / "qwen3_lean4_v2_sft.jsonl"),
        help="Path to SFT JSONL (automatically uploads .jsonl.gz if present alongside it)",
    )
    p.add_argument(
        "--verify-micro-raw-dir",
        default="",
        help=(
            "Optional local directory with micro_tactic_*_raw.json files. When set, runs setup_lean49.sh + "
            "`sft/build_micro_tactic_sft.py --verify-repl` BEFORE train_lora.py to build a 100% REPL-verified SFT JSONL."
        ),
    )
    p.add_argument(
        "--train-jsonl",
        default=str(HIGHMATH_ROOT / "datasets" / "splits" / "train.jsonl"),
        help="Train split JSONL (uploaded when --verify-micro-raw-dir is set)",
    )
    p.add_argument(
        "--micro-allow-partial",
        action="store_true",
        help="Pass --allow-partial to build_micro_tactic_sft.py when --verify-micro-raw-dir is set",
    )
    p.add_argument(
        "--min-verified-micro",
        type=int,
        default=10,
        help="Abort cleanly before train_lora.py if fewer than this many micro-tactic proofs verify in REPL",
    )
    p.add_argument(
        "--retriever-index",
        default=str(HIGHMATH_ROOT / "datasets" / "mathlib4_index" / "declarations.jsonl"),
        help="Path to 51,528-entry declarations.jsonl (uploads .jsonl.gz if present)",
    )
    p.add_argument("--retriever-top-k", type=int, default=15)
    p.add_argument("--val-jsonl", default=str(HIGHMATH_ROOT / "datasets" / "splits" / "val.jsonl"))
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "outputs" / "sft" / "qwen3_lean4_v2"))
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--global-batch", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--val-size", type=int, default=128, help="Validation split inside SFT JSONL (0 supported for tiny sets)")
    p.add_argument("--interpolation-alpha", type=float, default=0.75)
    p.add_argument("--max-seq-len", type=int, default=2560)
    p.add_argument("--drop-truncated", action="store_true", help="Drop SFT rows exceeding --max-seq-len instead of right-truncating")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--step1-max-tokens", type=int, default=6144)
    p.add_argument("--step2-max-tokens", type=int, default=6144)
    p.add_argument("--repair-rounds", type=int, default=2)
    p.add_argument("--max-wall-sec", type=float, default=21600.0)
    p.add_argument("--max-cu-budget", type=float, default=50.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_micro_dir = Path(args.verify_micro_raw_dir) if args.verify_micro_raw_dir else None
    micro_raw_files: list[Path] = []
    if verify_micro_dir is not None:
        if not verify_micro_dir.is_dir():
            raise FileNotFoundError(f"--verify-micro-raw-dir not found: {verify_micro_dir}")
        micro_raw_files = sorted(verify_micro_dir.glob("micro_tactic_*_raw.json")) or sorted(
            verify_micro_dir.glob("*.json")
        )
        if not micro_raw_files:
            raise FileNotFoundError(f"No micro_tactic raw JSON files found in {verify_micro_dir}")

    sft_jsonl = Path(args.sft_jsonl)
    sft_gz = Path(str(sft_jsonl) + ".gz")
    use_sft_gz = verify_micro_dir is None and sft_gz.exists()

    ret_jsonl = Path(args.retriever_index)
    ret_gz = Path(str(ret_jsonl) + ".gz")
    use_ret_gz = ret_gz.exists()
    need_retriever_index = (args.retriever_top_k > 0 or verify_micro_dir is not None) and (
        use_ret_gz or ret_jsonl.exists()
    )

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
    if verify_micro_dir is not None:
        uploads.append(
            (HIGHMATH_ROOT / "sft" / "build_micro_tactic_sft.py", "/content/highmath/sft/build_micro_tactic_sft.py")
        )
        uploads.append((Path(args.train_jsonl), "/content/highmath/train.jsonl"))
        for raw_fp in micro_raw_files:
            uploads.append((raw_fp, f"/content/highmath/micro_raw/{raw_fp.name}"))
    else:
        uploads.append(
            (
                sft_gz if use_sft_gz else sft_jsonl,
                "/content/highmath/qwen3_lean4_sft.jsonl.gz" if use_sft_gz else "/content/highmath/qwen3_lean4_sft.jsonl",
            )
        )
    if need_retriever_index:
        uploads.append(
            (
                ret_gz if use_ret_gz else ret_jsonl,
                "/content/highmath/declarations.jsonl.gz" if use_ret_gz else "/content/highmath/declarations.jsonl",
            )
        )
    if ELAN_TAR.exists():
        uploads.append((ELAN_TAR, "/content/lean_work/elan-linux.tar.gz"))

    downloads: list[DownloadSpec] = [
        DownloadSpec(
            remote_path="/content/highmath/out/mid_run_status.json",
            local_path=out_dir / "mid_run_status.json",
            stage_marker="__SFT_MID_CKPT__",
            required=False,
        ),
        DownloadSpec(
            remote_path="/content/highmath/out/train_metrics.json",
            local_path=out_dir / "train_metrics.json",
            stage_marker="__QWEN3_LEAN4_SFT_DONE__",
        ),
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
    if verify_micro_dir is not None:
        downloads.extend(
            [
                DownloadSpec(
                    remote_path="/content/highmath/out/verify_report.json",
                    local_path=out_dir / "verify_report.json",
                    stage_marker="__MICRO_VERIFY_DONE__",
                ),
                DownloadSpec(
                    remote_path="/content/highmath/out/qwen3_micro_tactic_sft.summary.json",
                    local_path=out_dir / "qwen3_micro_tactic_sft.summary.json",
                    stage_marker="__MICRO_VERIFY_DONE__",
                    required=False,
                ),
                DownloadSpec(
                    remote_path="/content/highmath/out/qwen3_micro_tactic_sft.jsonl",
                    local_path=out_dir / "qwen3_micro_tactic_sft.jsonl",
                    stage_marker="__MICRO_VERIFY_DONE__",
                    required=False,
                ),
            ]
        )
    # Split BF16 LoRA archive into <=34MiB chunks (`lora_part_00.tar.gz` .. `lora_part_11.tar.gz`)
    # staying safely below Colab proxy's 64MiB single-file download limit!
    for part_idx in range(12):
        downloads.append(
            DownloadSpec(
                remote_path=f"/content/highmath/out/lora_part_{part_idx:02d}.tar.gz",
                local_path=out_dir / f"lora_part_{part_idx:02d}.tar.gz",
                stage_marker="__QWEN3_LEAN4_SFT_DONE__",
                required=(part_idx == 0),
                timeout_sec=360,
            )
        )

    unpack_cmds = []
    if use_sft_gz:
        unpack_cmds.append("gunzip -kf /content/highmath/qwen3_lean4_sft.jsonl.gz")
    if need_retriever_index and use_ret_gz:
        unpack_cmds.append("gunzip -kf /content/highmath/declarations.jsonl.gz")
    unpack_block = "\n".join(unpack_cmds)

    retriever_flags = (
        f"--retriever-index /content/highmath/declarations.jsonl --retriever-top-k {args.retriever_top_k}"
        if args.retriever_top_k > 0
        else "--retriever-top-k 0"
    )
    drop_trunc_flag = " --drop-truncated" if args.drop_truncated else ""
    remote_sft_jsonl = (
        "/content/highmath/out/qwen3_micro_tactic_sft.jsonl"
        if verify_micro_dir is not None
        else "/content/highmath/qwen3_lean4_sft.jsonl"
    )

    pre_sft_lean_block = ""
    post_sft_lean_block = ""
    if verify_micro_dir is not None:
        allow_partial_flag = " --allow-partial" if args.micro_allow_partial else ""
        micro_top_k = args.retriever_top_k if args.retriever_top_k > 0 else 15
        pre_sft_lean_block = f"""
echo "[STAGE 1a] Setting up Lean 4 v4.9.0 + Mathlib4 + REPL before micro-SFT verification..."
bash /content/highmath/lean/setup_lean49.sh /content/lean49_env

echo "[STAGE 1b] Verifying micro-tactic proofs in Lean 4.9 REPL & harvesting genuine Turn-3 compiler errors..."
PYTHONPATH=/content/highmath python3 /content/highmath/sft/build_micro_tactic_sft.py \\
  --raw-dir /content/highmath/micro_raw \\
  --verify-repl \\
  --train-jsonl /content/highmath/train.jsonl \\
  --val-jsonl /content/highmath/val.jsonl \\
  --retriever-index /content/highmath/declarations.jsonl \\
  --top-k {micro_top_k} \\
  --output {remote_sft_jsonl} \\
  --verify-report /content/highmath/out/verify_report.json \\
  --mathlib-dir /content/lean49_env/project \\
  --lean-timeout 45 \\
  --max-proof-sec 20 \\
  --error-max-chars 1500{allow_partial_flag}
echo "__MICRO_VERIFY_DONE__"
python3 - <<'PY'
import json, pathlib, sys
rep = json.loads(pathlib.Path("/content/highmath/out/verify_report.json").read_text(encoding="utf-8"))
n_ok = int(rep.get("verified_problems", 0))
n_tot = int(rep.get("total_problems", rep.get("total_raw_problems", 0)))
min_req = int({args.min_verified_micro})
print(f"[MicroVerifyGate] verified={{n_ok}}/{{n_tot}} (min_required={{min_req}})", flush=True)
if n_ok < min_req:
    print(f"[MicroVerifyGate] ABORTING cleanly before train_lora.py: verified={{n_ok}} < {{min_req}}", flush=True)
    sys.exit(42)
PY
"""
    else:
        post_sft_lean_block = """
echo "[STAGE 2] Setting up Lean 4 v4.9.0 + Mathlib4 + REPL..."
bash /content/highmath/lean/setup_lean49.sh /content/lean49_env
"""

    remote_bash = f"""
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /content/highmath/out/harness /content/lean_work

echo "[STAGE 0] Unpacking compressed datasets & ensuring peft, accelerate, vllm are installed..."
{unpack_block}
ls -lh {remote_sft_jsonl} /content/highmath/declarations.jsonl 2>/dev/null || true
python3 -c "import peft, accelerate, vllm" 2>/dev/null || pip install -q peft accelerate vllm
{pre_sft_lean_block}
echo "[STAGE 1] Training single unified {args.model_label} CoT-SFT..."
PYTHONPATH=/content/highmath python3 /content/highmath/sft/train_lora.py \\
  --model "{args.base_model}" \\
  --sft-jsonl {remote_sft_jsonl} \\
  --out-dir /content/highmath/out \\
  --epochs {args.epochs} \\
  --lr {args.lr} \\
  --lora-r {args.lora_r} \\
  --lora-alpha {args.lora_alpha} \\
  --max-seq-len {args.max_seq_len} \\
  --global-batch {args.global_batch} \\
  --micro-batch {args.micro_batch} \\
  --val-size {args.val_size} \\
  --interpolation-alpha {args.interpolation_alpha}{drop_trunc_flag}

echo "[STAGE 1b] Splitting BF16 LoRA archive into <=34MiB chunks for reliable download..."
python3 - <<'PY'
import pathlib
src = pathlib.Path("/content/highmath/out/lora_adapter.tar.gz")
chunk_sz = 34 * 1024 * 1024
with src.open("rb") as f:
    idx = 0
    while True:
        buf = f.read(chunk_sz)
        if not buf:
            break
        (src.parent / f"lora_part_{{idx:02d}}.tar.gz").write_bytes(buf)
        idx += 1
print(f"[Chunker] Split {{src.stat().st_size / 1e6:.2f}} MB into {{idx}} part(s).")
PY
ls -lh /content/highmath/out/lora_part_*.tar.gz
echo "__QWEN3_LEAN4_SFT_DONE__"
{post_sft_lean_block}
echo "[STAGE 3] Evaluating unified {args.model_label} inside the 3-step Harness (NL -> Lean 4 -> Compiler Repair)..."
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
echo "[CLEANUP] Removed temporary merged_model weights (BF16 LoRA archive retained)."
"""

    cfg = ColabJobConfig(
        gpus=[g.strip() for g in args.gpus.split(",") if g.strip()],
        allow_h100=False,
        poll_sec=30.0,
        max_wall_sec=args.max_wall_sec,
        max_cu_budget=args.max_cu_budget,
        remote_work_dir="/content/highmath",
    )
    run_name = args.run_name.strip() or (out_dir.name[:26] if out_dir.name else "qwen3_lean4_v2")
    runner = ColabRunner(cfg)
    res = runner.run_job(
        run_name=run_name,
        bash_script=remote_bash,
        uploads=uploads,
        downloads=downloads,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    target_lora_tar = out_dir / f"{out_dir.name}_lora_bf16.tar.gz"
    _reassemble_lora_chunks(out_dir, target_lora_tar)

    print("[ColabRunner Result]", json.dumps(asdict(res), indent=2, ensure_ascii=False), flush=True)
    return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
