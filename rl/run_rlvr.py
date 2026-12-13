#!/usr/bin/env python3
"""Zero-vendoring RLVR launcher bridging HighMath-RL Parquet splits to RLVR-Library.

Validates HighMath-RL declarative RL recipes via `/Users/bryangonzales/Desktop/研/科研/RLVR/RLVR-Library/run.py`,
manages the pre-warmed `lean.repl` HTTP verification server pool lifecycle, and dispatches
`RLVR-Library/scripts/launch_verl.py` with `veRL 0.9.1` overrides (`fsdp2`, `entropy_checkpointing`,
Blackwell `sm_120` `TRITON_ATTN`, and custom reward path `HighMath-RL/rl/reward.py`).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.request

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RLVR_ROOT = Path(os.environ.get("RLVR_LIBRARY_ROOT", str(HIGHMATH_ROOT.parent / "RLVR-Library")))


def _ensure_rlvr_importable(rlvr_root: Path) -> None:
    root_str = str(rlvr_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def detect_blackwell_sm120(*, force_blackwell: bool = False) -> bool:
    """Return True on Blackwell GPUs (compute capability major >= 10, e.g. RTX PRO 6000 sm_120)."""
    if force_blackwell:
        return True
    try:
        import torch

        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability(0)
            return int(major) >= 10
    except Exception:
        pass
    return False


def build_verl_91_overrides(
    *,
    reward_path: str | Path | None = None,
    blackwell_sm120: bool = False,
    reward_workers: int = 4,
    max_model_len: int = 16384,
    val_n: int = 4,
    val_temperature: float = 0.6,
    extra_verl_overrides: Sequence[str] = (),
) -> list[str]:
    """Synthesize `veRL 0.9.1` Hydra overrides for Lean 4 formal theorem proving."""
    resolved_reward = Path(reward_path) if reward_path is not None else (HIGHMATH_ROOT / "rl" / "reward.py")
    reward_str = str(resolved_reward.resolve())
    overrides: list[str] = []
    if blackwell_sm120:
        overrides.append("++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN")
    overrides.extend(
        [
            "++actor_rollout_ref.actor.strategy=fsdp2",
            "++actor_rollout_ref.actor.entropy_checkpointing=True",
            "++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
            "++actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512",
            f"actor_rollout_ref.rollout.max_model_len={int(max_model_len)}",
            "++actor_rollout_ref.rollout.val_kwargs.do_sample=True",
            f"++actor_rollout_ref.rollout.val_kwargs.temperature={float(val_temperature)}",
            f"++actor_rollout_ref.rollout.val_kwargs.n={int(val_n)}",
            f"custom_reward_function.path={reward_str}",
            "custom_reward_function.name=compute_score",
            f"reward.custom_reward_function.path={reward_str}",
            "reward.custom_reward_function.name=compute_score",
            f"++reward.num_workers={max(1, int(reward_workers))}",
        ]
    )
    overrides.extend(str(x) for x in extra_verl_overrides)
    return overrides


def load_and_validate_rlvr_recipe(
    config_path: str | Path,
    *,
    rlvr_root: Path = DEFAULT_RLVR_ROOT,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Load and validate an RLVR YAML config through `RLVR-Library`'s strict schema engine."""
    _ensure_rlvr_importable(rlvr_root)
    from rlvr.core.config import load_yaml_config
    from rlvr.train import validate_config

    cfg = load_yaml_config(config_path, overrides=list(overrides))
    validate_config(cfg)
    return cfg


def build_rlvr_launch_plan(
    *,
    config_path: str | Path,
    rlvr_root: str | Path = DEFAULT_RLVR_ROOT,
    train_parquet: str | Path | None = None,
    val_parquet: str | Path | None = None,
    model: str | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    mathlib_dir: str | Path = "/content/lean49_env/mathlib4",
    repl_host: str = "127.0.0.1",
    repl_port: int = 18490,
    repl_workers: int = 0,
    reward_workers: int = 4,
    blackwell_sm120: bool | None = None,
    rlvr_overrides: Sequence[str] = (),
    extra_verl_overrides: Sequence[str] = (),
    python_bin: str = sys.executable,
) -> dict[str, Any]:
    """Build the validated zero-vendoring command plan bridging `HighMath-RL` -> `RLVR-Library`."""
    resolved_rlvr = Path(rlvr_root).resolve()
    resolved_cfg_path = Path(config_path).resolve()
    cfg = load_and_validate_rlvr_recipe(
        resolved_cfg_path,
        rlvr_root=resolved_rlvr,
        overrides=rlvr_overrides,
    )
    verl_sec: Mapping[str, Any] = cfg.get("verl") if isinstance(cfg.get("verl"), Mapping) else {}

    def _resolve_split(explicit: str | Path | None, key: str, default_rel: str) -> Path:
        raw = explicit or verl_sec.get(key) or default_rel
        p = Path(raw)
        return p.resolve() if p.is_absolute() else (HIGHMATH_ROOT / p).resolve()

    resolved_train = _resolve_split(train_parquet, "train_files", "datasets/splits/train.parquet")
    resolved_val = _resolve_split(val_parquet, "val_files", "datasets/splits/val.parquet")
    resolved_model = str(model or verl_sec.get("model") or "Goedel-LM/Goedel-Prover-V2-8B")
    resolved_out = Path(output_dir or cfg["experiment"].get("output_dir") or (HIGHMATH_ROOT / "outputs" / "rl"))
    if not resolved_out.is_absolute():
        resolved_out = (HIGHMATH_ROOT / resolved_out).resolve()
    resolved_run_name = str(run_name or cfg["experiment"]["run_name"])
    reward_file = (HIGHMATH_ROOT / "rl" / "reward.py").resolve()

    is_blackwell = detect_blackwell_sm120(force_blackwell=bool(blackwell_sm120))
    max_model_len = int(verl_sec.get("max_model_len", 16384))
    max_prompt_len = int(verl_sec.get("max_prompt_length", 2048))
    verl_overrides = build_verl_91_overrides(
        reward_path=reward_file,
        blackwell_sm120=is_blackwell,
        reward_workers=reward_workers,
        max_model_len=max_model_len,
        extra_verl_overrides=extra_verl_overrides,
    )

    check_cmd = [
        python_bin,
        str(resolved_rlvr / "run.py"),
        "--config",
        str(resolved_cfg_path),
        "--mode",
        "check",
    ]
    for ov in rlvr_overrides:
        check_cmd.extend(["--override", str(ov)])

    repl_cmd = [
        python_bin,
        "-m",
        "lean.repl",
        "--mathlib-dir",
        str(mathlib_dir),
        "--host",
        str(repl_host),
        "--port",
        str(int(repl_port)),
        "--workers",
        str(int(repl_workers)),
    ]

    launch_cmd = [
        python_bin,
        str(resolved_rlvr / "scripts" / "launch_verl.py"),
        "--config",
        str(resolved_cfg_path),
        "--train-files",
        str(resolved_train),
        "--val-files",
        str(resolved_val),
        "--model",
        resolved_model,
        "--output-dir",
        str(resolved_out),
        "--run-name",
        resolved_run_name,
        "--max-prompt-length",
        str(max_prompt_len),
        "--no-wandb",
    ]
    for ov in rlvr_overrides:
        launch_cmd.extend(["--override", str(ov)])
    for vov in verl_overrides:
        launch_cmd.extend(["--verl-override", vov])

    server_url = f"http://{repl_host}:{int(repl_port)}/verify"
    diag_path = resolved_out / resolved_run_name / "reward_diag.jsonl"
    py_path_entries = [str(HIGHMATH_ROOT.resolve()), str(resolved_rlvr)]
    if os.environ.get("PYTHONPATH"):
        py_path_entries.append(os.environ["PYTHONPATH"])

    env_updates: dict[str, str] = {
        "LEAN4_SERVER_URL": server_url,
        "LEAN4_REWARD_DIAG_PATH": str(diag_path),
        "PYTHONPATH": os.pathsep.join(py_path_entries),
    }
    if is_blackwell:
        env_updates["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"

    return {
        "run_name": resolved_run_name,
        "config": str(resolved_cfg_path),
        "rlvr_root": str(resolved_rlvr),
        "model": resolved_model,
        "train_parquet": str(resolved_train),
        "val_parquet": str(resolved_val),
        "output_dir": str(resolved_out),
        "reward_path": str(reward_file),
        "blackwell_sm120": is_blackwell,
        "plugins": {k: cfg[k]["name"] for k in ("belief", "selector", "allocator", "post_rollout", "reward_shaper")},
        "train": cfg["train"],
        "check_cmd": check_cmd,
        "repl_cmd": repl_cmd,
        "launch_cmd": launch_cmd,
        "verl_overrides": verl_overrides,
        "env": env_updates,
    }


@contextlib.contextmanager
def managed_lean_repl_server(
    repl_cmd: Sequence[str],
    *,
    health_url: str,
    log_path: Path,
    startup_timeout_sec: float = 360.0,
    env: Mapping[str, str] | None = None,
) -> Iterator[subprocess.Popen[str]]:
    """Launch `lean.repl` HTTP pool in background, wait for `/health`, and guarantee termination."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(c) for c in repl_cmd],
        cwd=str(HIGHMATH_ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        env=dict(env) if env is not None else None,
    )
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < startup_timeout_sec:
            if proc.poll() is not None:
                raise RuntimeError(f"Lean 4 REPL HTTP server exited early (rc={proc.returncode}); see {log_path}")
            try:
                with urllib.request.urlopen(health_url, timeout=3) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(2.0)
        else:
            raise TimeoutError(f"Timed out after {startup_timeout_sec}s waiting for Lean REPL server at {health_url}")
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-vendoring HighMath-RL -> RLVR-Library launcher.")
    p.add_argument(
        "--config",
        default=str(HIGHMATH_ROOT / "configs" / "rl" / "lean_dr_grpo.yaml"),
        help="Path to HighMath-RL RLVR YAML recipe.",
    )
    p.add_argument("--rlvr-root", default=str(DEFAULT_RLVR_ROOT), help="Path to RLVR-Library root.")
    p.add_argument("--train-parquet", default=None, help="Override train.parquet path.")
    p.add_argument("--val-parquet", default=None, help="Override val.parquet path.")
    p.add_argument("--model", default=None, help="Override actor HF model ID or merged SFT checkpoint path.")
    p.add_argument("--output-dir", default=None, help="Override RL output directory.")
    p.add_argument("--run-name", default=None, help="Override experiment.run_name.")
    p.add_argument("--mathlib-dir", default="/content/lean49_env/mathlib4", help="Lean 4 v4.9.0 Mathlib project path.")
    p.add_argument("--repl-host", default="127.0.0.1")
    p.add_argument("--repl-port", type=int, default=18490)
    p.add_argument("--repl-workers", type=int, default=0, help="0 = auto RAM-capped worker count.")
    p.add_argument("--reward-workers", type=int, default=4)
    p.add_argument("--skip-repl-server", action="store_true", help="Attach to an already-running Lean REPL HTTP server.")
    p.add_argument("--blackwell", action="store_true", help="Force Blackwell sm_120 TRITON_ATTN overrides.")
    p.add_argument("--mode", choices=("check", "verl"), default="verl", help="`check` runs RLVR-Library/run.py validation only.")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VAL", help="RLVR YAML dot-path override.")
    p.add_argument("--verl-override", action="append", default=[], metavar="KEY=VAL", help="Extra veRL Hydra override.")
    p.add_argument("--dry-run", action="store_true", help="Validate config & print full command plan with 0 subprocess/GPU calls.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = build_rlvr_launch_plan(
        config_path=args.config,
        rlvr_root=args.rlvr_root,
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        model=args.model,
        output_dir=args.output_dir,
        run_name=args.run_name,
        mathlib_dir=args.mathlib_dir,
        repl_host=args.repl_host,
        repl_port=args.repl_port,
        repl_workers=args.repl_workers,
        reward_workers=args.reward_workers,
        blackwell_sm120=True if args.blackwell else None,
        rlvr_overrides=args.override,
        extra_verl_overrides=args.verl_override,
    )

    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
        return 0

    merged_env = {**os.environ, **plan["env"]}
    # Always run RLVR-Library/run.py --mode check preflight first
    subprocess.run(plan["check_cmd"], check=True, env=merged_env)
    if args.mode == "check":
        return 0

    for pq_key in ("train_parquet", "val_parquet"):
        if not Path(plan[pq_key]).exists():
            raise FileNotFoundError(f"Missing {pq_key}: {plan[pq_key]}")

    if args.skip_repl_server:
        subprocess.run(plan["launch_cmd"], check=True, env=merged_env)
        return 0

    health_url = f"http://{args.repl_host}:{int(args.repl_port)}/health"
    log_path = Path(plan["output_dir"]) / plan["run_name"] / "lean4_repl_server.log"
    with managed_lean_repl_server(plan["repl_cmd"], health_url=health_url, log_path=log_path, env=merged_env):
        subprocess.run(plan["launch_cmd"], check=True, env=merged_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
