#!/usr/bin/env python3
"""Stage-2 Reasoning-Preserving LoRA SFT Trainer with Goedel-Prover-V2 Weight Interpolation.

Key engineering features:
  1. Strict CoT-only dataset enforcement via `CoTSFTDataset(..., require_cot=True)`.
  2. Cross-version `TrainingArguments` parameter filtering via `inspect.signature`
     (compatible with both `transformers 4.x` and `5.x`).
  3. Explicit device resolution (`torch.device(...)` / `device_map`) with zero `.to("cuda")`
     assumptions on CPU-only hosts.
  4. `BucketedTrainer` pairing `LengthBucketBatchSampler` with `PadCollator`.
  5. Periodic mid-run checkpointing + `mid_run_status.json` heartbeat for remote job polling.
  6. Compact `bfloat16` LoRA adapter archival (`lora_adapter.tar.gz`, ~170 MB vs 445 MB FP32).
  7. Goedel-Prover-V2 weight interpolation:
       theta_merged = (1 - alpha) * theta_0 + alpha * theta_sft   (default alpha = 0.7)
     injecting undergraduate Mathlib4 v4.9.0 fluency without washing out long-horizon reasoning.
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
from pathlib import Path
import random
import shutil
import tarfile
import time
from typing import Any

from sft.dataset import CoTSFTDataset, LengthBucketBatchSampler, PadCollator


def resolve_training_device(preferred: str | None = None) -> Any:
    """Resolve an explicit `torch.device` without ever assuming a GPU is present."""
    import torch

    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def filter_training_args_kwargs(
    raw_kwargs: dict[str, Any],
    training_args_cls: Any = None,
) -> dict[str, Any]:
    """Filter `TrainingArguments` kwargs against `inspect.signature(TrainingArguments.__init__)`.

    Handles parameter renames across `transformers 4.x` and `5.x` (e.g. `eval_strategy` vs
    `evaluation_strategy`).
    """
    if training_args_cls is None:
        from transformers import TrainingArguments

        training_args_cls = TrainingArguments

    sig = inspect.signature(training_args_cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    adapted = dict(raw_kwargs)
    if "eval_strategy" in adapted and "eval_strategy" not in valid_params and "evaluation_strategy" in valid_params:
        adapted["evaluation_strategy"] = adapted.pop("eval_strategy")
    elif (
        "evaluation_strategy" in adapted
        and "evaluation_strategy" not in valid_params
        and "eval_strategy" in valid_params
    ):
        adapted["eval_strategy"] = adapted.pop("evaluation_strategy")

    if accepts_var_kw:
        return adapted
    return {k: v for k, v in adapted.items() if k in valid_params}


def build_filtered_training_arguments(
    raw_kwargs: dict[str, Any],
    training_args_cls: Any = None,
) -> Any:
    """Instantiate `TrainingArguments` after filtering unsupported version-specific parameters."""
    if training_args_cls is None:
        from transformers import TrainingArguments

        training_args_cls = TrainingArguments

    filtered = filter_training_args_kwargs(raw_kwargs, training_args_cls=training_args_cls)
    return training_args_cls(**filtered)


def _canonical_param_name(name: str) -> str:
    """Normalize PEFT-wrapped parameter names back to canonical base-model parameter keys."""
    canon = name
    while canon.startswith("base_model.model."):
        canon = canon[len("base_model.model.") :]
    if canon.startswith("base_model."):
        canon = canon[len("base_model.") :]
    if canon.startswith("base_layer."):
        canon = canon[len("base_layer.") :]
    canon = canon.replace(".base_layer.", ".")
    return canon


def _is_lora_adapter_key(name: str) -> bool:
    return any(
        tok in name
        for tok in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "lora_magnitude_vector")
    )


def merge_lora_with_interpolation(
    base_model: Any,
    peft_model: Any,
    alpha: float = 0.7,
) -> Any:
    """Compute `(1 - alpha) * theta_0 + alpha * theta_sft` across model weights.

    Supports:
      - A HuggingFace `base_model` + `PeftModel` (`peft_model.merge_and_unload()`), snapshotting
        frozen `theta_0` weights onto CPU before unloading so 0 extra GPU VRAM is consumed.
      - Two separate `torch.nn.Module` instances (`base_model` = `theta_0`, `peft_model` = `theta_sft`).
      - Two `dict[str, torch.Tensor]` state dictionaries.
    """
    import torch

    alpha_f = float(alpha)
    if not (0.0 <= alpha_f <= 1.0):
        raise ValueError(f"Interpolation alpha must be in [0.0, 1.0], got {alpha}")

    if isinstance(base_model, dict) and isinstance(peft_model, dict):
        blended_dict: dict[str, Any] = {}
        with torch.no_grad():
            for key, w_sft in peft_model.items():
                if key in base_model and torch.is_floating_point(w_sft):
                    w0 = base_model[key]
                    interp = (1.0 - alpha_f) * w0.to(device=w_sft.device, dtype=torch.float32) + (
                        alpha_f * w_sft.to(dtype=torch.float32)
                    )
                    blended_dict[key] = interp.to(dtype=w0.dtype)
                else:
                    blended_dict[key] = w_sft.clone() if hasattr(w_sft, "clone") else w_sft
        return blended_dict

    # Snapshot theta_0 onto CPU RAM prior to merge_and_unload() (which mutates base_layer in-place)
    theta_0: dict[str, Any] = {}
    target_dtypes: dict[str, Any] = {}
    with torch.no_grad():
        for name, param in base_model.named_parameters():
            if _is_lora_adapter_key(name) or not torch.is_floating_point(param):
                continue
            ckey = _canonical_param_name(name)
            theta_0[ckey] = param.detach().to(device="cpu").clone()
            target_dtypes[ckey] = param.dtype

    if hasattr(peft_model, "merge_and_unload") and callable(peft_model.merge_and_unload):
        merged_model = peft_model.merge_and_unload()
    elif peft_model is base_model:
        merged_model = peft_model
    else:
        merged_model = copy.deepcopy(peft_model)

    with torch.no_grad():
        for name, param in merged_model.named_parameters():
            if _is_lora_adapter_key(name) or not torch.is_floating_point(param):
                continue
            ckey = _canonical_param_name(name)
            if ckey not in theta_0:
                continue
            w0_fp32 = theta_0[ckey].to(device=param.device, dtype=torch.float32)
            wsft_fp32 = param.data.to(dtype=torch.float32)
            interp = (1.0 - alpha_f) * w0_fp32 + alpha_f * wsft_fp32
            out_dtype = target_dtypes.get(ckey, param.dtype)
            param.data.copy_(interp.to(dtype=out_dtype))

    theta_0.clear()
    return merged_model


def _cast_saved_weight_files_to_bf16(lora_dir: Path) -> None:
    """Ensure any serialized adapter weight files on disk store floating tensors in `bfloat16`."""
    import torch

    st_files = list(lora_dir.glob("*.safetensors"))
    if st_files:
        try:
            from safetensors.torch import load_file, save_file

            for st_path in st_files:
                tensors = load_file(str(st_path))
                needs_rewrite = any(
                    torch.is_floating_point(t) and t.dtype != torch.bfloat16 for t in tensors.values()
                )
                if needs_rewrite:
                    casted = {
                        k: (t.to(dtype=torch.bfloat16).contiguous() if torch.is_floating_point(t) else t)
                        for k, t in tensors.items()
                    }
                    save_file(casted, str(st_path))
        except ImportError:
            pass

    for bin_path in list(lora_dir.glob("*.bin")) + list(lora_dir.glob("*.pt")):
        obj = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            needs_rewrite = any(
                isinstance(t, torch.Tensor) and torch.is_floating_point(t) and t.dtype != torch.bfloat16
                for t in obj.values()
            )
            if needs_rewrite:
                casted = {
                    k: (
                        t.to(dtype=torch.bfloat16).contiguous()
                        if isinstance(t, torch.Tensor) and torch.is_floating_point(t)
                        else t
                    )
                    for k, t in obj.items()
                }
                torch.save(casted, str(bin_path))


def save_compact_bf16_lora(
    peft_model: Any,
    tokenizer: Any | None,
    out_dir: Path,
    *,
    adapter_subdir: str = "lora_adapter",
    archive_name: str | None = "lora_adapter.tar.gz",
    preserve_runtime_dtype: bool = False,
) -> tuple[Path, Path | None]:
    """Convert LoRA adapter weights to `bfloat16`, save to `lora_dir`, and build compact `.tar.gz`.

    PEFT keeps trainable `lora_A`/`lora_B` weights in `float32` during training; downcasting
    adapter weights to `bfloat16` before `tar.gz` archival shrinks 8B r=32 archives from ~445 MB
    to ~170 MB with negligible precision difference.
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = out_dir / adapter_subdir
    lora_dir.mkdir(parents=True, exist_ok=True)

    restorable: list[tuple[Any, Any]] = []
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if not torch.is_floating_point(param):
                continue
            # Only cast LoRA/trainable weights (base weights are already frozen BF16 and not saved by PEFT)
            if param.requires_grad or _is_lora_adapter_key(name) or not hasattr(peft_model, "save_pretrained"):
                if param.dtype != torch.bfloat16:
                    if preserve_runtime_dtype:
                        restorable.append((param, param.detach().clone()))
                    param.data = param.data.to(dtype=torch.bfloat16)

    try:
        if hasattr(peft_model, "save_pretrained") and callable(peft_model.save_pretrained):
            sig = inspect.signature(peft_model.save_pretrained)
            save_kw: dict[str, Any] = {}
            if "safe_serialization" in sig.parameters:
                save_kw["safe_serialization"] = True
            peft_model.save_pretrained(str(lora_dir), **save_kw)
        else:
            state = {
                k: (v.detach().to(device="cpu", dtype=torch.bfloat16) if torch.is_floating_point(v) else v.detach().to(device="cpu"))
                for k, v in peft_model.state_dict().items()
            }
            torch.save(state, str(lora_dir / "adapter_model.bin"))

        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(lora_dir))

        _cast_saved_weight_files_to_bf16(lora_dir)
    finally:
        if preserve_runtime_dtype and restorable:
            with torch.no_grad():
                for param, orig_tensor in restorable:
                    param.data = orig_tensor

    tar_path: Path | None = None
    if archive_name:
        tar_path = out_dir / archive_name
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(lora_dir, arcname=adapter_subdir)

    return lora_dir, tar_path


_BUCKETED_TRAINER_CLS: Any = None


def _get_bucketed_trainer_cls() -> Any:
    """Lazily construct `BucketedTrainer(transformers.Trainer)` without top-level heavy imports."""
    global _BUCKETED_TRAINER_CLS
    if _BUCKETED_TRAINER_CLS is not None:
        return _BUCKETED_TRAINER_CLS

    from torch.utils.data import DataLoader
    from transformers import Trainer

    class _BucketedTrainer(Trainer):
        """HuggingFace `Trainer` overriding `get_train_dataloader` with `LengthBucketBatchSampler`."""

        def __init__(
            self,
            *args: Any,
            sample_lengths: list[int] | None = None,
            bucket_seed: int = 42,
            dataloader_workers: int = 0,
            use_pin_memory: bool = False,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            ds = self.train_dataset
            if sample_lengths is not None:
                self._sample_lengths = list(sample_lengths)
            elif hasattr(ds, "lengths"):
                self._sample_lengths = list(ds.lengths)
            else:
                self._sample_lengths = [len(ds[i]["input_ids"]) for i in range(len(ds))]
            self._bucket_seed = int(bucket_seed)
            self._dataloader_workers = int(dataloader_workers)
            self._use_pin_memory = bool(use_pin_memory)

        def get_train_dataloader(self) -> DataLoader:
            batch_size = int(self.args.per_device_train_batch_size)
            sampler = LengthBucketBatchSampler(
                self._sample_lengths,
                batch_size=batch_size,
                seed=self._bucket_seed,
            )
            return DataLoader(
                self.train_dataset,
                batch_sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=self._dataloader_workers,
                pin_memory=self._use_pin_memory,
            )

    _BUCKETED_TRAINER_CLS = _BucketedTrainer
    return _BUCKETED_TRAINER_CLS


def __getattr__(name: str) -> Any:
    if name == "BucketedTrainer":
        return _get_bucketed_trainer_cls()
    raise AttributeError(f"module 'sft.train_lora' has no attribute {name!r}")


def _build_mid_run_callback(
    *,
    out_dir: Path,
    peft_model: Any,
    tokenizer: Any,
    start_time: float,
) -> Any:
    """Create a `TrainerCallback` writing `mid_run_status.json` and periodic BF16 LoRA snapshots."""
    from transformers import TrainerCallback

    status_path = out_dir / "mid_run_status.json"

    class _MidRunCheckpointCallback(TrainerCallback):
        def __init__(self) -> None:
            self._emitted_halfway_archive = False

        def _write_status(self, state: Any, event: str) -> None:
            last_log = state.log_history[-1] if getattr(state, "log_history", None) else {}
            payload = {
                "event": event,
                "global_step": int(getattr(state, "global_step", 0)),
                "max_steps": int(getattr(state, "max_steps", 0)),
                "epoch": round(float(getattr(state, "epoch", 0.0) or 0.0), 4),
                "elapsed_sec": round(time.time() - start_time, 1),
                "latest_log": {
                    k: v
                    for k, v in last_log.items()
                    if k in ("step", "epoch", "loss", "eval_loss", "learning_rate")
                },
            }
            status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self._write_status(state, event="log")

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self._write_status(state, event="checkpoint_save")
            gstep = int(getattr(state, "global_step", 0))
            msteps = int(getattr(state, "max_steps", 0))
            emit_mid_tar = (not self._emitted_halfway_archive) and msteps > 0 and gstep >= (msteps // 2)
            save_compact_bf16_lora(
                peft_model,
                tokenizer,
                out_dir,
                adapter_subdir="lora_mid_ckpt",
                archive_name="lora_mid_ckpt.tar.gz" if emit_mid_tar else None,
                preserve_runtime_dtype=True,
            )
            if emit_mid_tar:
                self._emitted_halfway_archive = True
                print(f"[CoT-SFT] Mid-run BF16 LoRA checkpoint archived at step {gstep}/{msteps}.", flush=True)
                print("__SFT_MID_CKPT__", flush=True)

    return _MidRunCheckpointCallback()


def run_sft(
    *,
    model_id: str,
    sft_jsonl: Path,
    out_dir: Path,
    epochs: float = 1.0,
    lr: float = 2e-5,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    max_seq_len: int = 4096,
    global_batch: int = 16,
    micro_batch: int = 0,
    val_size: int = 32,
    require_cot: bool = True,
    min_cot_chars: int = 40,
    drop_truncated: bool = False,
    interpolation_alpha: float = 0.7,
    save_merged: bool = True,
    save_steps: int = 0,
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run reasoning-preserving LoRA SFT, save compact BF16 adapter archive, and interpolate weights."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_training_device(device_str)
    use_gpu = device.type == "cuda"
    if use_gpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        dev_idx = device.index or 0
        vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)
        hw_name = f"{torch.cuda.get_device_name(dev_idx)} ({vram_gb:.1f}GB)"
        if micro_batch > 0:
            micro_bs = int(micro_batch)
        elif vram_gb >= 70.0:
            micro_bs = 8 if max_seq_len <= 3072 else 4
        elif vram_gb >= 35.0:
            micro_bs = 2 if max_seq_len <= 3072 else 1
        else:
            micro_bs = 1
    else:
        vram_gb = 0.0
        hw_name = f"device:{device}"
        micro_bs = int(micro_batch) if micro_batch > 0 else 1

    grad_accum = max(1, global_batch // micro_bs)
    print(
        f"[CoT-SFT] hw={hw_name} | model={model_id} | require_cot={require_cot} | "
        f"interp_alpha={interpolation_alpha} | micro_bs={micro_bs} x grad_accum={grad_accum}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = [
        json.loads(line)
        for line in Path(sft_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not raw_rows:
        raise ValueError(f"SFT dataset {sft_jsonl} is empty.")

    rng = random.Random(seed)
    shuffled = list(raw_rows)
    rng.shuffle(shuffled)
    eff_val = min(max(0, int(val_size)), max(0, len(shuffled) // 5))
    val_rows = shuffled[:eff_val]
    train_rows = shuffled[eff_val:]

    t_tok = time.time()
    print(f"[CoT-SFT] Tokenizing {len(train_rows)} train + {len(val_rows)} val CoT dialogues (max_seq_len={max_seq_len})...", flush=True)
    train_ds = CoTSFTDataset(
        train_rows,
        tokenizer,
        max_len=max_seq_len,
        require_cot=require_cot,
        min_cot_chars=min_cot_chars,
        drop_truncated=drop_truncated,
    )
    val_ds = (
        CoTSFTDataset(
            val_rows,
            tokenizer,
            max_len=max_seq_len,
            require_cot=require_cot,
            min_cot_chars=min_cot_chars,
            drop_truncated=drop_truncated,
        )
        if val_rows
        else None
    )
    if len(train_ds) == 0:
        raise ValueError("No valid tokenized SFT training examples remained after preprocessing.")
    print(
        f"[CoT-SFT] Tokenized {len(train_ds)} train + {len(val_ds) if val_ds else 0} val samples "
        f"in {time.time() - t_tok:.1f}s (truncated={train_ds.truncated_count}, "
        f"dropped_truncated={train_ds.dropped_truncated_count}, "
        f"skipped_empty={train_ds.skipped_empty_count}).",
        flush=True,
    )

    t0 = time.time()
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
    }
    if use_gpu:
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["attn_implementation"] = "sdpa"
        load_kwargs["device_map"] = {"": device.index or 0}
    else:
        load_kwargs["torch_dtype"] = torch.float32

    try:
        base_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        # transformers 5.x compatibility if `torch_dtype` transitions to `dtype`
        if "torch_dtype" in load_kwargs:
            load_kwargs["dtype"] = load_kwargs.pop("torch_dtype")
        base_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    if not use_gpu:
        base_model = base_model.to(device)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    if use_gpu and hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()

    ckpt_dir = out_dir / "trainer_ckpts"
    total_steps = max(1, math.ceil(len(train_ds) / (micro_bs * grad_accum) * epochs))
    eval_steps = max(10, total_steps // 4)
    ckpt_steps = save_steps if save_steps > 0 else max(20, total_steps // 4)
    warmup_steps = max(2, int(total_steps * 0.05))
    num_workers = 2 if use_gpu else 0

    raw_ta_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": micro_bs,
        "per_device_eval_batch_size": micro_bs,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "bf16": use_gpu,
        "gradient_checkpointing": use_gpu,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": max(1, min(25, total_steps // 10)),
        "eval_strategy": "steps" if val_ds and len(val_ds) > 0 else "no",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": ckpt_steps,
        "save_total_limit": 2,
        "dataloader_num_workers": num_workers,
        "report_to": "none",
        "seed": seed,
        "remove_unused_columns": False,
    }
    train_args = build_filtered_training_arguments(raw_ta_kwargs)
    collator = PadCollator(int(tokenizer.pad_token_id))
    bucketed_cls = _get_bucketed_trainer_cls()
    mid_cb = _build_mid_run_callback(
        out_dir=out_dir,
        peft_model=peft_model,
        tokenizer=tokenizer,
        start_time=t0,
    )

    trainer = bucketed_cls(
        model=peft_model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if (val_ds and len(val_ds) > 0) else None,
        data_collator=collator,
        sample_lengths=train_ds.lengths,
        bucket_seed=seed,
        dataloader_workers=num_workers,
        use_pin_memory=use_gpu,
        callbacks=[mid_cb],
    )

    existing_ckpts = sorted(ckpt_dir.glob("checkpoint-*")) if ckpt_dir.exists() else []
    resume_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
    train_res = trainer.train(resume_from_checkpoint=resume_ckpt)
    final_eval = trainer.evaluate() if (val_ds and len(val_ds) > 0) else {}
    train_sec = round(time.time() - t0, 1)

    # 1. Save compact BF16 LoRA archive (~170 MB) while keeping FP32 runtime precision for merge
    lora_dir, tar_path = save_compact_bf16_lora(
        peft_model,
        tokenizer,
        out_dir,
        adapter_subdir="lora_adapter",
        archive_name="lora_adapter.tar.gz",
        preserve_runtime_dtype=save_merged,
    )
    archive_mb = round(tar_path.stat().st_size / 1e6, 2) if tar_path and tar_path.exists() else 0.0
    print(f"[CoT-SFT] Saved BF16 LoRA archive -> {tar_path} ({archive_mb} MB)", flush=True)

    # 2. Merge with Goedel-Prover-V2 weight interpolation: (1 - alpha) * theta_0 + alpha * theta_sft
    merged_dir: Path | None = None
    if save_merged:
        merged_dir = out_dir / "merged_model"
        print(
            f"[CoT-SFT] Interpolating weights ((1 - {interpolation_alpha:.2f}) * theta_0 + "
            f"{interpolation_alpha:.2f} * theta_sft) -> {merged_dir}...",
            flush=True,
        )
        merged = merge_lora_with_interpolation(base_model, peft_model, alpha=interpolation_alpha)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        del merged

    metrics: dict[str, Any] = {
        "model_id": model_id,
        "hardware": hw_name,
        "require_cot": require_cot,
        "interpolation_alpha": interpolation_alpha,
        "save_dtype": "bfloat16",
        "lora_archive_mb": archive_mb,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds) if val_ds else 0,
        "drop_truncated": drop_truncated,
        "truncated_samples": train_ds.truncated_count,
        "dropped_truncated_samples": train_ds.dropped_truncated_count,
        "skipped_empty_samples": train_ds.skipped_empty_count,
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "global_batch": micro_bs * grad_accum,
        "train_seconds": train_sec,
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(final_eval.get("eval_loss", -1.0)), 4),
        "lora_dir": str(lora_dir),
        "lora_archive": str(tar_path) if tar_path else "",
        "merged_dir": str(merged_dir) if merged_dir else "",
        "log_history": [
            {k: v for k, v in h.items() if k in ("step", "epoch", "loss", "eval_loss", "learning_rate")}
            for h in trainer.state.log_history
        ],
    }
    (out_dir / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    del trainer, peft_model, base_model
    gc.collect()
    if use_gpu:
        torch.cuda.empty_cache()
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    return metrics


def _load_yaml_defaults(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Stage-2 Reasoning-Preserving LoRA SFT with BF16 archival & weight interpolation."
    )
    p.add_argument("--config", default=None, help="Optional configs/sft_cot.yaml path")
    p.add_argument("--model", default=None, help="Base prover model ID (default: Goedel-LM/Goedel-Prover-V2-8B)")
    p.add_argument("--sft-jsonl", default=None, help="Verified CoT-SFT JSONL dataset")
    p.add_argument("--out-dir", default=None, help="Output directory for metrics, BF16 LoRA archive, and merged weights")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--lora-dropout", type=float, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--global-batch", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=0, help="Optional per-GPU micro-batch size override (0 = auto by VRAM)")
    p.add_argument("--val-size", type=int, default=None)
    p.add_argument("--min-cot-chars", type=int, default=None)
    p.add_argument("--interpolation-alpha", type=float, default=None)
    p.add_argument("--save-steps", type=int, default=0)
    p.add_argument("--no-merge", action="store_true", help="Skip saving interpolated merged full weights")
    p.add_argument(
        "--drop-truncated",
        action="store_true",
        help="Drop examples exceeding max_seq_len instead of right-truncating EOS-less assistant turns",
    )
    p.add_argument(
        "--allow-no-cot",
        action="store_true",
        help="Disable require_cot guard (NOT recommended; for ablation diagnostics only)",
    )
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    cfg = _load_yaml_defaults(args.config)
    sft_jsonl_val = args.sft_jsonl or cfg.get("sft_jsonl")
    out_dir_val = args.out_dir or cfg.get("out_dir")
    if not sft_jsonl_val or not out_dir_val:
        p.error("--sft-jsonl and --out-dir are required (either via CLI flags or --config YAML).")

    require_cot = False if args.allow_no_cot else bool(cfg.get("require_cot", True))
    drop_truncated = bool(args.drop_truncated or cfg.get("drop_truncated", False))

    run_sft(
        model_id=args.model or str(cfg.get("base_model", "Goedel-LM/Goedel-Prover-V2-8B")),
        sft_jsonl=Path(str(sft_jsonl_val)),
        out_dir=Path(str(out_dir_val)),
        epochs=args.epochs if args.epochs is not None else float(cfg.get("epochs", 1.0)),
        lr=args.lr if args.lr is not None else float(cfg.get("lr", 2e-5)),
        lora_r=args.lora_r if args.lora_r is not None else int(cfg.get("lora_r", 32)),
        lora_alpha=args.lora_alpha if args.lora_alpha is not None else int(cfg.get("lora_alpha", 64)),
        lora_dropout=args.lora_dropout if args.lora_dropout is not None else float(cfg.get("lora_dropout", 0.05)),
        max_seq_len=args.max_seq_len if args.max_seq_len is not None else int(cfg.get("max_seq_len", 4096)),
        global_batch=args.global_batch if args.global_batch is not None else int(cfg.get("global_batch", 16)),
        micro_batch=int(args.micro_batch or cfg.get("micro_batch", 0)),
        val_size=args.val_size if args.val_size is not None else int(cfg.get("val_size", 32)),
        require_cot=require_cot,
        min_cot_chars=args.min_cot_chars if args.min_cot_chars is not None else int(cfg.get("min_cot_chars", 40)),
        drop_truncated=drop_truncated,
        interpolation_alpha=(
            args.interpolation_alpha
            if args.interpolation_alpha is not None
            else float(cfg.get("interpolation_alpha", 0.7))
        ),
        save_merged=not args.no_merge,
        save_steps=args.save_steps,
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 42)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
