"""Stage-2 Reasoning-Preserving SFT package for HighMath-RL.

Keeps top-level imports dependency-light (zero GPU/torch/transformers/peft load at import time)
so dataset utilities and CoT synthesis helpers can be imported anywhere.
"""

from __future__ import annotations

from typing import Any

from sft.dataset import (
    GOEDEL_COT_USER_PROMPT,
    THINK_COT_USER_PROMPT,
    CoTSFTDataset,
    LengthBucketBatchSampler,
    PadCollator,
    apply_chat_preserving_cot,
)

__all__ = [
    "GOEDEL_COT_USER_PROMPT",
    "THINK_COT_USER_PROMPT",
    "CoTSFTDataset",
    "LengthBucketBatchSampler",
    "PadCollator",
    "apply_chat_preserving_cot",
    "BucketedTrainer",
    "build_filtered_training_arguments",
    "filter_training_args_kwargs",
    "merge_lora_with_interpolation",
    "resolve_training_device",
    "run_sft",
    "save_compact_bf16_lora",
    "build_distillation_prompt",
    "build_self_correction_prompt",
    "build_student_cot_prompt",
    "synthesize_cot_dataset",
]

_TRAIN_LORA_EXPORTS = {
    "BucketedTrainer",
    "build_filtered_training_arguments",
    "filter_training_args_kwargs",
    "merge_lora_with_interpolation",
    "resolve_training_device",
    "run_sft",
    "save_compact_bf16_lora",
}

_SYNTHESIZE_EXPORTS = {
    "build_distillation_prompt",
    "build_self_correction_prompt",
    "build_student_cot_prompt",
    "synthesize_cot_dataset",
}


def __getattr__(name: str) -> Any:
    if name in _TRAIN_LORA_EXPORTS:
        from sft import train_lora

        return getattr(train_lora, name)
    if name in _SYNTHESIZE_EXPORTS:
        from sft import synthesize_cot

        return getattr(synthesize_cot, name)
    raise AttributeError(f"module 'sft' has no attribute {name!r}")
