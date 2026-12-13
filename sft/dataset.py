"""Reasoning-preserving SFT dataset, chat formatting, length bucketing, and padding collator.

Enforces HighMath-RL Invariant 3: code-only SFT targets are strictly rejected when
`require_cot=True`, preserving `<think>...</think>` or `### Proof Plan` reasoning tokens
in assistant training labels while masking user prompt tokens with `-100`.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

from lean.parser import has_reasoning_trace

GOEDEL_COT_USER_PROMPT = """Complete the following Lean 4 code:

```lean4
{formal_statement}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""

THINK_COT_USER_PROMPT = """Prove the following Lean 4 theorem in Mathlib4 (v4.9.0) without using `sorry` or `admit`.
First reason step-by-step inside `<think>...</think>` tags to map out the mathematical proof and relevant Mathlib4 lemmas, then output the complete formal proof inside a ```lean4 code block.

```lean4
{formal_statement}
```"""

_EMPTY_THINK_PREFIX_RE = re.compile(r"<think>\s*</think>\s*")
_TRAILING_OPEN_THINK_RE = re.compile(r"<think>\s*$")


def _extract_messages(row: dict[str, Any], idx: int) -> list[dict[str, str]]:
    """Normalize a dataset row into a validated chat messages list ending with an assistant turn."""
    if "messages" in row and isinstance(row["messages"], list):
        msgs = row["messages"]
    elif "prompt" in row and ("response" in row or "assistant" in row or "completion" in row):
        ans = row.get("response") or row.get("assistant") or row.get("completion") or ""
        msgs = [
            {"role": "user", "content": str(row["prompt"])},
            {"role": "assistant", "content": str(ans)},
        ]
    else:
        raise ValueError(f"Row {row.get('id', idx)} missing 'messages' (or 'prompt'+'response') fields.")

    if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
        raise ValueError(
            f"Row {row.get('id', idx)} must have at least one prompt message and end with role='assistant'."
        )
    return [{"role": str(m["role"]), "content": str(m.get("content", ""))} for m in msgs]


def _apply_chat_with_thinking(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> str:
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=True,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def apply_chat_preserving_cot(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
) -> str:
    """Apply tokenizer chat template while strictly preserving CoT reasoning traces.

    Never disables model thinking mode. Also guards against two template pitfalls:
      1. Templates that inject an empty `<think>\\n\\n</think>` block before Goedel-style
         `### Proof Plan` prose (which would inadvertently train the model to emit empty thoughts).
      2. Templates that strip `<think>...</think>` blocks from assistant turns when
         `add_generation_prompt=False`.
    """
    rendered = _apply_chat_with_thinking(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
    )

    if not add_generation_prompt and messages and messages[-1].get("role") == "assistant":
        assistant_content = messages[-1].get("content", "")
        if "<think>" not in assistant_content and _EMPTY_THINK_PREFIX_RE.search(rendered):
            # Remove template-injected empty <think></think> so Proof-Plan CoT remains faithful
            rendered = _EMPTY_THINK_PREFIX_RE.sub("", rendered, count=1)
        elif "<think>" in assistant_content and "<think>" not in rendered:
            # Re-attach full assistant CoT if a template stripped <think>...</think>
            prompt_prefix = _apply_chat_with_thinking(
                tokenizer,
                messages[:-1],
                add_generation_prompt=True,
            )
            prompt_prefix = _TRAILING_OPEN_THINK_RE.sub("", prompt_prefix)
            eos_tok = getattr(tokenizer, "eos_token", "") or ""
            rendered = f"{prompt_prefix}{assistant_content}{eos_tok}"

    return rendered


def _compute_prompt_mask_len(prompt_ids: list[int], full_ids: list[int]) -> int:
    """Compute exact user-prompt prefix token count so assistant CoT tokens are never masked."""
    max_prefix = min(len(prompt_ids), len(full_ids))
    common = 0
    while common < max_prefix and prompt_ids[common] == full_ids[common]:
        common += 1
    if common == len(prompt_ids):
        return common
    # If BPE merged the trailing newline of `<|im_start|>assistant\n` with the first assistant token,
    # stop before the merged boundary token so the first `<think>` / `###` token stays in labels.
    if common > 0 and common >= len(prompt_ids) - 2:
        return common
    return max_prefix


class CoTSFTDataset:
    """Reasoning-preserving SFT dataset with assistant-only loss (`-100` prompt masking).

    When `require_cot=True` (default, non-negotiable for HighMath-RL SFT), every example's
    assistant target is checked via `lean.parser.has_reasoning_trace` and raises `ValueError`
    if any bare code-only target is encountered.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_len: int = 4096,
        *,
        require_cot: bool = True,
        min_cot_chars: int = 40,
        drop_truncated: bool = False,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        self.lengths: list[int] = []
        self.require_cot = require_cot
        self.min_cot_chars = min_cot_chars
        self.drop_truncated = drop_truncated
        self.truncated_count = 0
        self.dropped_truncated_count = 0
        self.skipped_empty_count = 0

        eos_id = getattr(tokenizer, "eos_token_id", None)

        for idx, row in enumerate(rows):
            msgs = _extract_messages(row, idx)
            assistant_text = msgs[-1]["content"]

            if require_cot and not has_reasoning_trace(assistant_text, min_chars=min_cot_chars):
                sample_id = row.get("id", f"index_{idx}")
                raise ValueError(
                    f"CoTSFTDataset rejected sample {sample_id!r}: assistant response lacks a valid "
                    f"reasoning trace (<think>...</think> or pre-code Proof Plan >= {min_cot_chars} chars). "
                    "Code-only SFT targets are forbidden when require_cot=True."
                )

            prompt_msgs = msgs[:-1]
            prompt_str = apply_chat_preserving_cot(tokenizer, prompt_msgs, add_generation_prompt=True)
            # If a template pre-opens `<think>` on generation prompts, exclude `<think>` from the
            # masked prompt prefix so `<think>` itself is supervised in the assistant labels.
            prompt_str_for_mask = _TRAILING_OPEN_THINK_RE.sub("", prompt_str)
            full_str = apply_chat_preserving_cot(tokenizer, msgs, add_generation_prompt=False)

            prompt_ids = list(tokenizer.encode(prompt_str_for_mask, add_special_tokens=False))
            full_ids = list(tokenizer.encode(full_str, add_special_tokens=False))
            if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
                full_ids.append(int(eos_id))

            if len(full_ids) > max_len:
                if drop_truncated:
                    self.dropped_truncated_count += 1
                    continue
                full_ids = full_ids[:max_len]
                self.truncated_count += 1

            prompt_len = _compute_prompt_mask_len(prompt_ids, full_ids)
            if prompt_len >= len(full_ids) - 4:
                self.skipped_empty_count += 1
                continue

            labels = [-100] * prompt_len + full_ids[prompt_len:]
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
            self.lengths.append(len(full_ids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    """Dynamic batch collator padding `input_ids`, `attention_mask`, and `-100` `labels`."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = int(pad_to_multiple_of)

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(x["input_ids"]) for x in batch)
        if self.pad_to_multiple_of > 1:
            mult = self.pad_to_multiple_of
            max_len = ((max_len + mult - 1) // mult) * mult

        input_ids: list[list[int]] = []
        attn_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_token_id] * pad_n)
            attn_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class LengthBucketBatchSampler:
    """Zero-dependency length-bucketed batch sampler eliminating padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int = 42,
        mega_batch_mult: int = 64,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mega_batch_mult = max(1, int(mega_batch_mult))
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        n = len(self.lengths)
        if n == 0:
            return
        indices = list(range(n))
        rng.shuffle(indices)
        mega = self.batch_size * self.mega_batch_mult
        batches: list[list[int]] = []
        for start in range(0, n, mega):
            chunk = indices[start : start + mega]
            chunk.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for bstart in range(0, len(chunk), self.batch_size):
                batches.append(chunk[bstart : bstart + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if not self.lengths:
            return 0
        return math.ceil(len(self.lengths) / self.batch_size)
