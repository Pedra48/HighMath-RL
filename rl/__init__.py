"""Stage-3 RLVR reward verification, compiler-feedback environment, and RLVR-Library bridge."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_LEAN4_SERVER_URL",
    "DEFAULT_LEAN4_VERIFY_TIMEOUT",
    "build_rlvr_launch_plan",
    "build_self_correction_messages",
    "build_self_correction_prompt",
    "build_verl_91_overrides",
    "compute_detailed_score",
    "compute_score",
    "detect_blackwell_sm120",
    "managed_lean_repl_server",
    "mix_whole_and_correction_dataset",
]

_EXPORT_MODULE_MAP: dict[str, str] = {
    "DEFAULT_LEAN4_SERVER_URL": "rl.reward",
    "DEFAULT_LEAN4_VERIFY_TIMEOUT": "rl.reward",
    "compute_detailed_score": "rl.reward",
    "compute_score": "rl.reward",
    "build_self_correction_messages": "rl.self_correct_env",
    "build_self_correction_prompt": "rl.self_correct_env",
    "mix_whole_and_correction_dataset": "rl.self_correct_env",
    "build_rlvr_launch_plan": "rl.run_rlvr",
    "build_verl_91_overrides": "rl.run_rlvr",
    "detect_blackwell_sm120": "rl.run_rlvr",
    "managed_lean_repl_server": "rl.run_rlvr",
}


def __getattr__(name: str) -> Any:
    target_mod = _EXPORT_MODULE_MAP.get(name)
    if target_mod is not None:
        from importlib import import_module

        return getattr(import_module(target_mod), name)
    raise AttributeError(f"module 'rl' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
