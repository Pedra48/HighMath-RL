"""Hardened Colab GPU execution infrastructure for HighMath-RL."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ARCHIVE_SUFFIXES",
    "DEFAULT_CU_RATES_PER_HOUR",
    "ColabJobConfig",
    "ColabJobResult",
    "ColabRunner",
    "DownloadSpec",
    "acquire_colab_gpu",
    "estimate_cu_spent",
    "rebind_pruned_session",
    "run_retry",
    "sort_downloads_small_first",
    "teardown_session",
    "validate_allowed_gpus",
    "verify_downloaded_artifact",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from importlib import import_module

        mod = import_module("infra.colab_runner")
        return getattr(mod, name)
    raise AttributeError(f"module 'infra' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
