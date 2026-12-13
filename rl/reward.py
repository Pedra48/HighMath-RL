"""veRL 0.9.1 & RLVR-Library compatible Lean 4 reward function for HighMath-RL.

Delegates all code extraction, header preservation, theorem signature binding, and
anti-cheat checks strictly to `lean.parser.bind_and_validate_proof` (single source of
truth), verifies bound code against the pre-warmed `LEAN4_SERVER_URL` HTTP pool, and
keeps scalar `score` (`float`) strictly separable from boolean `is_correct` (`bool`).
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import time
from typing import Any

import requests

from lean.parser import bind_and_validate_proof, has_reasoning_trace

DEFAULT_LEAN4_SERVER_URL = "http://127.0.0.1:18490/verify"
DEFAULT_LEAN4_VERIFY_TIMEOUT = 35


def _resolve_server_url(explicit: str | None = None) -> str:
    return str(explicit or os.environ.get("LEAN4_SERVER_URL", DEFAULT_LEAN4_SERVER_URL)).strip()


def _resolve_verify_timeout(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(1, int(explicit))
    return max(1, int(os.environ.get("LEAN4_VERIFY_TIMEOUT", str(DEFAULT_LEAN4_VERIFY_TIMEOUT))))


def _resolve_diag_path(explicit: str | Path | None = None) -> str:
    if explicit is not None:
        return str(explicit).strip()
    return os.environ.get("LEAN4_REWARD_DIAG_PATH", "").strip()


def _extract_ground_truth(ground_truth: str | Mapping[str, Any]) -> str:
    if isinstance(ground_truth, Mapping):
        return str(ground_truth.get("ground_truth", ""))
    return str(ground_truth or "")


def _log_reward_diag(
    *,
    diag_path: str,
    data_source: str,
    reason: str,
    score: float,
    is_correct: bool,
    has_cot: bool,
    sol_chars: int,
    error: str = "",
) -> None:
    if not diag_path:
        return
    try:
        p = Path(diag_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ds": str(data_source),
            "reason": reason,
            "score": float(score),
            "is_correct": bool(is_correct),
            "has_cot": bool(has_cot),
            "sol_chars": int(sol_chars),
            "err": str(error)[:220],
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def compute_detailed_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | Mapping[str, Any],
    extra_info: Mapping[str, Any] | None = None,
    *,
    server_url: str | None = None,
    timeout: int | None = None,
    diag_path: str | Path | None = None,
    cot_bonus: float = 0.0,
) -> dict[str, Any]:
    """Verify `solution_str` against `ground_truth` and return separable `score` and `is_correct`.

    Returns a dict compatible with `RLVR-Library`'s `Reward vs. Correctness Split` invariant:
      - `score` (`float`): optimization reward (1.0 when verified, plus optional `cot_bonus` if configured).
      - `is_correct` (`bool`): pure binary verification outcome (`True` iff Lean 4 v4.9.0 verified).
      - `acc` (`float`): `1.0` if `is_correct` else `0.0` (for veRL `non_tensor_batch` bridge).
      - `reason` (`str`): `"proved"`, `"no_code_block"`, `"banned_token"`, `"sig_mismatch"`,
        `"compile_err"`, `"http_<code>"`, or `"request_exc"`.
    """
    _ = extra_info
    sol_text = str(solution_str or "")
    gt_text = _extract_ground_truth(ground_truth)
    sol_len = len(sol_text)
    has_cot = bool(has_reasoning_trace(sol_text))
    resolved_diag = _resolve_diag_path(diag_path)

    bound_code, reason = bind_and_validate_proof(sol_text, gt_text)
    if bound_code is None or reason != "ok":
        failure_reason = reason if reason != "ok" else "sig_mismatch"
        _log_reward_diag(
            diag_path=resolved_diag,
            data_source=data_source,
            reason=failure_reason,
            score=0.0,
            is_correct=False,
            has_cot=has_cot,
            sol_chars=sol_len,
        )
        return {
            "score": 0.0,
            "is_correct": False,
            "acc": 0.0,
            "reason": failure_reason,
            "error": "",
            "has_cot": has_cot,
            "bound_code": None,
            "elapsed_s": 0.0,
        }

    url = _resolve_server_url(server_url)
    verify_timeout = _resolve_verify_timeout(timeout)
    t0 = time.monotonic()
    try:
        resp = requests.post(
            url,
            json={"code": bound_code, "allow_sorry": False, "timeout": verify_timeout},
            timeout=verify_timeout + 10,
        )
        elapsed_s = round(time.monotonic() - t0, 3)
        if resp.status_code != 200:
            http_reason = f"http_{resp.status_code}"
            _log_reward_diag(
                diag_path=resolved_diag,
                data_source=data_source,
                reason=http_reason,
                score=0.0,
                is_correct=False,
                has_cot=has_cot,
                sol_chars=sol_len,
            )
            return {
                "score": 0.0,
                "is_correct": False,
                "acc": 0.0,
                "reason": http_reason,
                "error": f"HTTP {resp.status_code}",
                "has_cot": has_cot,
                "bound_code": bound_code,
                "elapsed_s": elapsed_s,
            }

        payload = resp.json()
        if bool(payload.get("ok")):
            raw_score = 1.0 + (float(cot_bonus) if (cot_bonus and has_cot) else 0.0)
            _log_reward_diag(
                diag_path=resolved_diag,
                data_source=data_source,
                reason="proved",
                score=raw_score,
                is_correct=True,
                has_cot=has_cot,
                sol_chars=sol_len,
            )
            return {
                "score": float(raw_score),
                "is_correct": True,
                "acc": 1.0,
                "reason": "proved",
                "error": "",
                "has_cot": has_cot,
                "bound_code": bound_code,
                "elapsed_s": float(payload.get("elapsed_s", elapsed_s)),
            }

        err_msg = str(payload.get("error", ""))
        _log_reward_diag(
            diag_path=resolved_diag,
            data_source=data_source,
            reason="compile_err",
            score=0.0,
            is_correct=False,
            has_cot=has_cot,
            sol_chars=sol_len,
            error=err_msg,
        )
        return {
            "score": 0.0,
            "is_correct": False,
            "acc": 0.0,
            "reason": "compile_err",
            "error": err_msg,
            "has_cot": has_cot,
            "bound_code": bound_code,
            "elapsed_s": float(payload.get("elapsed_s", elapsed_s)),
        }
    except Exception as exc:
        elapsed_s = round(time.monotonic() - t0, 3)
        err_msg = str(exc)
        _log_reward_diag(
            diag_path=resolved_diag,
            data_source=data_source,
            reason="request_exc",
            score=0.0,
            is_correct=False,
            has_cot=has_cot,
            sol_chars=sol_len,
            error=err_msg,
        )
        return {
            "score": 0.0,
            "is_correct": False,
            "acc": 0.0,
            "reason": "request_exc",
            "error": err_msg,
            "has_cot": has_cot,
            "bound_code": bound_code,
            "elapsed_s": elapsed_s,
        }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | Mapping[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> float:
    """veRL 0.9.1 scalar reward entrypoint returning `float` score (`1.0` iff verified, `0.0` otherwise)."""
    res = compute_detailed_score(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )
    return float(res["score"])
