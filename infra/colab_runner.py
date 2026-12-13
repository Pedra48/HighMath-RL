#!/usr/bin/env python3
"""Single hardened Colab GPU execution engine for HighMath-RL.

Replaces all retired one-off `lean_data/launch_*.py` and `attach_*.py` scripts with one
auditable, test-covered execution engine upholding six non-negotiable guarantees:
1. Default GPUs `G4,A100` via `RLVR-Library`'s `grab_gpu`, blocking `H100` unless `allow_h100=True`.
2. `run_retry(..., check=False)` NEVER raises on `TimeoutExpired` or non-zero exit codes.
3. Auto-rebinds pruned local session state via `colab_cli.common.state.client.list_assignments()`.
4. Detached `nohup` remote execution with polling, `max_wall_sec` & CU circuit breakers, and stage checkpoints.
5. `sort_downloads_small_first`: `<5MB` JSON/JSONL/logs download and verify locally BEFORE `.tar.gz` archives.
6. `SIGTERM`/`SIGINT` -> `SystemExit` + `finally:` `colab stop` + server-side `client.unassign(endpoint)` fallback.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, TypeVar
import yaml

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RLVR_ROOT = Path(os.environ.get("RLVR_LIBRARY_ROOT", str(HIGHMATH_ROOT.parent / "RLVR-Library")))
if str(DEFAULT_RLVR_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(DEFAULT_RLVR_ROOT / "scripts"))

from grab_colab_gpu import grab_gpu  # noqa: E402

T = TypeVar("T")

DEFAULT_COLAB_BIN = "/opt/anaconda3/bin/colab"
ARCHIVE_SUFFIXES: tuple[str, ...] = (
    ".tar.gz",
    ".tgz",
    ".tar",
    ".zip",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".whl",
)
SUMMARY_SUFFIXES: tuple[str, ...] = (".json", ".yaml", ".yml", ".toml", ".txt", ".md", ".csv")
LOG_METRIC_SUFFIXES: tuple[str, ...] = (".jsonl", ".log")

DEFAULT_CU_RATES_PER_HOUR: dict[str, float] = {
    "T4": 1.96,
    "L4": 4.82,
    "G4": 5.40,
    "A100": 13.08,
    "H100": 26.50,
}

_MISSING_SESSION_MARKERS: tuple[str, ...] = (
    "not found",
    "no active sessions",
    "pruned",
    "create one with 'colab new'",
)


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def validate_allowed_gpus(gpus: Sequence[str], *, allow_h100: bool = False) -> list[str]:
    """Normalize GPU list and block H100 unless `allow_h100=True` is explicitly set."""
    if isinstance(gpus, str):
        raw_items = [x for x in gpus.split(",")]
    else:
        raw_items = list(gpus)
    normalized = [str(g).strip().upper() for g in raw_items if str(g).strip()]
    if not normalized:
        raise ValueError("At least one GPU type must be specified (e.g. ['G4', 'A100']).")
    if "H100" in normalized and not allow_h100:
        raise ValueError(
            "H100 is blocked by default to protect Colab Compute Unit budget; "
            "pass allow_h100=True (or --allow-h100) explicitly to permit H100."
        )
    return normalized


def estimate_cu_spent(
    gpu: str,
    elapsed_sec: float,
    cu_rates_per_hour: Mapping[str, float] | None = None,
) -> float:
    """Estimate Colab Compute Units consumed over `elapsed_sec` on `gpu`."""
    rates = dict(DEFAULT_CU_RATES_PER_HOUR)
    if cu_rates_per_hour:
        rates.update({str(k).upper(): float(v) for k, v in cu_rates_per_hour.items()})
    rate = rates.get(str(gpu).strip().upper(), rates["A100"])
    return max(0.0, float(elapsed_sec)) / 3600.0 * float(rate)


def run_retry(
    cmd: Sequence[str],
    *,
    check: bool = True,
    timeout: int | float = 180,
    retries: int = 5,
    sleep_sec: float = 5.0,
    capture_output: bool = False,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute `cmd` with retries; when `check=False`, NEVER raises on timeout or non-zero exit code."""
    cmd_list = [str(c) for c in cmd]
    max_attempts = max(1, int(retries))
    last_rc = -1
    last_stdout: str | None = "" if capture_output else None
    last_stderr: str | None = "" if capture_output else None

    for attempt in range(1, max_attempts + 1):
        try:
            run_kwargs: dict[str, Any] = {"text": True, "timeout": timeout}
            if capture_output:
                run_kwargs["capture_output"] = True
            if env is not None:
                run_kwargs["env"] = dict(env)
            proc = subprocess.run(cmd_list, **run_kwargs)
            last_rc = proc.returncode
            last_stdout = getattr(proc, "stdout", None)
            last_stderr = getattr(proc, "stderr", None)
            if proc.returncode == 0:
                return proc
            print(
                f"[{_ts()}] [warn] cmd attempt {attempt}/{max_attempts} rc={proc.returncode}: {cmd_list[:4]}",
                flush=True,
            )
        except subprocess.TimeoutExpired as exc:
            last_rc = -1
            if capture_output:
                out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                last_stdout, last_stderr = out, err
            print(
                f"[{_ts()}] [warn] cmd attempt {attempt}/{max_attempts} timed out after {timeout}s: {cmd_list[:4]}",
                flush=True,
            )
        except OSError as exc:
            last_rc = -1
            if capture_output:
                last_stderr = str(exc)
            if check and attempt >= max_attempts:
                raise
            print(
                f"[{_ts()}] [warn] cmd attempt {attempt}/{max_attempts} OS error ({exc}): {cmd_list[:4]}",
                flush=True,
            )

        if attempt < max_attempts and sleep_sec > 0:
            time.sleep(sleep_sec)

    if not check:
        return subprocess.CompletedProcess(cmd_list, last_rc, stdout=last_stdout, stderr=last_stderr)
    raise RuntimeError(f"Command failed after {max_attempts} retries (rc={last_rc}): {cmd_list}")


@dataclass(frozen=True)
class DownloadSpec:
    """Artifact download specification supporting small-first ordering and stage checkpoints."""

    remote_path: str
    local_path: Path
    expected_max_mb: float | None = None
    timeout_sec: int = 180
    required: bool = False
    stage_marker: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_path", Path(self.local_path))


@dataclass
class ColabJobConfig:
    """Declarative configuration for hardened Colab GPU execution (aligned with `configs/colab.yaml`)."""

    gpus: list[str] = field(default_factory=lambda: ["G4", "A100"])
    allow_h100: bool = False
    high_mem: bool = False
    poll_sec: float = 30.0
    max_wall_sec: float = 10800.0
    max_cu_budget: float = 25.0
    small_first_download: bool = True
    small_file_threshold_mb: float = 5.0
    max_grab_rounds: int = 60
    grab_sleep_sec: float = 30.0
    remote_work_dir: str = "/content/highmath_work"
    colab_bin: str = DEFAULT_COLAB_BIN
    cu_rates_per_hour: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CU_RATES_PER_HOUR))

    def __post_init__(self) -> None:
        self.gpus = validate_allowed_gpus(self.gpus, allow_h100=self.allow_h100)
        if self.poll_sec <= 0:
            raise ValueError(f"poll_sec must be > 0, got {self.poll_sec}")
        if self.max_wall_sec <= 0:
            raise ValueError(f"max_wall_sec must be > 0, got {self.max_wall_sec}")
        if self.max_cu_budget <= 0:
            raise ValueError(f"max_cu_budget must be > 0, got {self.max_cu_budget}")
        if self.small_file_threshold_mb <= 0:
            raise ValueError(f"small_file_threshold_mb must be > 0, got {self.small_file_threshold_mb}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ColabJobConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
        return cls(**dict(raw))


@dataclass
class ColabJobResult:
    """Outcome summary returned by `ColabRunner.run_job`."""

    run_name: str
    gpu: str
    session: str
    endpoint: str | None
    completed: bool
    stop_reason: str
    elapsed_sec: float
    estimated_cu: float
    downloaded_files: list[str]
    teardown_ok: bool


def _extract_download_path_and_size(
    item: Any,
    remote_sizes_bytes: Mapping[str, int] | None,
) -> tuple[str, int | None]:
    if isinstance(item, DownloadSpec):
        rpath = item.remote_path
        known_bytes = (
            remote_sizes_bytes.get(rpath)
            if remote_sizes_bytes and rpath in remote_sizes_bytes
            else (int(item.expected_max_mb * 1024 * 1024) if item.expected_max_mb is not None else None)
        )
        return rpath, known_bytes
    if isinstance(item, Mapping):
        rpath = str(item.get("remote_path") or item.get("remote") or item.get("local_path") or item.get("path") or "")
        if "size_bytes" in item and item["size_bytes"] is not None:
            return rpath, int(item["size_bytes"])
        if "size_mb" in item and item["size_mb"] is not None:
            return rpath, int(float(item["size_mb"]) * 1024 * 1024)
        if "expected_max_mb" in item and item["expected_max_mb"] is not None:
            return rpath, int(float(item["expected_max_mb"]) * 1024 * 1024)
        known_bytes = remote_sizes_bytes.get(rpath) if remote_sizes_bytes and rpath in remote_sizes_bytes else None
        return rpath, known_bytes
    if isinstance(item, (tuple, list)) and len(item) >= 1:
        rpath = str(item[0])
        known_bytes = remote_sizes_bytes.get(rpath) if remote_sizes_bytes and rpath in remote_sizes_bytes else None
        if known_bytes is None and len(item) >= 3 and isinstance(item[2], (int, float)):
            # Treat 3rd element as byte size when >= 4096 (otherwise it is commonly a timeout in seconds)
            if float(item[2]) >= 4096:
                known_bytes = int(item[2])
        return rpath, known_bytes
    rpath = str(item)
    known_bytes = remote_sizes_bytes.get(rpath) if remote_sizes_bytes and rpath in remote_sizes_bytes else None
    return rpath, known_bytes


def _is_archive_path(path_str: str) -> bool:
    lower = path_str.strip().lower()
    return any(lower.endswith(sfx) for sfx in ARCHIVE_SUFFIXES)


def sort_downloads_small_first(
    downloads: Sequence[T],
    *,
    remote_sizes_bytes: Mapping[str, int] | None = None,
    small_threshold_mb: float = 5.0,
) -> list[T]:
    """Sort downloads so `<5MB` JSON/JSONL metrics, summaries, and logs ALWAYS precede `.tar.gz` archives.

    Priority tiers:
      0: `<5MB` summary/config files (`.json`, `.yaml`, `.yml`, `.txt`, `.md`, `.csv`)
      1: `<5MB` line-oriented metrics & logs (`.jsonl`, `.log`)
      2: `<5MB` other non-archive artifacts
      3: `>=5MB` non-archive artifacts
      4: Large weight / environment archives (`.tar.gz`, `.tgz`, `.zip`, `.safetensors`, `.pt`, `.bin`, `.ckpt`)
    """
    threshold_bytes = int(float(small_threshold_mb) * 1024 * 1024)

    def _priority_key(indexed_item: tuple[int, T]) -> tuple[int, int, int]:
        idx, item = indexed_item
        rpath, known_bytes = _extract_download_path_and_size(item, remote_sizes_bytes)
        lower = rpath.strip().lower()
        is_archive = _is_archive_path(lower)
        is_large = known_bytes is not None and known_bytes >= threshold_bytes

        if is_archive:
            tier = 4
        elif is_large:
            tier = 3
        elif lower.endswith(SUMMARY_SUFFIXES):
            tier = 0
        elif lower.endswith(LOG_METRIC_SUFFIXES):
            tier = 1
        else:
            tier = 2

        size_order = int(known_bytes) if known_bytes is not None else 0
        return (tier, size_order, idx)

    return [item for _, item in sorted(enumerate(downloads), key=_priority_key)]


def verify_downloaded_artifact(local_path: str | Path) -> bool:
    """Confirm a downloaded artifact exists on local disk, is non-empty, and (if `.json`) parses cleanly."""
    p = Path(local_path)
    if not p.exists() or not p.is_file():
        return False
    try:
        if p.stat().st_size <= 0:
            return False
        if p.suffix.lower() == ".json":
            json.loads(p.read_text(encoding="utf-8"))
        return True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def _get_colab_state(colab_state: Any | None = None) -> Any | None:
    if colab_state is not None:
        return colab_state
    try:
        import colab_cli.common as colab_common

        return getattr(colab_common, "state", None)
    except Exception:
        return None


def _enum_label(val: Any, default: str) -> str:
    if val is None:
        return default
    if hasattr(val, "value") and isinstance(val.value, str):
        return val.value.upper()
    if hasattr(val, "name") and isinstance(val.name, str):
        return val.name.upper()
    return str(val).upper()


def _infer_gpu_from_session_name(session_name: str) -> str | None:
    parts = session_name.strip().upper().split("_")
    if parts and parts[-1] in {"G4", "A100", "L4", "T4", "H100"}:
        return parts[-1]
    return None


def _build_session_state_entry(session_name: str, assignment: Any) -> Any:
    info = assignment.runtime_proxy_info
    expires_at = info.expires_at() if hasattr(info, "expires_at") and callable(info.expires_at) else getattr(info, "token_expires_at", None)
    payload = {
        "name": session_name,
        "token": str(info.token),
        "url": str(info.url),
        "endpoint": str(assignment.endpoint),
        "token_expires_at": expires_at,
        "variant": _enum_label(getattr(assignment, "variant", "GPU"), "GPU"),
        "accelerator": _enum_label(getattr(assignment, "accelerator", "NONE"), "NONE"),
        "machine_shape": _enum_label(getattr(assignment, "machine_shape", "STANDARD"), "STANDARD"),
    }
    try:
        from colab_cli.state import SessionState

        return SessionState(**payload)
    except Exception:
        return SimpleNamespace(**payload)


def rebind_pruned_session(
    session_name: str,
    *,
    known_endpoint: str | None = None,
    expected_gpu: str | None = None,
    colab_state: Any | None = None,
) -> str | None:
    """Re-adopt a live server-side Colab assignment if local session state was pruned after a restart.

    Queries `colab_cli.common.state.client.list_assignments()` and writes the matching
    `endpoint` + `runtime_proxy_info` token back into `state.store`.
    """
    st = _get_colab_state(colab_state)
    if st is None:
        return None
    try:
        assignments = list(st.client.list_assignments())
    except Exception as exc:
        print(f"[{_ts()}] [warn] Could not list Colab assignments for auto-rebind: {exc}", flush=True)
        return None
    if not assignments:
        return None

    matched: Any | None = None
    if known_endpoint:
        for a in assignments:
            if str(a.endpoint) == str(known_endpoint):
                matched = a
                break

    if matched is None:
        existing_sessions: Mapping[str, Any] = {}
        try:
            existing_sessions = st.store.list() or {}
        except Exception:
            existing_sessions = {}
        bound_other_eps = {
            str(getattr(s, "endpoint", ""))
            for name, s in existing_sessions.items()
            if name != session_name and getattr(s, "endpoint", None)
        }
        candidates = [a for a in assignments if str(a.endpoint) not in bound_other_eps] or assignments
        target_gpu = (expected_gpu or _infer_gpu_from_session_name(session_name) or "").strip().upper()
        if target_gpu:
            gpu_matches = [a for a in candidates if _enum_label(getattr(a, "accelerator", None), "") == target_gpu]
            if len(gpu_matches) == 1:
                matched = gpu_matches[0]
            elif len(gpu_matches) > 1 and not known_endpoint:
                matched = gpu_matches[0]
        if matched is None and len(candidates) == 1:
            matched = candidates[0]

    if matched is None:
        return None

    entry = _build_session_state_entry(session_name, matched)
    st.store.add(entry)
    if isinstance(getattr(st, "_sessions", None), dict):
        st._sessions[session_name] = entry
    print(
        f"[{_ts()}] [rebind] Re-adopted live Colab assignment endpoint='{matched.endpoint}' into session '{session_name}'.",
        flush=True,
    )
    return str(matched.endpoint)


def acquire_colab_gpu(
    cfg: ColabJobConfig,
    *,
    prefix: str,
    grab_fn: Callable[..., tuple[str, str] | None] = grab_gpu,
) -> tuple[str, str] | None:
    """Validate GPU policy (blocking H100 by default) and race allowed GPUs via `grab_gpu`."""
    allowed_gpus = validate_allowed_gpus(cfg.gpus, allow_h100=cfg.allow_h100)
    return grab_fn(
        allowed_gpus,
        prefix=prefix,
        max_rounds=cfg.max_grab_rounds,
        sleep_sec=cfg.grab_sleep_sec,
        high_mem=cfg.high_mem,
        colab_bin=cfg.colab_bin,
    )


def teardown_session(
    session_name: str,
    *,
    colab_bin: str = DEFAULT_COLAB_BIN,
    endpoint: str | None = None,
    colab_state: Any | None = None,
    retries: int = 3,
    sleep_sec: float = 2.0,
) -> bool:
    """Stop `session_name` via CLI and guarantee server-side `client.unassign(endpoint)` fallback."""
    st = _get_colab_state(colab_state)
    resolved_endpoint = endpoint
    if resolved_endpoint is None and st is not None:
        with contextlib.suppress(Exception):
            local_s = st.store.get(session_name)
            if local_s is not None and getattr(local_s, "endpoint", None):
                resolved_endpoint = str(local_s.endpoint)

    stop_proc = run_retry(
        [colab_bin, "stop", "-s", session_name],
        check=False,
        timeout=90,
        retries=retries,
        sleep_sec=sleep_sec,
    )
    cli_ok = stop_proc.returncode == 0
    unassigned_ok = False

    if st is not None:
        try:
            still_assigned = False
            if resolved_endpoint:
                try:
                    live_eps = {str(a.endpoint) for a in st.client.list_assignments()}
                    still_assigned = resolved_endpoint in live_eps
                except Exception:
                    still_assigned = not cli_ok
            if resolved_endpoint and (still_assigned or not cli_ok):
                st.client.unassign(resolved_endpoint)
                unassigned_ok = True
                print(
                    f"[{_ts()}] [teardown] Server-side client.unassign('{resolved_endpoint}') completed.",
                    flush=True,
                )
            with contextlib.suppress(Exception):
                st.store.remove(session_name)
        except Exception as exc:
            print(f"[{_ts()}] [warn] Server-side unassign fallback error for '{session_name}': {exc}", flush=True)

    return bool(cli_ok or unassigned_ok)


@contextlib.contextmanager
def _termination_signal_guard() -> Iterator[None]:
    """Translate SIGTERM/SIGINT into SystemExit so `finally:` GPU teardown always executes."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    prev_handlers: dict[int, Any] = {}

    def _handle_signal(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + int(signum))

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except (OSError, ValueError):
            pass
    try:
        yield
    finally:
        for sig, prev in prev_handlers.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig, prev)


class ColabRunner:
    """Single hardened Colab GPU job lifecycle manager."""

    def __init__(
        self,
        config: ColabJobConfig | None = None,
        *,
        colab_state: Any | None = None,
        grab_fn: Callable[..., tuple[str, str] | None] = grab_gpu,
        retry_sleep_sec: float = 5.0,
    ) -> None:
        self.config = config or ColabJobConfig()
        self._colab_state = colab_state
        self._grab_fn = grab_fn
        self._retry_sleep_sec = retry_sleep_sec

    def build_dry_run_plan(
        self,
        *,
        run_name: str,
        bash_script: str,
        uploads: Sequence[tuple[str | Path, str]] = (),
        downloads: Sequence[DownloadSpec] = (),
    ) -> dict[str, Any]:
        """Construct the complete validated execution plan with zero network or Colab calls."""
        allowed_gpus = validate_allowed_gpus(self.config.gpus, allow_h100=self.config.allow_h100)
        ordered_downloads = (
            sort_downloads_small_first(downloads, small_threshold_mb=self.config.small_file_threshold_mb)
            if self.config.small_first_download
            else list(downloads)
        )
        max_est_cu_by_gpu = {
            g: round(estimate_cu_spent(g, self.config.max_wall_sec, self.config.cu_rates_per_hour), 2)
            for g in allowed_gpus
        }
        return {
            "mode": "dry_run",
            "run_name": run_name,
            "allowed_gpus": allowed_gpus,
            "allow_h100": self.config.allow_h100,
            "poll_sec": self.config.poll_sec,
            "max_wall_sec": self.config.max_wall_sec,
            "max_cu_budget": self.config.max_cu_budget,
            "max_wall_cu_by_gpu": max_est_cu_by_gpu,
            "remote_work_dir": self.config.remote_work_dir,
            "uploads": [{"local": str(src), "remote": dst} for src, dst in uploads],
            "downloads_ordered": [
                {
                    "remote": d.remote_path,
                    "local": str(d.local_path),
                    "is_archive": _is_archive_path(d.remote_path),
                    "stage_marker": d.stage_marker,
                }
                for d in ordered_downloads
            ],
            "script_preview": bash_script.strip().splitlines()[:12],
        }

    def _lookup_session_endpoint(self, session: str) -> str | None:
        st = _get_colab_state(self._colab_state)
        if st is None:
            return None
        with contextlib.suppress(Exception):
            s = st.store.get(session)
            if s is not None and getattr(s, "endpoint", None):
                return str(s.endpoint)
        return None

    def _needs_rebind(self, session: str, proc: subprocess.CompletedProcess[str]) -> bool:
        if proc.returncode == 0:
            return False
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".lower()
        if any(m in combined for m in _MISSING_SESSION_MARKERS):
            return True
        st = _get_colab_state(self._colab_state)
        if st is not None:
            with contextlib.suppress(Exception):
                if st.store.get(session) is None:
                    return True
        return False

    def _run_session_cmd(
        self,
        cmd: Sequence[str],
        *,
        session: str,
        gpu: str,
        endpoint: str | None,
        check: bool,
        timeout: int | float,
        retries: int,
        capture_output: bool = True,
    ) -> tuple[subprocess.CompletedProcess[str], str | None]:
        proc = run_retry(
            cmd,
            check=False,
            timeout=timeout,
            retries=max(1, retries),
            sleep_sec=self._retry_sleep_sec,
            capture_output=capture_output,
        )
        if proc.returncode != 0 and self._needs_rebind(session, proc):
            new_ep = rebind_pruned_session(
                session,
                known_endpoint=endpoint,
                expected_gpu=gpu,
                colab_state=self._colab_state,
            )
            if new_ep is not None:
                endpoint = new_ep
                proc = run_retry(
                    cmd,
                    check=False,
                    timeout=timeout,
                    retries=max(1, retries),
                    sleep_sec=self._retry_sleep_sec,
                    capture_output=capture_output,
                )
        if check and proc.returncode != 0:
            raise RuntimeError(f"Colab command failed (rc={proc.returncode}): {list(cmd)}")
        return proc, endpoint

    def exec_py(
        self,
        session: str,
        code: str,
        *,
        gpu: str = "G4",
        endpoint: str | None = None,
        timeout: int = 60,
        retries: int = 4,
    ) -> tuple[str, str | None]:
        """Execute a Python snippet on `session` with automatic pruned-session rebinding."""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            script_path = Path(tf.name)
        try:
            proc, endpoint = self._run_session_cmd(
                [self.config.colab_bin, "exec", "-s", session, "--timeout", str(timeout), "-f", str(script_path)],
                session=session,
                gpu=gpu,
                endpoint=endpoint,
                check=True,
                timeout=timeout + 30,
                retries=retries,
                capture_output=True,
            )
            return proc.stdout or "", endpoint
        finally:
            script_path.unlink(missing_ok=True)

    def _probe_remote_sizes(
        self,
        session: str,
        remote_paths: Sequence[str],
        *,
        gpu: str,
        endpoint: str | None,
    ) -> tuple[dict[str, int], bool, str | None]:
        if not remote_paths:
            return {}, True, endpoint
        probe_py = (
            "import json, os\n"
            f"paths = {list(remote_paths)!r}\n"
            "res = {p: os.path.getsize(p) for p in paths if os.path.exists(p)}\n"
            "print('__SIZES__' + json.dumps(res))\n"
        )
        try:
            out, endpoint = self.exec_py(session, probe_py, gpu=gpu, endpoint=endpoint, timeout=30, retries=2)
            for ln in out.splitlines():
                if ln.startswith("__SIZES__"):
                    parsed = json.loads(ln[len("__SIZES__") :])
                    return {str(k): int(v) for k, v in parsed.items()}, True, endpoint
        except Exception:
            pass
        return {}, False, endpoint

    def download_artifacts(
        self,
        session: str,
        downloads: Sequence[DownloadSpec],
        *,
        gpu: str = "G4",
        endpoint: str | None = None,
        probe_remote_sizes: bool = True,
    ) -> tuple[list[str], str | None]:
        """Download artifacts strictly small-files-first, verifying `<5MB` metrics/logs before `.tar.gz` weights."""
        if not downloads:
            return [], endpoint
        remote_sizes: dict[str, int] = {}
        probe_ok = False
        if probe_remote_sizes:
            remote_sizes, probe_ok, endpoint = self._probe_remote_sizes(
                session,
                [d.remote_path for d in downloads],
                gpu=gpu,
                endpoint=endpoint,
            )

        ordered = (
            sort_downloads_small_first(
                downloads,
                remote_sizes_bytes=remote_sizes,
                small_threshold_mb=self.config.small_file_threshold_mb,
            )
            if self.config.small_first_download
            else list(downloads)
        )
        threshold_bytes = int(self.config.small_file_threshold_mb * 1024 * 1024)
        small_specs: list[DownloadSpec] = []
        large_specs: list[DownloadSpec] = []
        for spec in ordered:
            if probe_ok and not spec.required and spec.remote_path not in remote_sizes:
                continue
            sz = remote_sizes.get(spec.remote_path)
            if _is_archive_path(spec.remote_path) or (sz is not None and sz >= threshold_bytes):
                large_specs.append(spec)
            else:
                small_specs.append(spec)

        verified_paths: list[str] = []
        # Phase A: Download and verify ALL small (<5MB) JSON/JSONL/log artifacts FIRST
        for spec in small_specs:
            spec.local_path.parent.mkdir(parents=True, exist_ok=True)
            _, endpoint = self._run_session_cmd(
                [self.config.colab_bin, "download", "-s", session, spec.remote_path, str(spec.local_path)],
                session=session,
                gpu=gpu,
                endpoint=endpoint,
                check=False,
                timeout=spec.timeout_sec,
                retries=3,
            )
            if verify_downloaded_artifact(spec.local_path):
                verified_paths.append(str(spec.local_path))
            elif spec.required:
                print(f"[{_ts()}] [warn] Required small artifact missing or empty: {spec.local_path}", flush=True)

        # Phase B: Attempt large / `.tar.gz` weight archives ONLY after small evaluation outputs are safe on disk
        for spec in large_specs:
            sz = remote_sizes.get(spec.remote_path)
            if spec.local_path.exists() and sz is not None and sz > 0 and spec.local_path.stat().st_size == sz:
                verified_paths.append(str(spec.local_path))
                continue
            spec.local_path.parent.mkdir(parents=True, exist_ok=True)
            _, endpoint = self._run_session_cmd(
                [self.config.colab_bin, "download", "-s", session, spec.remote_path, str(spec.local_path)],
                session=session,
                gpu=gpu,
                endpoint=endpoint,
                check=False,
                timeout=spec.timeout_sec,
                retries=2,
            )
            if verify_downloaded_artifact(spec.local_path):
                verified_paths.append(str(spec.local_path))

        return verified_paths, endpoint

    def run_job(
        self,
        *,
        run_name: str,
        bash_script: str,
        uploads: Sequence[tuple[str | Path, str]] = (),
        downloads: Sequence[DownloadSpec] = (),
        done_marker: str = "__HIGHMATH_JOB_DONE__",
        dry_run: bool = False,
    ) -> ColabJobResult | dict[str, Any]:
        """Run a full detached `nohup` Colab GPU job with CU/wall circuit breakers and guaranteed teardown."""
        if dry_run:
            return self.build_dry_run_plan(
                run_name=run_name,
                bash_script=bash_script,
                uploads=uploads,
                downloads=downloads,
            )

        acquired = acquire_colab_gpu(self.config, prefix=f"hm_{run_name}", grab_fn=self._grab_fn)
        if acquired is None:
            raise RuntimeError(f"Could not acquire any Colab GPU from {self.config.gpus} after {self.config.max_grab_rounds} rounds.")

        gpu, session = acquired
        endpoint = self._lookup_session_endpoint(session)
        t0 = time.monotonic()
        completed = False
        stop_reason = "incomplete"
        downloaded_files: list[str] = []
        teardown_ok = False
        work_dir = self.config.remote_work_dir.rstrip("/")
        remote_script = f"{work_dir}/run_{run_name}.sh"
        remote_log = f"{work_dir}/run_{run_name}.log"
        remote_pid = f"{work_dir}/run_{run_name}.pid"

        with _termination_signal_guard():
            try:
                remote_dirs = sorted({work_dir} | {str(Path(rdst).parent) for _, rdst in uploads})
                mkdir_code = (
                    "import os\n"
                    f"for d in {remote_dirs!r}:\n"
                    "    os.makedirs(d, exist_ok=True)\n"
                    "print('dir_ready')\n"
                )
                _, endpoint = self.exec_py(
                    session,
                    mkdir_code,
                    gpu=gpu,
                    endpoint=endpoint,
                )

                for up_idx, (local_src, remote_dst) in enumerate(uploads):
                    if up_idx > 0 and up_idx % 6 == 0:
                        with contextlib.suppress(Exception):
                            _, endpoint = self.exec_py(
                                session,
                                "print('upload_keepalive')",
                                gpu=gpu,
                                endpoint=endpoint,
                                timeout=20,
                                retries=1,
                            )
                    _, endpoint = self._run_session_cmd(
                        [self.config.colab_bin, "upload", "-s", session, str(local_src), remote_dst],
                        session=session,
                        gpu=gpu,
                        endpoint=endpoint,
                        check=True,
                        timeout=240,
                        retries=4,
                    )

                wrapped_script = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "export PYTHONUNBUFFERED=1\n"
                    f"{bash_script.rstrip()}\n"
                    f"echo {done_marker}\n"
                )
                launch_code = (
                    "import pathlib, subprocess\n"
                    f"pathlib.Path({remote_script!r}).write_text({wrapped_script!r}, encoding='utf-8')\n"
                    "subprocess.Popen(\n"
                    f"    ['bash', '-c', 'nohup bash {remote_script} > {remote_log} 2>&1 & echo $! > {remote_pid}'],\n"
                    "    start_new_session=True,\n"
                    ")\n"
                    "print('nohup_started')\n"
                )
                _, endpoint = self.exec_py(session, launch_code, gpu=gpu, endpoint=endpoint)

                last_lines = 0
                checkpointed_markers: set[str] = set()
                stage_markers = sorted({d.stage_marker for d in downloads if d.stage_marker})

                while True:
                    elapsed = time.monotonic() - t0
                    est_cu = estimate_cu_spent(gpu, elapsed, self.config.cu_rates_per_hour)
                    if elapsed >= self.config.max_wall_sec:
                        stop_reason = f"max_wall_sec_exceeded ({elapsed:.0f}s >= {self.config.max_wall_sec:.0f}s)"
                        print(f"[{_ts()}] [{run_name}] Circuit breaker tripped: {stop_reason}", flush=True)
                        break
                    if est_cu >= self.config.max_cu_budget:
                        stop_reason = f"max_cu_budget_exceeded ({est_cu:.2f} CU >= {self.config.max_cu_budget:.2f} CU)"
                        print(f"[{_ts()}] [{run_name}] Circuit breaker tripped: {stop_reason}", flush=True)
                        break

                    time.sleep(self.config.poll_sec)
                    poll_code = (
                        "import os, pathlib\n"
                        f"p = pathlib.Path({remote_log!r})\n"
                        "text = p.read_text(errors='replace') if p.exists() else ''\n"
                        "lines = text.splitlines()\n"
                        f"pid_p = pathlib.Path({remote_pid!r})\n"
                        "pid = int(pid_p.read_text().strip()) if pid_p.exists() else -1\n"
                        "alive = False\n"
                        "if pid > 0:\n"
                        "    try:\n"
                        "        os.kill(pid, 0)\n"
                        "        alive = True\n"
                        "    except OSError:\n"
                        "        alive = False\n"
                        f"has_done = {done_marker!r} in text\n"
                        "print(f'STATUS alive={alive} total_lines={len(lines)} done={has_done}')\n"
                        f"for ln in lines[{last_lines}:]:\n"
                        "    print(ln)\n"
                    )
                    try:
                        out, endpoint = self.exec_py(session, poll_code, gpu=gpu, endpoint=endpoint, timeout=45, retries=3)
                    except Exception as exc:
                        print(f"[{_ts()}] [{run_name}] [warn] Poll hiccup ({exc}); continuing...", flush=True)
                        continue

                    alive = True
                    has_done = False
                    for ln in out.splitlines():
                        if ln.startswith("STATUS "):
                            kv = dict(part.split("=", 1) for part in ln.split()[1:] if "=" in part)
                            alive = kv.get("alive") == "True"
                            has_done = kv.get("done") == "True"
                            last_lines = int(kv.get("total_lines", last_lines))
                        elif not ln.startswith("[colab]") and ln.strip():
                            print(f"[{run_name}] {ln}", flush=True)

                    for marker in stage_markers:
                        if marker and marker in out and marker not in checkpointed_markers:
                            checkpointed_markers.add(marker)
                            stage_specs = [d for d in downloads if d.stage_marker == marker]
                            saved, endpoint = self.download_artifacts(
                                session,
                                stage_specs,
                                gpu=gpu,
                                endpoint=endpoint,
                            )
                            downloaded_files.extend(x for x in saved if x not in downloaded_files)

                    if has_done:
                        completed = True
                        stop_reason = "completed"
                        break
                    if not alive:
                        stop_reason = "process_exited_early"
                        break

                final_saved, endpoint = self.download_artifacts(
                    session,
                    downloads,
                    gpu=gpu,
                    endpoint=endpoint,
                )
                for p in final_saved:
                    if p not in downloaded_files:
                        downloaded_files.append(p)
            finally:
                teardown_ok = teardown_session(
                    session,
                    colab_bin=self.config.colab_bin,
                    endpoint=endpoint,
                    colab_state=self._colab_state,
                    retries=3,
                    sleep_sec=min(2.0, self._retry_sleep_sec),
                )

        total_elapsed = time.monotonic() - t0
        return ColabJobResult(
            run_name=run_name,
            gpu=gpu,
            session=session,
            endpoint=endpoint,
            completed=completed,
            stop_reason=stop_reason,
            elapsed_sec=round(total_elapsed, 3),
            estimated_cu=round(estimate_cu_spent(gpu, total_elapsed, self.config.cu_rates_per_hour), 4),
            downloaded_files=downloaded_files,
            teardown_ok=teardown_ok,
        )


def _parse_colon_pair(spec: str, flag: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"Expected SRC:DST for {flag}, got {spec!r}")
    lhs, rhs = spec.split(":", 1)
    return lhs.strip(), rhs.strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hardened Colab GPU execution engine for HighMath-RL.")
    p.add_argument("--config", default=str(HIGHMATH_ROOT / "configs" / "colab.yaml"), help="Path to colab.yaml.")
    p.add_argument("--run-name", required=True, help="Short identifier for session & remote logs.")
    p.add_argument("--script", default="nvidia-smi", help="Bash command or script body to execute via detached nohup.")
    p.add_argument("--script-file", default=None, help="Optional local bash script file overriding --script.")
    p.add_argument("--gpus", default=None, help="Comma-separated GPU override (e.g. G4,A100).")
    p.add_argument("--allow-h100", action="store_true", help="Explicitly allow H100 allocation.")
    p.add_argument("--max-wall-sec", type=float, default=None, help="Override max wall-clock seconds.")
    p.add_argument("--max-cu-budget", type=float, default=None, help="Override max estimated CU circuit breaker.")
    p.add_argument("--poll-sec", type=float, default=None, help="Override remote polling interval in seconds.")
    p.add_argument("--upload", action="append", default=[], metavar="LOCAL:REMOTE", help="Upload file pair.")
    p.add_argument("--download", action="append", default=[], metavar="REMOTE:LOCAL", help="Download artifact pair.")
    p.add_argument("--dry-run", action="store_true", help="Print validated execution plan with 0 network/Colab calls.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config)
    raw_cfg: dict[str, Any] = (
        dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}) if cfg_path.exists() else {}
    )
    if args.allow_h100:
        raw_cfg["allow_h100"] = True
    if args.gpus is not None:
        raw_cfg["gpus"] = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if args.max_wall_sec is not None:
        raw_cfg["max_wall_sec"] = float(args.max_wall_sec)
    if args.max_cu_budget is not None:
        raw_cfg["max_cu_budget"] = float(args.max_cu_budget)
    if args.poll_sec is not None:
        raw_cfg["poll_sec"] = float(args.poll_sec)

    cfg = ColabJobConfig(**raw_cfg)
    script_body = Path(args.script_file).read_text(encoding="utf-8") if args.script_file else args.script
    uploads = [_parse_colon_pair(u, "--upload") for u in args.upload]
    downloads = [
        DownloadSpec(remote_path=rem, local_path=Path(loc))
        for rem, loc in (_parse_colon_pair(d, "--download") for d in args.download)
    ]

    runner = ColabRunner(cfg)
    res = runner.run_job(
        run_name=args.run_name,
        bash_script=script_body,
        uploads=uploads,
        downloads=downloads,
        dry_run=args.dry_run,
    )
    if isinstance(res, dict):
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return 0
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False), flush=True)
    return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
