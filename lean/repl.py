"""Persistent PTY-backed Lean 4 v4.9.0 REPL client and multi-worker HTTP verification server."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import time
from typing import Any

try:
    from lean.parser import strip_comments
except ImportError:  # pragma: no cover - direct script execution fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from lean.parser import strip_comments

DEFAULT_HEADER = (
    "import Mathlib\n"
    "import Aesop\n\n"
    "set_option maxHeartbeats 0\n\n"
    "open BigOperators Real Nat Topology Rat\n"
)

_STANDARD_IMPORT_ROOTS = ("Mathlib", "Aesop", "Init", "Std", "Batteries")

_TRIVIAL_PROBE_TACTIC = (
    "first | rfl | trivial | tauto | simp | norm_num | linarith | ring | omega | aesop"
)


def strip_standard_imports(code: str) -> tuple[str, bool]:
    """Strip standard ``import Mathlib`` / ``import Aesop`` lines for pre-warmed ``env=0`` execution.

    Returns:
        ``(body_without_imports, can_use_prewarmed_env)``
    """
    lines = code.splitlines()
    kept: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("import "):
            mods = s[len("import ") :].strip().split()
            if not mods:
                return code, False
            for mod in mods:
                if not any(
                    mod == root or mod.startswith(f"{root}.") for root in _STANDARD_IMPORT_ROOTS
                ):
                    return code, False
            continue
        kept.append(ln)
    return "\n".join(kept).strip(), True


def ensure_sorry_ending(code: str) -> str:
    """Ensure a formalized statement skeleton ends with ``:= by sorry``."""
    s = code.strip()
    if not s:
        return s
    clean = strip_comments(s).strip()
    if re.search(r"\bsorry\b", clean):
        return s
    if clean.endswith(":= by"):
        return s + "\n  sorry"
    if clean.endswith(":="):
        return s + " by sorry"
    return s


def make_trivial_probe(body: str) -> str:
    """Replace the proof placeholder ``sorry`` with a one-liner triviality probe tactic."""
    # Handle term-mode `:= sorry` without `by` cleanly
    term_matches = list(re.finditer(r":=\s*sorry\b", body))
    if term_matches:
        m = term_matches[-1]
        return body[: m.start()] + f":= by {_TRIVIAL_PROBE_TACTIC}" + body[m.end() :]

    matches = list(re.finditer(r"\bsorry\b", body))
    if not matches:
        return body
    m = matches[-1]
    return body[: m.start()] + _TRIVIAL_PROBE_TACTIC + body[m.end() :]


def _resolve_default_mathlib_dir(mathlib_dir: str | Path) -> str:
    p = Path(mathlib_dir)
    if p.exists():
        return str(p)
    # Check sibling alias between /content/lean49_env/project and /content/lean49_env/mathlib4
    if p.name == "mathlib4" and (p.parent / "project").exists():
        return str(p.parent / "project")
    if p.name == "project" and (p.parent / "mathlib4").exists():
        return str(p.parent / "mathlib4")
    return str(p)


class PersistentLeanRepl:
    """Fast persistent ``lake exe repl`` worker with pre-warmed Mathlib4 ``env=0``.

    Uses ``stdin=PIPE`` (avoiding canonical 4KB TTY input line limits) paired with
    ``stdout=pty.openpty()`` (forcing glibc line-buffered flushing on Lean REPL's ``IO.println``),
    incremental ``JSONDecoder().raw_decode``, and ``allow_restart=False`` during ``_start()``
    pre-warming to prevent recursive restart deadlocks.
    """

    def __init__(
        self,
        mathlib_dir: str | Path = "/content/lean49_env/project",
        lake_bin: str | Path | None = None,
        shard_id: int = 0,
        *,
        header: str = DEFAULT_HEADER,
        startup_timeout: int = 180,
    ) -> None:
        self.mathlib_dir = _resolve_default_mathlib_dir(mathlib_dir)
        self.lake_bin = str(lake_bin or (Path.home() / ".elan" / "bin" / "lake"))
        self.shard_id = shard_id
        self.header = header
        self.startup_timeout = startup_timeout
        self.proc: subprocess.Popen[bytes] | None = None
        self.master_fd: int | None = None
        self.env_id: int | None = None
        self._buf = bytearray()
        self._start()

    def __enter__(self) -> PersistentLeanRepl:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _start(self) -> None:
        import pty

        self.close()
        self._buf = bytearray()
        master_fd, slave_fd = pty.openpty()
        env = os.environ.copy()
        lake_dir = os.path.dirname(self.lake_bin)
        if lake_dir:
            env["PATH"] = f"{lake_dir}:{env.get('PATH', '')}"
        try:
            self.proc = subprocess.Popen(
                [self.lake_bin, "exe", "repl"],
                cwd=self.mathlib_dir,
                stdin=subprocess.PIPE,
                stdout=slave_fd,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env=env,
                close_fds=True,
            )
        except Exception:
            os.close(master_fd)
            raise
        finally:
            os.close(slave_fd)
        self.master_fd = master_fd

        t0 = time.time()
        resp = self._send({"cmd": self.header}, timeout=self.startup_timeout, allow_restart=False)
        if not isinstance(resp, dict) or "env" not in resp:
            self.close()
            raise RuntimeError(f"Failed to pre-warm Mathlib4 REPL (shard {self.shard_id}): {resp}")
        self.env_id = int(resp["env"])
        print(
            f"[REPL shard {self.shard_id}] Pre-warmed env={self.env_id} in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _pop_json_from_buf(self) -> dict[str, Any] | None:
        text = self._buf.decode("utf-8", errors="ignore")
        start = text.find("{")
        if start < 0:
            return None
        try:
            obj, end = json.JSONDecoder().raw_decode(text, start)
        except json.JSONDecodeError:
            return None
        consumed_bytes = len(text[:end].encode("utf-8"))
        del self._buf[:consumed_bytes]
        if isinstance(obj, dict):
            return obj
        return {"_error": f"non_dict_json: {type(obj)}"}

    def _send(
        self,
        payload: dict[str, Any],
        timeout: int = 45,
        *,
        allow_restart: bool = True,
    ) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.master_fd is not None
        import select

        msg = (json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")
        try:
            self.proc.stdin.write(msg)
            self.proc.stdin.flush()
        except BrokenPipeError:
            if allow_restart:
                self._start()
            return {"_error": "broken_pipe"}

        fd = self.master_fd
        deadline = time.time() + timeout
        while True:
            parsed = self._pop_json_from_buf()
            if parsed is not None:
                return parsed
            rem = deadline - time.time()
            if rem <= 0:
                if allow_restart:
                    self._start()
                return {"_error": f"timeout_{timeout}s"}
            ready, _, _ = select.select([fd], [], [], min(rem, 1.0))
            if not ready:
                if self.proc.poll() is not None:
                    if allow_restart:
                        self._start()
                    return {"_error": "repl_crashed"}
                continue
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                if allow_restart:
                    self._start()
                return {"_error": "repl_eof"}
            self._buf.extend(chunk)

    def check_statement(
        self,
        code: str,
        *,
        allow_sorry: bool = True,
        timeout: int = 35,
    ) -> tuple[bool, str]:
        """Verify ``code`` against pre-warmed Mathlib4 ``env=0``."""
        if not code or not re.search(r"\b(?:theorem|lemma|example)\b", strip_comments(code)):
            return False, "missing theorem declaration"
        body, can_prewarm = strip_standard_imports(code)
        if not can_prewarm:
            return False, "non-standard import"
        if not body:
            return False, "empty body"
        resp = self._send({"cmd": body, "env": self.env_id}, timeout=timeout)
        if "_error" in resp:
            return False, str(resp["_error"])
        msgs = resp.get("messages") or []
        errors = [m.get("data", str(m)) for m in msgs if m.get("severity") == "error"]
        if errors:
            return False, "\n".join(errors)[:2000]
        if not allow_sorry:
            sorries = resp.get("sorries") or []
            if sorries or any("sorry" in str(m.get("data", "")) for m in msgs):
                return False, "contains sorry"
        return True, ""

    def verify_proof(self, code: str, *, timeout: int = 35) -> tuple[bool, str]:
        """Verify a complete proof (``allow_sorry=False``)."""
        return self.check_statement(code, allow_sorry=False, timeout=timeout)

    def close(self) -> None:
        if self.master_fd is not None:
            try:
                os.close(self.master_fd)
            except OSError:
                pass
            self.master_fd = None
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=3)
            except Exception:
                pass
            self.proc = None


class ReplPool:
    """Thread-safe queue pool of pre-warmed ``PersistentLeanRepl`` workers."""

    def __init__(
        self,
        n_workers: int,
        mathlib_dir: str | Path = "/content/lean49_env/project",
        lake_bin: str | Path | None = None,
        *,
        repl_factory: Any = PersistentLeanRepl,
    ) -> None:
        self.pool: queue.Queue[Any] = queue.Queue()
        resolved_dir = _resolve_default_mathlib_dir(mathlib_dir)
        resolved_lake = str(lake_bin or (Path.home() / ".elan" / "bin" / "lake"))
        print(
            f"[LeanServer] Pre-warming {n_workers} Lean 4 REPL workers from {resolved_dir}...",
            flush=True,
        )
        for i in range(n_workers):
            repl = repl_factory(resolved_dir, resolved_lake, shard_id=i)
            self.pool.put(repl)
        print(f"[LeanServer] All {n_workers} REPL workers ready!", flush=True)

    def verify(self, code: str, *, allow_sorry: bool = False, timeout: int = 35) -> dict[str, Any]:
        repl = self.pool.get()
        t0 = time.time()
        try:
            ok, err = repl.check_statement(code, allow_sorry=allow_sorry, timeout=timeout)
            return {"ok": ok, "error": err, "elapsed_s": round(time.time() - t0, 3)}
        finally:
            self.pool.put(repl)

    def close(self) -> None:
        while not self.pool.empty():
            try:
                self.pool.get_nowait().close()
            except Exception:
                pass


def default_worker_count(requested: int = 0) -> int:
    """Compute a RAM-safe number of persistent Mathlib4 REPL workers (~6.5 GB each)."""
    if requested > 0:
        return requested
    avail_gb = 32.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as mf:
            for ln in mf:
                if ln.startswith("MemAvailable:"):
                    avail_gb = int(ln.split()[1]) / (1024 * 1024)
                    break
    except Exception:
        pass
    return max(2, min(8, (os.cpu_count() or 4) // 2, int(max(12.0, avail_gb - 20.0) // 6.5)))


def make_handler(pool: ReplPool) -> type[BaseHTTPRequestHandler]:
    """Create a ``BaseHTTPRequestHandler`` subclass serving ``/health`` and ``/verify``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet per-request logging

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "free_workers": pool.pool.qsize()}).encode(
                    "utf-8"
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/verify":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                code = str(req.get("code", ""))
                allow_sorry = bool(req.get("allow_sorry", False))
                timeout = int(req.get("timeout", 35))
                res = pool.verify(code, allow_sorry=allow_sorry, timeout=timeout)
                body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                body = json.dumps({"ok": False, "error": f"bad_request: {exc}"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    return Handler


def create_repl_http_server(
    mathlib_dir: str | Path = "/content/lean49_env/project",
    lake_bin: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 18490,
    workers: int = 0,
    pool: ReplPool | None = None,
) -> tuple[ThreadingHTTPServer, ReplPool]:
    """Instantiate a ``ThreadingHTTPServer`` and ``ReplPool`` without blocking."""
    active_pool = pool or ReplPool(default_worker_count(workers), mathlib_dir, lake_bin)
    server = ThreadingHTTPServer((host, port), make_handler(active_pool))
    return server, active_pool


def run_repl_http_server(
    mathlib_dir: str | Path = "/content/lean49_env/project",
    lake_bin: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 18490,
    workers: int = 0,
    pool: ReplPool | None = None,
) -> int:
    """Start the threaded Lean 4 v4.9.0 HTTP verification server and serve until interrupted."""
    owns_pool = pool is None
    server, active_pool = create_repl_http_server(
        mathlib_dir=mathlib_dir,
        lake_bin=lake_bin,
        host=host,
        port=port,
        workers=workers,
        pool=pool,
    )
    bound_host, bound_port = server.server_address[:2]
    print(f"[LeanServer] Listening on http://{bound_host}:{bound_port}/verify", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if owns_pool:
            active_pool.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Pre-warmed Lean 4 v4.9.0 REPL HTTP server for veRL RLVR."
    )
    p.add_argument("--mathlib-dir", default="/content/lean49_env/project")
    p.add_argument("--lake-bin", default=str(Path.home() / ".elan" / "bin" / "lake"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18490)
    p.add_argument("--workers", type=int, default=0, help="0 = auto RAM-capped")
    args = p.parse_args(argv)
    return run_repl_http_server(
        mathlib_dir=args.mathlib_dir,
        lake_bin=args.lake_bin,
        host=args.host,
        port=args.port,
        workers=args.workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
