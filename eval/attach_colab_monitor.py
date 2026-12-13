#!/usr/bin/env python3
"""Attach a hardened `ColabRunner` monitor (with extended wall-clock budget & guaranteed
`finally:` teardown) onto an already-running detached `nohup` job on a live Colab session.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
if str(HIGHMATH_ROOT) not in sys.path:
    sys.path.insert(0, str(HIGHMATH_ROOT))

from eval.launch_qwen3_lean4_colab import _reassemble_lora_chunks  # noqa: E402
from infra.colab_runner import (  # noqa: E402
    ColabJobConfig,
    ColabJobResult,
    ColabRunner,
    DownloadSpec,
    _termination_signal_guard,
    _ts,
    estimate_cu_spent,
    teardown_session,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Attach hardened monitor to live detached Colab job.")
    p.add_argument("--session", required=True)
    p.add_argument("--gpu", default="G4")
    p.add_argument("--run-name", default="qwen3_lean4_v2")
    p.add_argument("--out-dir", default=str(HIGHMATH_ROOT / "outputs" / "sft" / "qwen3_lean4_v2"))
    p.add_argument("--max-wall-sec", type=float, default=21600.0)
    p.add_argument("--max-cu-budget", type=float, default=50.0)
    p.add_argument("--poll-sec", type=float, default=30.0)
    p.add_argument("--prover-slug", default="", help="If set (e.g. goedel_prover_v2_8b), download benchmark_pretrained_provers outputs instead of SFT outputs")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.prover_slug:
        slug = args.prover_slug
        downloads = [
            DownloadSpec(
                remote_path=f"/content/highmath/out/{slug}_summary.json",
                local_path=out_dir / f"{slug}_summary.json",
            ),
            DownloadSpec(
                remote_path=f"/content/highmath/out/{slug}_trajectories.jsonl",
                local_path=out_dir / f"{slug}_trajectories.jsonl",
            ),
            DownloadSpec(
                remote_path="/content/highmath/out/leaderboard_summary.json",
                local_path=out_dir / "leaderboard_summary.json",
            ),
        ]
    else:
        downloads = [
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
        for part_idx in range(10):
            downloads.append(
                DownloadSpec(
                    remote_path=f"/content/highmath/out/lora_part_{part_idx:02d}.tar.gz",
                    local_path=out_dir / f"lora_part_{part_idx:02d}.tar.gz",
                    stage_marker="__QWEN3_LEAN4_SFT_DONE__",
                    required=(part_idx == 0),
                    timeout_sec=360,
                )
            )

    cfg = ColabJobConfig(
        gpus=[args.gpu],
        allow_h100=False,
        poll_sec=args.poll_sec,
        max_wall_sec=args.max_wall_sec,
        max_cu_budget=args.max_cu_budget,
        remote_work_dir="/content/highmath",
    )
    runner = ColabRunner(cfg)
    session = args.session
    gpu = args.gpu
    run_name = args.run_name
    done_marker = "__HIGHMATH_JOB_DONE__"
    remote_log = f"/content/highmath/run_{run_name}.log"
    remote_pid = f"/content/highmath/run_{run_name}.pid"

    endpoint = runner._lookup_session_endpoint(session)
    t0 = time.monotonic()
    completed = False
    stop_reason = "incomplete"
    downloaded_files: list[str] = []
    teardown_ok = False
    last_lines = -1
    checkpointed_markers: set[str] = set()
    stage_markers = sorted({d.stage_marker for d in downloads if d.stage_marker})

    print(
        f"[{_ts()}] [attach] Attached to live session={session!r} (gpu={gpu}, endpoint={endpoint}, "
        f"max_wall_sec={args.max_wall_sec:.0f}s, max_cu_budget={args.max_cu_budget:.1f} CU)",
        flush=True,
    )

    with _termination_signal_guard():
        try:
            while True:
                elapsed = time.monotonic() - t0
                est_cu = estimate_cu_spent(gpu, elapsed, cfg.cu_rates_per_hour)
                if elapsed >= cfg.max_wall_sec:
                    stop_reason = f"max_wall_sec_exceeded ({elapsed:.0f}s >= {cfg.max_wall_sec:.0f}s)"
                    print(f"[{_ts()}] [{run_name}] Circuit breaker tripped: {stop_reason}", flush=True)
                    break
                if est_cu >= cfg.max_cu_budget:
                    stop_reason = f"max_cu_budget_exceeded ({est_cu:.2f} CU >= {cfg.max_cu_budget:.2f} CU)"
                    print(f"[{_ts()}] [{run_name}] Circuit breaker tripped: {stop_reason}", flush=True)
                    break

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
                    "start = max(0, len(lines) - 8) if " + str(last_lines) + " < 0 else " + str(max(0, last_lines)) + "\n"
                    "print(f'STATUS alive={alive} total_lines={len(lines)} done={has_done}')\n"
                    "for ln in lines[start:]:\n"
                    "    print(ln)\n"
                )
                try:
                    out, endpoint = runner.exec_py(session, poll_code, gpu=gpu, endpoint=endpoint, timeout=45, retries=3)
                except Exception as exc:
                    print(f"[{_ts()}] [{run_name}] [warn] Poll hiccup ({exc}); continuing...", flush=True)
                    time.sleep(cfg.poll_sec)
                    continue

                alive = True
                has_done = False
                for ln in out.splitlines():
                    if ln.startswith("STATUS "):
                        kv = dict(part.split("=", 1) for part in ln.split()[1:] if "=" in part)
                        alive = kv.get("alive") == "True"
                        has_done = kv.get("done") == "True"
                        last_lines = int(kv.get("total_lines", max(0, last_lines)))
                    elif not ln.startswith("[colab]") and ln.strip():
                        print(f"[{run_name}] {ln}", flush=True)

                for marker in stage_markers:
                    if marker and marker in out and marker not in checkpointed_markers:
                        checkpointed_markers.add(marker)
                        stage_specs = [d for d in downloads if d.stage_marker == marker]
                        saved, endpoint = runner.download_artifacts(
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

                time.sleep(cfg.poll_sec)

            final_saved, endpoint = runner.download_artifacts(
                session,
                downloads,
                gpu=gpu,
                endpoint=endpoint,
            )
            for fp in final_saved:
                if fp not in downloaded_files:
                    downloaded_files.append(fp)
        finally:
            teardown_ok = teardown_session(
                session,
                colab_bin=cfg.colab_bin,
                endpoint=endpoint,
                colab_state=runner._colab_state,
                retries=3,
                sleep_sec=2.0,
            )

    if not args.prover_slug:
        target_lora_tar = out_dir / "qwen3_lean4_v2_lora_bf16.tar.gz"
        _reassemble_lora_chunks(out_dir, target_lora_tar)

    res = ColabJobResult(
        run_name=run_name,
        gpu=gpu,
        session=session,
        endpoint=endpoint,
        completed=completed,
        stop_reason=stop_reason,
        elapsed_sec=round(time.monotonic() - t0, 3),
        estimated_cu=round(estimate_cu_spent(gpu, time.monotonic() - t0, cfg.cu_rates_per_hour), 4),
        downloaded_files=downloaded_files,
        teardown_ok=teardown_ok,
    )
    import json

    print("[AttachMonitor Result]", json.dumps(asdict(res), indent=2, ensure_ascii=False), flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
