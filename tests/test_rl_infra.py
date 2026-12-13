"""Mocked CPU-only test suite for HighMath-RL `infra/`, `rl/`, and `configs/` (0 GPU / 0 Colab CU)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest
import requests
import yaml

from infra.colab_runner import (
    ColabJobConfig,
    ColabRunner,
    DownloadSpec,
    estimate_cu_spent,
    main as colab_runner_main,
    rebind_pruned_session,
    run_retry,
    sort_downloads_small_first,
    teardown_session,
    validate_allowed_gpus,
)
from rl.reward import compute_detailed_score, compute_score
from rl.run_rlvr import (
    build_rlvr_launch_plan,
    build_verl_91_overrides,
    load_and_validate_rlvr_recipe,
    main as run_rlvr_main,
)
from rl.self_correct_env import (
    build_self_correction_messages,
    build_self_correction_prompt,
    mix_whole_and_correction_dataset,
)

HIGHMATH_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = HIGHMATH_ROOT / "configs"


# =============================================================================
# 1. Hardened Colab Execution Engine (`infra/colab_runner.py`)
# =============================================================================


def test_run_retry_check_false_never_raises_on_timeout_or_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def always_timeout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1))

    monkeypatch.setattr(subprocess, "run", always_timeout)
    res_to = run_retry(["colab", "download", "-s", "s1"], check=False, timeout=1, retries=3, sleep_sec=0.0)
    assert isinstance(res_to, subprocess.CompletedProcess)
    assert res_to.returncode == -1
    assert len(calls) == 3

    calls.clear()

    def always_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 7, stdout="", stderr="proxy error")

    monkeypatch.setattr(subprocess, "run", always_fail)
    res_rc = run_retry(["colab", "stop", "-s", "s1"], check=False, timeout=1, retries=2, sleep_sec=0.0)
    assert isinstance(res_rc, subprocess.CompletedProcess)
    assert res_rc.returncode == 7
    assert len(calls) == 2

    with pytest.raises(RuntimeError, match="Command failed after 2 retries"):
        run_retry(["colab", "upload", "-s", "s1"], check=True, timeout=1, retries=2, sleep_sec=0.0)


def test_run_retry_recovers_after_transient_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    def flaky_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", flaky_run)
    res = run_retry(["echo", "ok"], check=True, timeout=1, retries=3, sleep_sec=0.0, capture_output=True)
    assert res.returncode == 0
    assert attempts == 2


def test_h100_blocked_by_default_unless_allow_h100_true() -> None:
    assert validate_allowed_gpus(["g4", "a100"]) == ["G4", "A100"]

    with pytest.raises(ValueError, match="H100 is blocked by default"):
        validate_allowed_gpus(["G4", "H100"])

    with pytest.raises(ValueError, match="H100 is blocked by default"):
        ColabJobConfig(gpus=["A100", "H100"], allow_h100=False)

    cfg_ok = ColabJobConfig(gpus=["A100", "H100"], allow_h100=True)
    assert cfg_ok.gpus == ["A100", "H100"]


def test_sort_downloads_small_first_strict_ordering() -> None:
    specs = [
        DownloadSpec("/content/out/lora_adapter.tar.gz", Path("out/lora_adapter.tar.gz"), expected_max_mb=170.0),
        DownloadSpec("/content/out/eval_generations.jsonl", Path("out/eval_generations.jsonl"), expected_max_mb=1.2),
        DownloadSpec("/content/out/merged.safetensors", Path("out/merged.safetensors"), expected_max_mb=800.0),
        DownloadSpec("/content/out/eval_summary.json", Path("out/eval_summary.json"), expected_max_mb=0.02),
        DownloadSpec("/content/out/huge_dump.jsonl", Path("out/huge_dump.jsonl"), expected_max_mb=12.0),
        DownloadSpec("/content/out/remote_run.log", Path("out/remote_run.log"), expected_max_mb=0.2),
        DownloadSpec("/content/out/train_metrics.json", Path("out/train_metrics.json"), expected_max_mb=0.01),
    ]
    ordered = sort_downloads_small_first(specs)
    ordered_names = [d.local_path.name for d in ordered]

    # Small <5MB JSONs first, then <5MB JSONL/logs, then >=5MB non-archives, then .tar.gz / .safetensors LAST
    assert ordered_names[:2] == ["train_metrics.json", "eval_summary.json"]
    assert ordered_names[2:4] == ["remote_run.log", "eval_generations.jsonl"]
    assert ordered_names[4] == "huge_dump.jsonl"
    assert set(ordered_names[5:]) == {"lora_adapter.tar.gz", "merged.safetensors"}

    # Also verify plain string / tuple inputs work seamlessly
    raw_paths = ["weights.tar.gz", "trace.jsonl", "run.log", "summary.json"]
    assert sort_downloads_small_first(raw_paths) == ["summary.json", "trace.jsonl", "run.log", "weights.tar.gz"]


class _FakeStore:
    def __init__(self) -> None:
        self.sessions: dict[str, Any] = {}

    def get(self, name: str) -> Any | None:
        return self.sessions.get(name)

    def add(self, session_state: Any) -> None:
        self.sessions[session_state.name] = session_state

    def remove(self, name: str) -> None:
        self.sessions.pop(name, None)

    def list(self) -> dict[str, Any]:
        return dict(self.sessions)


class _FakeClient:
    def __init__(self, assignments: list[Any]) -> None:
        self.assignments = list(assignments)
        self.unassigned: list[str] = []

    def list_assignments(self) -> list[Any]:
        return list(self.assignments)

    def unassign(self, endpoint: str) -> None:
        self.unassigned.append(endpoint)
        self.assignments = [a for a in self.assignments if a.endpoint != endpoint]


def _make_fake_colab_state(endpoint: str = "ep-g4-live-001", gpu: str = "G4") -> SimpleNamespace:
    proxy_info = SimpleNamespace(
        token="proxy-tok-xyz",
        url="https://colab-runtime-proxy.example",
        expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
    )
    assignment = SimpleNamespace(
        endpoint=endpoint,
        accelerator=SimpleNamespace(value=gpu),
        variant=SimpleNamespace(name="GPU"),
        machine_shape=SimpleNamespace(name="STANDARD"),
        runtime_proxy_info=proxy_info,
    )
    return SimpleNamespace(store=_FakeStore(), client=_FakeClient([assignment]), _sessions={})


def test_auto_rebind_pruned_local_session_on_exec(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_state = _make_fake_colab_state(endpoint="ep-g4-99", gpu="G4")
    # Local store starts empty (simulating pruned sessions.json after restart)
    assert fake_state.store.get("hm_smoke_g4") is None

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        if "exec" in cmd:
            if fake_state.store.get("hm_smoke_g4") is None:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="[colab] Session 'hm_smoke_g4' not found.")
            return subprocess.CompletedProcess(cmd, 0, stdout="rebound_exec_ok\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    cfg = ColabJobConfig(gpus=["G4"], poll_sec=0.01)
    runner = ColabRunner(cfg, colab_state=fake_state, retry_sleep_sec=0.0)
    out, ep = runner.exec_py("hm_smoke_g4", "print('rebound_exec_ok')", gpu="G4", retries=1)

    assert "rebound_exec_ok" in out
    assert ep == "ep-g4-99"
    restored = fake_state.store.get("hm_smoke_g4")
    assert restored is not None
    assert restored.endpoint == "ep-g4-99"
    assert restored.token == "proxy-tok-xyz"

    # Direct call to rebind_pruned_session also works deterministically
    fake_state.store.remove("hm_smoke_g4")
    assert rebind_pruned_session("hm_smoke_g4", known_endpoint="ep-g4-99", colab_state=fake_state) == "ep-g4-99"


def test_finally_cleanup_guarantees_stop_and_server_unassign_on_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_state = _make_fake_colab_state(endpoint="ep-a100-leak-guard", gpu="A100")
    fake_state.store.add(SimpleNamespace(name="hm_crash_a100", endpoint="ep-a100-leak-guard"))
    stop_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        if "exec" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="dir_ready\n", stderr="")
        if "upload" in cmd:
            # Simulate persistent upload failure causing run_job to raise mid-flight
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="broken pipe")
        if "stop" in cmd:
            stop_cmds.append(list(cmd))
            # Even if `colab stop` fails with non-zero, server-side client.unassign MUST fire!
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="cli stop timeout")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    dummy_local = tmp_path / "payload.txt"
    dummy_local.write_text("hello", encoding="utf-8")

    cfg = ColabJobConfig(gpus=["A100"], poll_sec=0.01)
    runner = ColabRunner(
        cfg,
        colab_state=fake_state,
        grab_fn=lambda *a, **kw: ("A100", "hm_crash_a100"),
        retry_sleep_sec=0.0,
    )

    with pytest.raises(RuntimeError, match="Colab command failed"):
        runner.run_job(
            run_name="crash",
            bash_script="echo should_not_reach",
            uploads=[(dummy_local, "/content/highmath_work/payload.txt")],
        )

    assert len(stop_cmds) >= 1
    assert stop_cmds[0][-3:] == ["stop", "-s", "hm_crash_a100"]
    assert fake_state.client.unassigned == ["ep-a100-leak-guard"]


def test_download_artifacts_saves_small_files_before_tar_gz_and_dry_run_zero_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    download_order: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        if "exec" in cmd:
            sizes = {
                "/remote/lora_adapter.tar.gz": 170 * 1024 * 1024,
                "/remote/eval_summary.json": 512,
                "/remote/eval_verified.jsonl": 4096,
            }
            return subprocess.CompletedProcess(cmd, 0, stdout="__SIZES__" + json.dumps(sizes) + "\n", stderr="")
        if "download" in cmd:
            rem, loc = cmd[-2], Path(cmd[-1])
            download_order.append(Path(rem).name)
            loc.parent.mkdir(parents=True, exist_ok=True)
            if rem.endswith(".json"):
                # Verify summary JSON is NOT yet outnumbered by tar.gz when written
                assert "lora_adapter.tar.gz" not in download_order
                loc.write_text(json.dumps({"pass@8": 0.25}), encoding="utf-8")
            elif rem.endswith(".jsonl"):
                assert "lora_adapter.tar.gz" not in download_order
                loc.write_text('{"id":"wb_ch02_015","ok":true}\n', encoding="utf-8")
            else:
                # By the time tar.gz starts downloading, both small files MUST already exist on local disk!
                assert (tmp_path / "eval_summary.json").exists()
                assert (tmp_path / "eval_verified.jsonl").exists()
                loc.write_bytes(b"fake_tar_gz_payload")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = ColabRunner(ColabJobConfig(), retry_sleep_sec=0.0)
    saved, _ = runner.download_artifacts(
        "hm_s1_g4",
        [
            DownloadSpec("/remote/lora_adapter.tar.gz", tmp_path / "lora_adapter.tar.gz"),
            DownloadSpec("/remote/eval_verified.jsonl", tmp_path / "eval_verified.jsonl"),
            DownloadSpec("/remote/eval_summary.json", tmp_path / "eval_summary.json"),
        ],
    )
    assert download_order == ["eval_summary.json", "eval_verified.jsonl", "lora_adapter.tar.gz"]
    assert len(saved) == 3
    assert teardown_session("nonexistent", colab_state=_make_fake_colab_state("ep-z"), endpoint="ep-z", retries=1, sleep_sec=0.0)

    # Verify --dry-run makes ZERO subprocess calls
    def forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected subprocess call during --dry-run: {args}")

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)
    rc = colab_runner_main(
        [
            "--config",
            str(CONFIGS_DIR / "colab.yaml"),
            "--run-name",
            "dry_test",
            "--download",
            "/remote/lora.tar.gz:out/lora.tar.gz",
            "--download",
            "/remote/summary.json:out/summary.json",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert estimate_cu_spent("G4", 1800.0) == pytest.approx(2.70)


def test_colab_runner_mid_run_stage_checkpoint_and_cu_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_state = _make_fake_colab_state(endpoint="ep-g4-cb", gpu="G4")
    fake_state.store.add(SimpleNamespace(name="hm_stage_g4", endpoint="ep-g4-cb"))
    exec_count = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal exec_count
        _ = kwargs
        if "exec" in cmd:
            exec_count += 1
            if exec_count == 1:
                return subprocess.CompletedProcess(cmd, 0, stdout="dir_ready\n", stderr="")
            if exec_count == 2:
                return subprocess.CompletedProcess(cmd, 0, stdout="nohup_started\n", stderr="")
            if exec_count == 3:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="STATUS alive=True total_lines=2 done=True\n__STAGE1_DONE__\n__HIGHMATH_JOB_DONE__\n",
                    stderr="",
                )
            sizes = {
                "/content/highmath_work/stage1.json": 128,
                "/content/highmath_work/final.json": 128,
            }
            return subprocess.CompletedProcess(cmd, 0, stdout="__SIZES__" + json.dumps(sizes) + "\n", stderr="")
        if "download" in cmd:
            loc = Path(cmd[-1])
            loc.parent.mkdir(parents=True, exist_ok=True)
            loc.write_text('{"ok": true}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "stop" in cmd:
            fake_state.client.unassign("ep-g4-cb")
            return subprocess.CompletedProcess(cmd, 0, stdout="stopped\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cfg = ColabJobConfig(gpus=["G4"], poll_sec=0.001, max_wall_sec=60.0, max_cu_budget=10.0)
    runner = ColabRunner(
        cfg,
        colab_state=fake_state,
        grab_fn=lambda *a, **kw: ("G4", "hm_stage_g4"),
        retry_sleep_sec=0.0,
    )
    res = runner.run_job(
        run_name="stage_job",
        bash_script="echo running",
        downloads=[
            DownloadSpec(
                "/content/highmath_work/stage1.json",
                tmp_path / "stage1.json",
                stage_marker="__STAGE1_DONE__",
            ),
            DownloadSpec("/content/highmath_work/final.json", tmp_path / "final.json"),
        ],
    )
    assert not isinstance(res, dict)
    assert res.completed is True
    assert res.teardown_ok is True
    assert (tmp_path / "stage1.json").exists()
    assert (tmp_path / "final.json").exists()


# =============================================================================
# 2. Lean 4 Reward Function (`rl/reward.py`)
# =============================================================================

GT_THEOREM = """import Mathlib
import Aesop
set_option maxHeartbeats 0
open BigOperators Real Nat Topology Rat

theorem highmath_comm (a b : Nat) : a + b = b + a := by sorry"""


def test_reward_anti_cheat_and_http_repl_mock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    diag_file = tmp_path / "reward_diag.jsonl"
    monkeypatch.setenv("LEAN4_SERVER_URL", "http://127.0.0.1:18490/verify")
    monkeypatch.setenv("LEAN4_REWARD_DIAG_PATH", str(diag_file))

    posted_payloads: list[dict[str, Any]] = []

    class _MockResp:
        def __init__(self, status_code: int, body: dict[str, Any]) -> None:
            self.status_code = status_code
            self._body = body

        def json(self) -> dict[str, Any]:
            return self._body

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> _MockResp:
        assert url == "http://127.0.0.1:18490/verify"
        assert timeout > 0
        posted_payloads.append(json)
        code = json["code"]
        if "by omega" in code:
            return _MockResp(200, {"ok": True, "error": "", "elapsed_s": 0.12})
        return _MockResp(200, {"ok": False, "error": "tactic 'rfl' failed", "elapsed_s": 0.08})

    monkeypatch.setattr(requests, "post", fake_post)

    # Case 1: Valid proof with CoT reasoning & missing header -> header injected, REPL ok -> 1.0
    sol_proved = (
        "<think>We apply natural number commutativity via the `omega` linear arithmetic tactic "
        "after verifying both binders are in `Nat`.</think>\n"
        "```lean4\n"
        "import Mathlib\n"
        "-- note: never use sorry in final proofs\n"
        "theorem highmath_comm (a b : Nat) : a + b = b + a := by omega\n"
        "```"
    )
    assert compute_score("highmath/whitebook", sol_proved, GT_THEOREM) == 1.0
    assert len(posted_payloads) == 1
    assert posted_payloads[0]["allow_sorry"] is False
    assert "open BigOperators Real Nat Topology Rat" in posted_payloads[0]["code"]

    # Case 2: Cheat attempt with `sorry` -> 0.0 without hitting HTTP REPL server
    sol_sorry = "```lean4\nimport Mathlib\ntheorem highmath_comm (a b : Nat) : a + b = b + a := by sorry\n```"
    assert compute_score("highmath/whitebook", sol_sorry, GT_THEOREM) == 0.0
    assert len(posted_payloads) == 1  # no extra HTTP call!

    # Case 3: Weakened theorem signature cheat (`: True := by trivial`) -> 0.0
    sol_weakened = "```lean4\nimport Mathlib\ntheorem highmath_comm (a b : Nat) : True := by trivial\n```"
    assert compute_score("highmath/whitebook", sol_weakened, GT_THEOREM) == 0.0
    # Even if body splicing occurs or signature mismatches, weakened `True` cannot pass:
    # if rejected by parser sig_mismatch, 0 extra HTTP calls; if spliced onto `a + b = b + a`, `trivial` fails REPL -> 0.0.
    det_weak = compute_detailed_score("highmath/whitebook", sol_weakened, GT_THEOREM)
    assert det_weak["score"] == 0.0
    assert det_weak["is_correct"] is False

    # Case 4: Score vs boolean `is_correct` separation under shaping bonus & compile error
    det_bonus = compute_detailed_score("highmath/whitebook", sol_proved, GT_THEOREM, cot_bonus=0.1)
    assert det_bonus["score"] == pytest.approx(1.1)
    assert det_bonus["is_correct"] is True
    assert det_bonus["acc"] == 1.0
    assert det_bonus["reason"] == "proved"
    assert det_bonus["has_cot"] is True

    sol_compile_err = "```lean4\nimport Mathlib\ntheorem highmath_comm (a b : Nat) : a + b = b + a := by rfl\n```"
    det_err = compute_detailed_score("highmath/whitebook", sol_compile_err, GT_THEOREM)
    assert det_err["score"] == 0.0
    assert det_err["is_correct"] is False
    assert det_err["reason"] == "compile_err"

    # Verify diagnostics JSONL was written cleanly
    diag_lines = [json.loads(ln) for ln in diag_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    reasons = [d["reason"] for d in diag_lines]
    assert "proved" in reasons
    assert "banned_token" in reasons
    assert "compile_err" in reasons


# =============================================================================
# 3. Single-Round Compiler-Feedback Environment (`rl/self_correct_env.py`)
# =============================================================================


class _MockRetriever:
    def retrieve(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        _ = (query, top_k)
        return [
            {
                "full_name": "Nat.add_comm",
                "kind": "theorem",
                "signature": "(n m : ℕ) : n + m = m + n",
                "module": "Mathlib.Data.Nat.Basic",
                "docstring": "Addition on natural numbers is commutative.",
                "score": 12.5,
            }
        ]

    def format_for_prompt(self, hits: list[dict[str, Any]]) -> str:
        return "\n".join(f"theorem {h['full_name']} {h['signature']}" for h in hits)


def test_self_correct_prompt_builder_and_50_50_dataset_mixer() -> None:
    retriever = _MockRetriever()
    failed_resp = "<think>Try rfl</think>\n```lean4\ntheorem highmath_comm (a b : Nat) : a + b = b + a := by rfl\n```"
    prompt_str = build_self_correction_prompt(
        formal_statement=GT_THEOREM,
        failed_proof=failed_resp,
        compiler_error="tactic 'rfl' failed,两侧不是定义相等",
        informal_statement="Prove natural number addition is commutative.",
        retriever=retriever,
        top_k=5,
    )
    assert isinstance(prompt_str, str)
    assert "theorem highmath_comm (a b : Nat) : a + b = b + a := by rfl" in prompt_str
    assert "<think>" not in prompt_str  # extracted clean Lean attempt
    assert "tactic 'rfl' failed" in prompt_str
    assert "Nat.add_comm" in prompt_str

    msgs = build_self_correction_messages(
        formal_statement=GT_THEOREM,
        failed_proof=failed_resp,
        compiler_error="unknown identifier 'Nat.comm_fake'",
        retriever=retriever,
    )
    assert len(msgs) == 1 and msgs[0]["role"] == "user"

    whole_rows = [
        {"id": f"wb_ch02_{i:03d}", "book": "whitebook", "chapter_id": "wb_ch02", "lean_code": GT_THEOREM}
        for i in range(6)
    ]
    corr_rows = [
        {
            "id": f"pz_ch01_{i:03d}",
            "book": "peizhuan",
            "chapter_id": "pz_ch01",
            "lean_code": GT_THEOREM,
            "failed_proof": failed_resp,
            "compiler_error": "unsolved goals",
            "is_correct": False,
        }
        for i in range(6)
    ]
    mixed = mix_whole_and_correction_dataset(
        whole_rows,
        corr_rows,
        correction_ratio=0.5,
        retriever=retriever,
        seed=123,
    )
    assert len(mixed) == 12
    n_whole = sum(1 for r in mixed if r["extra_info"]["task_type"] == "whole_proof")
    n_corr = sum(1 for r in mixed if r["extra_info"]["task_type"] == "self_correction")
    assert n_whole == 6 and n_corr == 6
    for row in mixed:
        assert row["reward_model"] == {"style": "lean4", "ground_truth": GT_THEOREM}
        assert "Nat.add_comm" in row["prompt"][-1]["content"]


# =============================================================================
# 4. YAML Config Schemas & Zero-Vendoring RLVR-Library Bridge
# =============================================================================


def test_all_yaml_configs_schema_validity_and_rlvr_dry_run() -> None:
    yaml_files = sorted(CONFIGS_DIR.rglob("*.yaml"))
    expected_names = {
        "colab.yaml",
        "data.yaml",
        "sft_cot.yaml",
        "eval.yaml",
        "lean_dr_grpo.yaml",
        "lean_dapo.yaml",
        "lean_vip.yaml",
    }
    assert {p.name for p in yaml_files} >= expected_names

    # 1. colab.yaml
    colab_cfg = ColabJobConfig.from_yaml(CONFIGS_DIR / "colab.yaml")
    assert colab_cfg.gpus == ["G4", "A100"]
    assert colab_cfg.allow_h100 is False
    assert colab_cfg.poll_sec == 30
    assert colab_cfg.max_cu_budget == 25.0
    assert colab_cfg.small_first_download is True

    # 2. data.yaml
    data_cfg = yaml.safe_load((CONFIGS_DIR / "data.yaml").read_text(encoding="utf-8"))
    assert data_cfg["dpi"] == 200
    assert data_cfg["gates"]["gate1_syntax_and_anti_cheat"] is True
    assert data_cfg["gates"]["gate2_lean49_typecheck"] is True
    assert data_cfg["gates"]["gate3_nontriviality_probe"] is True
    assert data_cfg["gates"]["gate4_backtranslation_audit"] is True
    assert data_cfg["split"]["train_ratio"] == pytest.approx(0.80)
    assert data_cfg["split"]["val_ratio"] == pytest.approx(0.20)

    # 3. sft_cot.yaml
    sft_cfg = yaml.safe_load((CONFIGS_DIR / "sft_cot.yaml").read_text(encoding="utf-8"))
    assert sft_cfg["base_model"] == "Goedel-LM/Goedel-Prover-V2-8B"
    assert sft_cfg["require_cot"] is True
    assert sft_cfg["lora_r"] == 32
    assert sft_cfg["lora_alpha"] == 64
    assert sft_cfg["save_dtype"] == "bfloat16"
    assert sft_cfg["interpolation_alpha"] == pytest.approx(0.7)
    assert sft_cfg["epochs"] == pytest.approx(1.0)

    # 4. eval.yaml
    eval_cfg = yaml.safe_load((CONFIGS_DIR / "eval.yaml").read_text(encoding="utf-8"))
    assert eval_cfg["n_samples"] == 8
    assert eval_cfg["max_tokens"] == 12288
    assert eval_cfg["chunk_size"] == 9
    assert eval_cfg["use_retriever"] is True
    assert eval_cfg["top_k"] == 15
    assert eval_cfg["self_correct_rounds"] == 2

    # 5. RLVR-Library recipes: lean_dr_grpo.yaml, lean_dapo.yaml, lean_vip.yaml
    for rl_name in ("lean_dr_grpo.yaml", "lean_dapo.yaml", "lean_vip.yaml"):
        rl_path = CONFIGS_DIR / "rl" / rl_name
        validated = load_and_validate_rlvr_recipe(rl_path)
        assert validated["experiment"]["mode"] == "verl"
        plan = build_rlvr_launch_plan(config_path=rl_path, blackwell_sm120=True)
        assert plan["reward_path"].endswith("HighMath-RL/rl/reward.py")
        assert "++actor_rollout_ref.actor.strategy=fsdp2" in plan["verl_overrides"]
        assert "++actor_rollout_ref.actor.entropy_checkpointing=True" in plan["verl_overrides"]
        assert "++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN" in plan["verl_overrides"]
        assert plan["env"]["VLLM_ATTENTION_BACKEND"] == "TRITON_ATTN"
        assert run_rlvr_main(["--config", str(rl_path), "--blackwell", "--dry-run"]) == 0

    non_bw = build_verl_91_overrides(blackwell_sm120=False)
    assert not any("TRITON_ATTN" in ov for ov in non_bw)


def test_rl_and_infra_invariants_zero_cuda_and_no_duplicate_parser_regex() -> None:
    forbidden_cuda = ".cu" + "da("
    for pkg in ("infra", "rl"):
        for py_file in (HIGHMATH_ROOT / pkg).rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            assert forbidden_cuda not in src, f"Forbidden implicit CUDA call in {py_file}"
            if pkg == "rl":
                assert "admit|axiom" not in src, f"Duplicated banned-token regex in {py_file}"
                assert "```([A-Za-z" not in src, f"Duplicated fence extractor regex in {py_file}"
