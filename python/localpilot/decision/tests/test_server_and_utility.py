"""Unit & integration tests for Decision HTTP API (Contract B), Utility engine, and active_run.json."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from localpilot.decision.preflight import GIB, HostSnapshot, evaluate_preflight
from localpilot.decision.server import DecisionServiceState, create_http_server
from localpilot.decision.types import update_active_run_warmup, validate_decide_request
from localpilot.decision.utility import UtilityDecisionEngine


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_http_contract_b_endpoints() -> None:
    fake_pf = lambda: evaluate_preflight(
        HostSnapshot(
            platform_name="Darwin",
            arch="arm64",
            cpu="Apple M3 Pro",
            gpu="Apple M3 Pro GPU",
            is_apple_silicon=True,
            total_ram_bytes=int(36 * GIB),
            avail_ram_bytes=int(18 * GIB),
            colab_authenticated=True,
            colab_email="dev@example.com",
            colab_error=None,
            gemini_api_key_present=True,
        )
    )
    svc = DecisionServiceState(
        tier="utility",
        host="inproc",
        preflight_fn=fake_pf,
    )
    httpd = create_http_server(svc, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        code, pf = _http_json(f"http://127.0.0.1:{port}/v1/preflight")
        assert code == 200
        assert pf["tiers"]["best"]["recommendedHost"] == "colab"
        assert pf["tiers"]["balanced"]["recommendedHost"] == "local"

        code, health = _http_json(f"http://127.0.0.1:{port}/v1/health")
        assert code == 200
        assert health["ok"] is True
        assert health["tier"] == "utility"
        assert health["host"] == "inproc"
        assert health["warmupStage"] == "ready"
        assert health["idleTtlSec"] == 300
        assert "ramMb" in health and "ramPct" in health

        req = {
            "session_id": "test-session",
            "static_prefix": {"goal": "Keep base powered", "instructions": "Pick best action"},
            "state": {"power_net": -15, "metal": 100},
            "images_b64": [],
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": "Choose next action",
                    "criteria": {
                        "build_generator": "Build Wind Generator (+30W power)",
                        "wait": "Wait idle",
                    },
                },
                "q2": {"type": "noul", "instructions": "Is power in deficit?"},
                "q3": {"type": "score", "instructions": "Urgency", "criteria": ["low", "med", "high"]},
            },
        }
        code, resp = _http_json(f"http://127.0.0.1:{port}/v1/decide", req)
        assert code == 200
        assert resp["tier"] == "utility"
        assert resp["answers"]["pick"]["type"] == "choice"
        assert resp["answers"]["pick"]["choice"] == "build_generator"
        assert abs(sum(resp["answers"]["pick"]["probabilities"].values()) - 1.0) < 1e-4
        assert resp["answers"]["q2"]["type"] == "noul"
        assert 0.0 <= resp["answers"]["q2"]["noul"] <= 1.0
        assert resp["answers"]["q3"]["type"] == "score"
        assert "probabilities" in resp["answers"]["q3"]

        # Switching best -> local on 36GB Mac must automatically route to colab per 30% rule!
        code, h2 = _http_json(f"http://127.0.0.1:{port}/v1/tier", {"tier": "best", "host": "local"})
        assert code == 200
        assert h2["tier"] == "best"
        assert h2["host"] == "colab"
        assert h2["warmupStage"] == "idle"

        # Invalid decide request returns 400
        code, err_body = _http_json(f"http://127.0.0.1:{port}/v1/decide", {"questions": {}})
        assert code == 400
        assert err_body["ok"] is False

        # POST /v1/shutdown cleanly stops backend and terminates server loop
        code, shut_body = _http_json(f"http://127.0.0.1:{port}/v1/shutdown", {})
        assert code == 200
        assert shut_body["ok"] is True
        assert shut_body["shuttingDown"] is True
        thread.join(timeout=3.0)
        assert not thread.is_alive()
    finally:
        httpd.shutdown()
        svc.shutdown()
        httpd.server_close()


def test_server_loads_saved_config_json_on_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGY_LOCALPILOT_CACHE_DIR", str(tmp_path))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"selectedTier": "cloud", "executionHost": "auto"}), encoding="utf-8")

    svc = DecisionServiceState()
    assert svc.tier == "cloud"
    assert svc.host == "cloud"
    assert svc.model == "gemini-decision-1"

    cfg.write_text(json.dumps({"selectedTier": "balanced", "executionHost": "colab"}), encoding="utf-8")
    svc2 = DecisionServiceState()
    assert svc2.tier == "balanced"
    assert svc2.host == "colab"

    # Explicit tier overrides saved config
    svc3 = DecisionServiceState(tier="utility")
    assert svc3.tier == "utility"
    assert svc3.host == "inproc"


def test_local_mlx_subprocess_uses_log_file_not_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from localpilot.decision import local_mlx

    monkeypatch.setenv("AGY_LOCALPILOT_CACHE_DIR", str(tmp_path))
    captured: dict = {}

    class _FakeProc:
        returncode = 42
        pid = 99999

        def poll(self) -> int:
            return 42

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        # Write failure detail to redirected stdout file (must NOT be subprocess.PIPE)
        assert kwargs.get("stdout") != subprocess.PIPE
        assert kwargs.get("stderr") == subprocess.STDOUT
        kwargs["stdout"].write("simulated worker startup crash\n")
        kwargs["stdout"].flush()
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    backend = local_mlx.LocalMlxSubprocessBackend(model_id="test/model", startup_timeout_sec=2.0)
    with pytest.raises(RuntimeError, match="simulated worker startup crash"):
        backend._ensure_started()
    assert (tmp_path / "logs" / "mlx-worker.log").exists()
    # Parent file handle must have been closed immediately after Popen
    assert captured["kwargs"]["stdout"].closed


def test_utility_explicit_scores() -> None:
    engine = UtilityDecisionEngine()
    resp = engine.decide({
        "session_id": "s1",
        "state": {"option_utilities": {"a": 0.1, "b": 4.5, "c": -1.0}},
        "questions": {
            "pick": {
                "type": "choice",
                "instructions": "Pick",
                "criteria": {"a": "opt a", "b": "opt b", "c": "opt c"},
            }
        },
    })
    assert resp["answers"]["pick"]["choice"] == "b"
    assert resp["answers"]["pick"]["probabilities"]["b"] > 0.9


def test_atomic_active_run_warmup_update(tmp_path: Path) -> None:
    run_file = tmp_path / "active_run.json"
    # Does nothing if no active run exists.
    assert update_active_run_warmup("allocating_gpu", active_run_path=run_file) is False
    assert not run_file.exists()

    run_file.write_text(json.dumps({"runId": "r1", "status": "running", "warmupStage": "idle"}), encoding="utf-8")
    assert update_active_run_warmup(
        "loading_weights",
        tier="best",
        host="colab",
        model="baselabs/mammoth-1",
        active_run_path=run_file,
    ) is True
    updated = json.loads(run_file.read_text(encoding="utf-8"))
    assert updated["runId"] == "r1"
    assert updated["warmupStage"] == "loading_weights"
    assert updated["tierInfo"]["host"] == "colab"
    assert updated["tierInfo"]["model"] == "baselabs/mammoth-1"


def test_benchmark_cases_50_schema_and_symmetry() -> None:
    cases_path = Path(__file__).resolve().parents[4] / "benchmark" / "cases_50.jsonl"
    assert cases_path.exists()
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) == 50

    by_cat: dict[str, int] = {}
    pairs: dict[str, dict[str, dict]] = {}
    for c in cases:
        validate_decide_request(c)
        cat = c["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1
        assert c["expected"]["pick"] in c["questions"]["pick"]["criteria"]
        if c.get("pair_id"):
            pairs.setdefault(c["pair_id"], {})[c["pair_variant"]] = c

    assert len(by_cat) == 5
    assert all(count == 10 for count in by_cat.values())
    assert len(pairs) == 5
    for pid, variants in pairs.items():
        a, b = variants["A"], variants["B"]
        # Same option descriptions, different key order/position!
        assert set(a["questions"]["pick"]["criteria"].values()) == set(b["questions"]["pick"]["criteria"].values())
        assert a["expected"]["pick"] != b["expected"]["pick"]
        assert a["questions"]["pick"]["criteria"][a["expected"]["pick"]] == b["questions"]["pick"]["criteria"][b["expected"]["pick"]]
