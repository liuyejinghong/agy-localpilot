"""Tests for Contract A binary UDS/TCP framing, push events, and Contract C StateStore."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.state_store import ActiveRunState, StateStore

from .mock_servers import FAKE_JPEG_BYTES, MockUnityBridgeServer


def test_uds_binary_framing_discovery_and_raw_jpeg(tmp_path: Path) -> None:
    sock_path = f"/tmp/agy-lp-test-{time.time_ns() % 1000000}.sock"
    cache_dir = tmp_path / "cache"
    store = StateStore(run_id="run-uds-1", cache_dir=cache_dir)

    with MockUnityBridgeServer(socket_path=sock_path, enable_tcp=True) as srv:
        srv.write_bridge_json(tmp_path)
        with BridgeClient.from_project(tmp_path, state_store=store) as client:
            assert client.transport == f"unix://{sock_path}"
            hello = client.hello()
            assert hello["protocol"] == "localpilot-v1"

            frame = client.capture()
            assert frame.jpeg == FAKE_JPEG_BYTES
            assert frame.width == 960
            assert frame.height == 540
            assert frame.format == "jpeg"
            assert frame.seq == 1


def test_tcp_fallback_when_uds_missing(tmp_path: Path) -> None:
    with MockUnityBridgeServer(socket_path=None, enable_tcp=True) as srv:
        srv.write_bridge_json(tmp_path, include_uds=False)
        with BridgeClient.from_project(tmp_path) as client:
            assert client.transport.startswith("tcp://127.0.0.1:")
            snap = client.ui_snapshot()
            assert len(snap["elements"]) == 2


def test_push_events_stream_to_telemetry_and_dedup_issues(tmp_path: Path) -> None:
    sock_path = f"/tmp/agy-lp-push-{time.time_ns() % 1000000}.sock"
    cache_dir = tmp_path / "cache"
    store = StateStore(run_id="run-push-1", cache_dir=cache_dir)
    store.set_decision_latency_ms(14.2)

    with MockUnityBridgeServer(socket_path=sock_path, enable_tcp=False) as srv:
        with BridgeClient(socket_path=sock_path, state_store=store) as client:
            client.hello()
            srv.push_event(
                "telemetry",
                {
                    "fps": 58.4,
                    "fps1Low": 48.1,
                    "maxHitchMs": 33.0,
                    "monoUsedMb": 150.0,
                    "totalAllocMb": 320.0,
                    "goCount": 512,
                    "gcCount": 4,
                    "bridgeOverheadMs": 0.11,
                },
                t=2.5,
            )
            srv.push_event(
                "finding",
                {
                    "category": "script_error",
                    "severity": "warning",
                    "signature": "NullRef:Worker.cs:42",
                    "summary": "NullReferenceException in Worker.cs:42",
                },
                t=3.0,
            )
            # Duplicate signature should increment count and escalate severity to blocker.
            srv.push_event(
                "finding",
                {
                    "category": "script_error",
                    "severity": "blocker",
                    "signature": "NullRef:Worker.cs:42",
                    "summary": "NullReferenceException in Worker.cs:42",
                },
                t=3.5,
            )
            # Wait briefly for reader thread to flush push events.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if store.telemetry_count >= 1 and len(store.unique_issues) == 1 and store.unique_issues[0].count == 2:
                    break
                time.sleep(0.02)

    telem_lines = [json.loads(x) for x in store.telemetry_path.read_text(encoding="utf-8").splitlines()]
    assert len(telem_lines) == 1
    assert telem_lines[0]["fps"] == pytest.approx(58.4)
    assert telem_lines[0]["decisionLatencyMs"] == pytest.approx(14.2)
    assert telem_lines[0]["bridgeOverheadMs"] == pytest.approx(0.11)

    issue_lines = [json.loads(x) for x in store.issues_path.read_text(encoding="utf-8").splitlines()]
    assert len(issue_lines) == 2
    assert issue_lines[-1]["count"] == 2
    assert issue_lines[-1]["severity"] == "blocker"
    assert store.has_blockers is True


def test_atomic_active_run_and_all_four_issue_categories(tmp_path: Path) -> None:
    store = StateStore(run_id="run-cat-1", cache_dir=tmp_path)
    fpath = store.save_latest_frame(FAKE_JPEG_BYTES)
    assert Path(fpath).read_bytes() == FAKE_JPEG_BYTES

    store.write_active_run(
        ActiveRunState(
            runId=store.run_id,
            project="/tmp/yudian",
            kind="verify",
            status="running",
            warmupStage="ready",
            latestFramePath=fpath,
        )
    )
    loaded = StateStore.read_active_run(tmp_path)
    assert loaded is not None
    assert loaded["runId"] == "run-cat-1"
    assert loaded["latestFramePath"] == fpath

    for cat in ("script_error", "flow_stall", "visual_ui", "perf_leak"):
        rec = store.emit_issue(
            category=cat,
            severity="notice",
            signature=f"sig:{cat}",
            summary=f"summary {cat}",
            t=1.0,
        )
        assert rec.category == cat
        assert rec.framePath == fpath
    assert len(store.unique_issues) == 4


def test_run_id_traversal_rejected_and_config_read(tmp_path: Path) -> None:
    for bad_id in ("../escape", "a/b", "a\\b", "..", "", "bad space"):
        with pytest.raises(ValueError):
            StateStore(run_id=bad_id, cache_dir=tmp_path)

    (tmp_path / "config.json").write_text(
        json.dumps({"selectedTier": "best", "executionHost": "colab"}),
        encoding="utf-8",
    )
    store = StateStore(run_id="safe_run-1.0", cache_dir=tmp_path)
    cfg = store.read_config()
    assert cfg["selectedTier"] == "best"
    assert cfg["executionHost"] == "colab"

