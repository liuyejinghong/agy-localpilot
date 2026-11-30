"""Tests for controller kits (core, RTS, character), CLI, zero-LLM regress, and RSS < 25 MB."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from localpilot import cli
from localpilot.kit.character import go_and_press, look_at, walk_to
from localpilot.kit.core import click_ui, find_ui, hold_keys, pointer_click, press_key, scroll
from localpilot.kit.rts import drag_box, frame_world_point, scan_valid_placement, wait_stage_advance
from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.harness import RegressCase, RegressSuite
from localpilot.runtime.runner import run_probe, run_regress
from localpilot.runtime.state_store import StateStore

from .mock_servers import MockUnityBridgeServer


def test_core_rts_and_character_kits(tmp_path: Path) -> None:
    with MockUnityBridgeServer() as srv:
        with BridgeClient(tcp_port=srv.tcp_port) as client:
            # Core kit
            snap = client.ui_snapshot()
            btn = find_ui(snap, text="Play", role="button")
            assert btn is not None and btn["path"] == "Canvas/PlayButton"
            assert click_ui(client, text="Play") is True
            # Fallback to pointer_click when semantic ui_act fails
            assert click_ui(client, text="MissingButton") is False
            press_key(client, "space", hold_sec=0.01)
            hold_keys(client, ["w", "d"], duration_sec=0.02)
            pointer_click(client, 0.3, 0.4, hold_sec=0.01)
            scroll(client, -120.0)

            # RTS kit: frame_world_point
            cam = [0.0, 0.0]

            def read_cam(b: BridgeClient) -> tuple[float, float]:
                cam[0] = min(10.0, cam[0] + 3.5)
                cam[1] = min(8.0, cam[1] + 3.0)
                return (cam[0], cam[1])

            assert frame_world_point(client, 10.0, 8.0, read_camera_pos=read_cam, tolerance=1.5, tick_hz=60.0)

            # RTS kit: scan_valid_placement
            checks = {"n": 0}

            def check_valid(b: BridgeClient) -> bool:
                checks["n"] += 1
                return checks["n"] >= 4

            found = scan_valid_placement(client, check_valid, settle_sec=0.0)
            assert found is not None and 0.0 <= found[0] <= 1.0

            # RTS kit: drag_box + wait_stage_advance
            drag_box(client, 0.2, 0.2, 0.7, 0.7, steps=3, duration_sec=0.01)
            stages = iter(["init", "init", "built"])
            assert wait_stage_advance(client, lambda b: next(stages), from_stage="init", poll_hz=60.0) == "built"

            # Character kit: look_at, walk_to, go_and_press
            yaw = [0.0]

            def read_pose_yaw(b: BridgeClient) -> tuple[float, float, float]:
                yaw[0] += 30.0
                return (0.0, 0.0, yaw[0])

            assert look_at(client, (10.0, 0.0), read_pose=read_pose_yaw, tolerance_deg=10.0, tick_hz=60.0)

            pos = [0.0, 0.0]

            def read_pose_walk(b: BridgeClient) -> tuple[float, float, float]:
                pos[0] = min(5.0, pos[0] + 2.0)
                pos[1] = min(5.0, pos[1] + 2.0)
                return (pos[0], pos[1], 0.0)

            assert walk_to(client, (5.0, 5.0), read_pose=read_pose_walk, tolerance=1.0, tick_hz=60.0)
            assert go_and_press(
                client,
                (5.0, 5.0),
                read_pose=lambda b: (5.0, 5.0, 0.0),
                interact_key="e",
                hold_sec=0.01,
            )


def test_regress_exit_codes_zero_one_two(tmp_path: Path) -> None:
    # Exit code 2: bridge cannot connect
    bad_suite = RegressSuite(name="bad", cases=[RegressCase(name="c1", run=lambda b, s: True)])
    res2 = run_regress(
        bad_suite,
        BridgeClient(socket_path="/tmp/definitely-missing-agy-lp.sock"),
        state_store=StateStore(run_id="reg-2", cache_dir=tmp_path),
    )
    assert res2.exit_code == 2
    assert res2.passed is False

    with MockUnityBridgeServer() as srv:
        # Exit code 0: all cases pass, no blockers
        ok_suite = RegressSuite(
            name="ok-suite",
            cases=[
                RegressCase(name="hello", run=lambda b, s: b.hello()["protocol"] == "localpilot-v1"),
                RegressCase(name="ui", run=lambda b, s: len(b.ui_snapshot()["elements"]) == 2),
            ],
        )
        with BridgeClient(tcp_port=srv.tcp_port) as client:
            res0 = run_regress(ok_suite, client, state_store=StateStore(run_id="reg-0", cache_dir=tmp_path))
        assert res0.exit_code == 0
        assert res0.passed is True

        # Exit code 1: blocker emitted fails suite
        blocker_suite = RegressSuite(
            name="blocker-suite",
            cases=[
                RegressCase(
                    name="emit_blocker",
                    run=lambda b, s: s.emit_issue(
                        category="script_error",
                        severity="blocker",
                        signature="fatal:1",
                        summary="Fatal error",
                    ),
                )
            ],
        )
        with BridgeClient(tcp_port=srv.tcp_port) as client:
            res1 = run_regress(
                blocker_suite,
                client,
                state_store=StateStore(run_id="reg-1", cache_dir=tmp_path),
            )
        assert res1.exit_code == 1
        assert res1.passed is False


def test_cli_probe_regress_and_status(tmp_path: Path, capsys: Any) -> None:
    cache_dir = tmp_path / "cache"
    suite_file = tmp_path / "sample_suite.py"
    suite_file.write_text(
        "\n".join(
            [
                "from localpilot.runtime.harness import RegressCase, RegressSuite",
                "SUITE = RegressSuite(",
                "    name='cli-smoke',",
                "    cases=[RegressCase(name='ping', run=lambda b, s: b.hello()['protocol'] == 'localpilot-v1')],",
                ")",
            ]
        ),
        encoding="utf-8",
    )

    with MockUnityBridgeServer() as srv:
        srv.write_bridge_json(tmp_path)
        external_frame = tmp_path / "outside_frame.jpg"
        rc_probe = cli.main(
            [
                "probe",
                "--project",
                str(tmp_path),
                "--mode",
                "verify",
                "--budget",
                "30",
                "--out-frame",
                str(external_frame),
                "--cache-dir",
                str(cache_dir),
                "--json",
            ]
        )
        assert rc_probe == 0
        probe_out = json.loads(capsys.readouterr().out)
        assert probe_out["ok"] is True
        assert probe_out["frame_bytes"] > 0
        assert probe_out["frame_path"] == str(external_frame)
        assert external_frame.exists()

        # Verify Contract C active_run.json keeps latestFramePath strictly inside cache_dir.
        active_after_probe = StateStore.read_active_run(cache_dir)
        assert active_after_probe is not None
        assert active_after_probe["kind"] == "verify"
        assert active_after_probe["budgetSec"] == 30.0
        assert Path(active_after_probe["latestFramePath"]).resolve().is_relative_to(cache_dir.resolve())

        rc_reg = cli.main(
            [
                "regress",
                "--project",
                str(tmp_path),
                "--suite",
                str(suite_file),
                "--mode",
                "regress",
                "--budget",
                "45",
                "--cache-dir",
                str(cache_dir),
                "--json",
            ]
        )
        assert rc_reg == 0
        reg_out = json.loads(capsys.readouterr().out)
        assert reg_out["exitCode"] == 0

        rc_status = cli.main(["status", "--cache-dir", str(cache_dir), "--json"])
        assert rc_status == 0
        status_out = json.loads(capsys.readouterr().out)
        assert status_out["active"] is True
        assert status_out["run"]["kind"] == "regress"


def test_python_runner_rss_under_25_mb(tmp_path: Path) -> None:
    """Measure real OS RSS of a fresh pure-stdlib LocalPilot runner process and assert < 25 MB."""
    sock_path = f"/tmp/agy-lp-rss-{time.time_ns() % 1000000}.sock"
    cache_dir = tmp_path / "rss-cache"
    py_root = Path(__file__).resolve().parents[1]

    probe_script = f"""
import json, resource, sys
from localpilot.runtime import BridgeClient, DecisionClient, Harness, Option, Runner, StateStore, Status, Step
from localpilot.kit import rts, character, core

store = StateStore(run_id='rss-check', cache_dir={str(cache_dir)!r})
n = {{'k': 0}}
def act(ctx, state):
    n['k'] += 1
    return Status.DONE

h = Harness(
    goal='RSS check',
    tick_hz=30.0,
    tempo=10.0,
    observe=lambda b: {{'k': n['k']}},
    steps=[Step(name='s', title='S', options=[Option(name='o', act=act)], done=lambda s: s['k'] >= 2)],
)
with BridgeClient(socket_path={sock_path!r}, state_store=store) as client:
    res = Runner(h, client, decision_client=DecisionClient(enabled=False), state_store=store).run()

raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = raw_rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else raw_rss / 1024.0
print(json.dumps({{'status': res.status, 'rss_mb': round(rss_mb, 2)}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(py_root)

    with MockUnityBridgeServer(socket_path=sock_path, enable_tcp=False):
        proc = subprocess.run(
            [sys.executable, "-c", probe_script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    data = json.loads(proc.stdout.strip())
    assert data["status"] == "completed"
    assert data["rss_mb"] < 25.0, f"Expected pure-stdlib runner RSS < 25 MB, got {data['rss_mb']} MB"
