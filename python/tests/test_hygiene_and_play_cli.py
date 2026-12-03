"""Unit & mock-bridge integration tests for hygiene.py, play_cli.py, standalone discovery, and fail_on_blocker."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from localpilot.cli import main as cli_main
from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.harness import Harness, Option, Status, Step
from localpilot.runtime.hygiene import (
    analyze_frame_pixels,
    analyze_ui_ux_hygiene,
    build_contact_sheet,
    compute_frame_diff_pct,
    detect_progress_stall,
    draw_coord_grid,
    run_hygiene_audit,
)
from localpilot.runtime.runner import Runner
from localpilot.runtime.state_store import StateStore
from tests.mock_servers import MockUnityBridgeServer


def _make_jpeg(rgb: tuple[int, int, int], size: tuple[int, int] = (320, 180)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_analyze_frame_pixels_detects_dark_blowout_and_magenta() -> None:
    day_ok = analyze_frame_pixels(_make_jpeg((140, 110, 90)), phase="day")
    assert day_ok["available"] is True
    assert day_ok["violations"] == []

    day_dark = analyze_frame_pixels(_make_jpeg((10, 10, 10)), phase="day")
    assert any(v["signature"] == "pixel:day_too_dark" for v in day_dark["violations"])

    night_black = analyze_frame_pixels(_make_jpeg((4, 4, 4)), phase="night")
    assert any(v["signature"] == "pixel:night_dead_black" for v in night_black["violations"])

    blowout = analyze_frame_pixels(_make_jpeg((255, 255, 255)), phase="day")
    assert any(v["signature"] == "pixel:bloom_blowout" for v in blowout["violations"])

    magenta = analyze_frame_pixels(_make_jpeg((255, 0, 255)), phase="day")
    assert any(v["signature"] == "pixel:missing_shader_magenta" for v in magenta["violations"])


def test_frame_diff_and_coord_grid(tmp_path: Path) -> None:
    a = _make_jpeg((40, 40, 40))
    b = _make_jpeg((200, 120, 80))
    assert compute_frame_diff_pct(a, a) == 0.0
    diff = compute_frame_diff_pct(a, b)
    assert diff is not None and diff > 95.0

    grid_out = tmp_path / "grid.jpg"
    assert draw_coord_grid(a, grid_out) is True
    assert grid_out.exists() and grid_out.stat().st_size > 100


def test_play_cli_look_click_and_audit_via_bridge_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    day_jpg = _make_jpeg((130, 100, 80), size=(640, 360))
    after_jpg = _make_jpeg((60, 150, 200), size=(640, 360))
    capture_calls = {"n": 0}

    with MockUnityBridgeServer() as srv:
        def handler(op: str, args: dict):
            if op == "capture":
                capture_calls["n"] += 1
                raw = day_jpg if capture_calls["n"] <= 2 else after_jpg
                return True, {"width": 640, "height": 360, "format": "jpeg", "seq": capture_calls["n"], "bytes": len(raw)}, raw, ""
            if op == "ui_audit":
                return True, {
                    "screenWidth": 1920,
                    "screenHeight": 1080,
                    "elementCount": 12,
                    "totalViolations": 0,
                    "outOfBounds": [],
                    "truncatedText": [],
                    "overlaps": [],
                    "textHygiene": [],
                }, b"", ""
            if op == "bounds_audit":
                return True, {"objectCount": 3, "minClearanceM": 1.25, "violationCount": 0, "violations": []}, b"", ""
            return False, {}, b"", "fallback"

        def custom_dispatch(op: str, args: dict):
            if op in ("capture", "ui_audit", "bounds_audit"):
                return handler(op, args)
            if op == "telemetry" and args.get("includeFindings"):
                return True, {"telemetry": srv.telemetry_data, "findings": []}, b"", ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        bridge_json = tmp_path / "standalone.bridge.json"
        bridge_json.write_text(json.dumps({"tcpPort": srv.tcp_port, "pid": 1234}), encoding="utf-8")
        out_dir = tmp_path / "frames"

        rc = cli_main(["play", "look", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--grid", "--json"])
        assert rc == 0
        look_data = json.loads(capsys.readouterr().out)
        assert look_data["ok"] is True
        assert Path(look_data["cleanFrame"]).exists()
        assert Path(look_data["gridFrame"]).exists()

        rc = cli_main(["play", "click", "250", "500", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--wait", "0.05", "--json"])
        assert rc == 0
        click_data = json.loads(capsys.readouterr().out)
        assert click_data["ok"] is True
        assert click_data["gridX"] == 250 and click_data["gridY"] == 500
        assert click_data["changedPct"] > 90.0
        assert any(p.get("nx") == pytest.approx(0.25) and p.get("ny") == pytest.approx(0.5) for p in srv.pointers)

        rc = cli_main(["play", "audit", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--phase", "day", "--json"])
        assert rc == 0
        audit_data = json.loads(capsys.readouterr().out)
        assert audit_data["passed"] is True
        assert audit_data["blockerCount"] == 0


def test_runner_fail_on_blocker_turns_completed_run_failed(tmp_path: Path) -> None:
    with MockUnityBridgeServer() as srv:
        store = StateStore(run_id="run-blocker-test", cache_dir=tmp_path)
        with BridgeClient(tcp_port=srv.tcp_port, state_store=store) as bridge:
            done_flag = {"done": False}

            def act(ctx, state):
                ctx.store.emit_issue(
                    category="perf_leak",
                    severity="blocker",
                    signature="perf:hitch_test",
                    summary="Simulated 500ms blocker hitch",
                    t=1.0,
                )
                done_flag["done"] = True
                return Status.DONE

            harness = Harness(
                goal="Blocker gate test",
                steps=[Step(name="s1", title="Step 1", done=lambda s: done_flag["done"], options=[Option(name="o1", act=act)])],
                tick_hz=20.0,
                frame_interval_seconds=0.0,
                fail_on_blocker=True,
            )
            res = Runner(harness, bridge, state_store=store).run()
            assert res.status == "failed"
            assert "Blocker findings detected" in res.error


def test_analyze_ui_ux_hygiene_detects_duplicate_disabled_and_prose_wall() -> None:
    elements = [
        # Duplicate disabled buttons sharing identical secondary explanation line
        {
            "kind": "button",
            "name": "UpgradeLanderButton",
            "path": "Canvas/Inspector/Actions/UpgradeLanderButton",
            "text": "升级着陆器\n着陆器是基地固定入口，不能升级或拆除",
            "interactable": False,
            "visible": True,
            "nh": 0.06,
        },
        {
            "kind": "button",
            "name": "DemolishLanderButton",
            "path": "Canvas/Inspector/Actions/DemolishLanderButton",
            "text": "拆除着陆器\n着陆器是基地固定入口，不能升级或拆除",
            "interactable": False,
            "visible": True,
            "nh": 0.06,
        },
        # Sibling disabled-button cluster fallback (different short labels, no subtitle captured)
        {
            "kind": "button",
            "name": "ActionA",
            "path": "Canvas/OtherPanel/Footer/ActionA",
            "text": "选项A",
            "interactable": False,
            "visible": True,
            "nh": 0.05,
        },
        {
            "kind": "button",
            "name": "ActionB",
            "path": "Canvas/OtherPanel/Footer/ActionB",
            "text": "选项B",
            "interactable": False,
            "visible": True,
            "nh": 0.05,
        },
        # Permanent HUD prose wall (should trigger)
        {
            "kind": "text",
            "name": "ObjectiveSummaryLabel",
            "path": "Canvas/SwarmBoard/ObjectiveSummaryLabel",
            "text": "建造首个基地核心舱 0% · 建立基础供能与充维循环 0% · 整平并建成无人着陆坪 0% · 点亮导航信标并持续 90 秒 0%",
            "interactable": False,
            "visible": True,
        },
        # Modal briefing text (should NOT trigger HUD prose wall)
        {
            "kind": "text",
            "name": "BriefingBody",
            "path": "Canvas/OpeningBriefingModal/BriefingBody",
            "text": "欢迎来到阿卡迪亚着陆点，这是一段非常长的开场简报说明文字，用于解释背景设定与基础操作流程。",
            "interactable": False,
            "visible": True,
        },
        # Short HUD counter (should NOT trigger)
        {
            "kind": "text",
            "name": "PowerCounter",
            "path": "Canvas/TopBar/PowerCounter",
            "text": "120 kW·s",
            "interactable": False,
            "visible": True,
        },
    ]

    report = analyze_ui_ux_hygiene(elements)
    sigs = {v["signature"] for v in report["violations"]}
    assert any(s.startswith("ui_ux:duplicate_disabled_button:") for s in sigs)
    assert "ui_ux:disabled_button_cluster:Footer" in sigs
    assert "ui_ux:hud_prose_wall:ObjectiveSummaryLabel" in sigs
    assert not any("BriefingBody" in s or "PowerCounter" in s for s in sigs)


def test_detect_progress_stall_flags_blackout_build_freeze_and_passes_progressing() -> None:
    # Progressing job -> no stall
    ok_samples = [
        {"t": 0.0, "activeJobs": 1, "progressKey": "10%", "blackout": False},
        {"t": 20.0, "activeJobs": 1, "progressKey": "45%", "blackout": False},
        {"t": 40.0, "activeJobs": 1, "progressKey": "80%", "blackout": False},
    ]
    assert detect_progress_stall(ok_samples, stall_threshold_sec=30.0) == []

    # Frozen under blackout -> stall:blackout_build_freeze
    blackout_samples = [
        {"t": 10.0, "activeJobs": 1, "progressKey": "17%", "blackout": False},
        {"t": 25.0, "activeJobs": 1, "progressKey": "17%", "blackout": True},
        {"t": 42.0, "activeJobs": 1, "progressKey": "17%", "blackout": True},
    ]
    blackout_hits = detect_progress_stall(blackout_samples, stall_threshold_sec=30.0)
    assert len(blackout_hits) == 1
    assert blackout_hits[0]["signature"] == "stall:blackout_build_freeze"
    assert blackout_hits[0]["severity"] == "blocker"

    # Frozen without blackout -> stall:active_job_no_progress
    plain_samples = [
        {"t": 0.0, "activeJobs": 1, "progressKey": "0%", "blackout": False},
        {"t": 35.0, "activeJobs": 1, "progressKey": "0%", "blackout": False},
    ]
    plain_hits = detect_progress_stall(plain_samples, stall_threshold_sec=30.0)
    assert len(plain_hits) == 1
    assert plain_hits[0]["signature"] == "stall:active_job_no_progress"


def test_play_cli_sweep_generates_frames_and_contact_sheet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    colors = [(120, 80, 60), (90, 110, 140), (160, 120, 70), (70, 130, 90), (140, 90, 150)]
    capture_idx = {"n": 0}

    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "capture":
                rgb = colors[capture_idx["n"] % len(colors)]
                capture_idx["n"] += 1
                raw = _make_jpeg(rgb, size=(640, 360))
                return True, {"width": 640, "height": 360, "format": "jpeg", "seq": capture_idx["n"], "bytes": len(raw)}, raw, ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        bridge_json = tmp_path / "standalone.bridge.json"
        bridge_json.write_text(json.dumps({"tcpPort": srv.tcp_port, "pid": 4321}), encoding="utf-8")
        out_dir = tmp_path / "sweep_out"

        rc = cli_main([
            "play", "sweep",
            "--pattern", "pan",
            "--step-wait", "0.05",
            "--bridge-json", str(bridge_json),
            "--out", str(out_dir),
            "--json",
        ])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["ok"] is True
        assert data["action"] == "sweep"
        assert len(data["frames"]) == 5
        assert data["zeroChangeSteps"] == []
        sheet = Path(data["contactSheet"])
        assert sheet.exists()
        with Image.open(sheet) as im:
            assert im.size[0] >= 960 and im.size[1] >= 540


def test_play_cli_critique_dry_run_works_offline_without_bridge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    img_path = tmp_path / "hud.jpg"
    img_path2 = tmp_path / "sweep.jpg"
    img_path.write_bytes(_make_jpeg((110, 95, 80), size=(640, 360)))
    img_path2.write_bytes(_make_jpeg((90, 120, 140), size=(640, 360)))

    rc = cli_main([
        "play", "critique",
        str(img_path),
        str(img_path2),
        "--preset", "hud-slop",
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["dryRun"] is True
    assert data["preset"] == "hud-slop"
    cmd = data["command"]
    assert "--no-context-files" in cmd
    assert "--allow-images" in cmd
    assert cmd.count("--at") == 2
    assert str(img_path.resolve()) in cmd
    assert str(img_path2.resolve()) in cmd
    assert "--model" not in cmd


def test_run_hygiene_audit_fails_closed_on_dead_bridge() -> None:
    """If core bridge probes raise BridgeError, run_hygiene_audit MUST return passed=False."""
    from localpilot.runtime.bridge_client import BridgeError

    class _DeadBridge:
        def ui_audit(self, **_kw):
            raise BridgeError("timeout")

        def ui_snapshot(self):
            raise BridgeError("timeout")

        def capture(self, **_kw):
            raise BridgeError("timeout")

        def telemetry(self, include_findings=True):
            raise BridgeError("timeout")

    res = run_hygiene_audit(_DeadBridge())  # type: ignore[arg-type]
    assert res["passed"] is False
    assert any(b.get("signature") == "audit:bridge_probe_failed" for b in res["blockers"])


def test_run_hygiene_audit_preserves_visual_blocker_and_warnings() -> None:
    """Non-script visual_ui blockers stay blockers and warning findings are not dropped."""

    class _Cap:
        jpeg = b""
        width = 0
        height = 0
        t = 0.0
        frame = 0

    class _FindingsBridge:
        def ui_audit(self, **_kw):
            return {}

        def ui_snapshot(self):
            return {"elements": []}

        def capture(self, **_kw):
            return _Cap()

        def telemetry(self, include_findings=True):
            return {
                "telemetry": {"fps": 60.0, "maxHitchMs": 16.0},
                "findings": [
                    {"category": "visual_ui", "severity": "blocker", "signature": "visual_ui:nan_transform:Rover", "summary": "NaN transform"},
                    {"category": "script_error", "severity": "warning", "signature": "script:log_error", "summary": "Debug.LogError"},
                ],
                "hitchFrames": [],
            }

    res = run_hygiene_audit(_FindingsBridge())  # type: ignore[arg-type]
    assert res["passed"] is False
    assert any(b.get("signature") == "visual_ui:nan_transform:Rover" for b in res["blockers"])
    assert any(w.get("signature") == "script:log_error" for w in res["warnings"])


def test_localpilot_cli_imports_without_numpy_or_pil() -> None:
    """Stdlib-only CLI import must not fail when numpy/PIL are unavailable."""
    import subprocess

    code = (
        "import sys; sys.modules['numpy'] = None; sys.modules['PIL'] = None; "
        "import localpilot.cli; print('IMPORT_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "IMPORT_OK" in proc.stdout
