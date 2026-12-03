"""Tests for TMP overflow/overlap audit consumption, hitch auto-attribution, and play aesthetic-pack."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from localpilot.cli import main as cli_main
from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.hygiene import (
    analyze_ui_ux_hygiene,
    attribute_frame_hitches,
    discover_frames_csv,
    run_hygiene_audit,
)
from tests.mock_servers import MockUnityBridgeServer


def _make_jpeg(rgb: tuple[int, int, int], size: tuple[int, int] = (2000, 1000)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_ui_audit_text_overflows_and_glyph_collisions() -> None:
    day_jpg = _make_jpeg((130, 100, 80), size=(640, 360))

    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "capture":
                return True, {"width": 640, "height": 360, "format": "jpeg", "seq": 1, "bytes": len(day_jpg)}, day_jpg, ""
            if op == "ui_audit":
                return True, {
                    "screenWidth": 1920,
                    "screenHeight": 1080,
                    "elementCount": 14,
                    "totalViolations": 3,
                    "outOfBounds": [],
                    "truncatedText": [],
                    "overlaps": [],
                    "textHygiene": [],
                    "textOverflows": [
                        {
                            "name": "BatteryStoreBar_Label",
                            "path": "Canvas/TopBar/TopPowerModule/BatteryStoreBar/BatteryStoreBar_Label",
                            "text": "储能 32.0/40.0 kWh · 现载撑 1.3日",
                            "overflowPxX": 14.5,
                            "overflowPxY": 0.0,
                            "containerWidth": 202.0,
                            "renderedWidth": 216.5,
                        }
                    ],
                    "textOverlaps": [
                        {
                            "a": "BatteryStoreBar_Label",
                            "b": "FuturePowerForecastBar",
                            "textA": "储能 32.0/40.0 kWh · 现载撑 1.3日",
                            "textB": "",
                            "overlapPxX": 9.2,
                            "overlapPxY": 16.0,
                            "kind": "sibling_spill",
                        },
                        {
                            "a": "ForecastLabel",
                            "b": "DayTimelineBar_Label",
                            "textA": "偏紧 -7.2 kWh",
                            "textB": "第 3 火星日",
                            "overlapPxX": 10.0,
                            "overlapPxY": 14.0,
                            "kind": "glyph_collision",
                        },
                    ],
                }, b"", ""
            if op == "telemetry" and args.get("includeFindings"):
                return True, {"telemetry": srv.telemetry_data, "findings": []}, b"", ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        with BridgeClient(tcp_port=srv.tcp_port) as bridge:
            res = run_hygiene_audit(bridge, phase="day")

        assert res["passed"] is False
        blocker_sigs = {b["signature"] for b in res["blockers"]}
        warning_sigs = {w["signature"] for w in res["warnings"]}
        assert "ui_glyph_collision:ForecastLabel:DayTimelineBar_Label" in blocker_sigs
        assert "ui_text_overflow:BatteryStoreBar_Label" in warning_sigs
        assert "ui_text_overlap:BatteryStoreBar_Label:FuturePowerForecastBar" in warning_sigs


def test_analyze_ui_ux_hygiene_detects_sibling_overlap() -> None:
    elements = [
        {
            "kind": "text",
            "name": "PillA",
            "path": "Canvas/TopBar/Row/PillA",
            "text": "储能 10 kWh",
            "visible": True,
            "nx": 0.20,
            "ny": 0.03,
            "nw": 0.12,
            "nh": 0.03,
        },
        {
            "kind": "text",
            "name": "PillB",
            "path": "Canvas/TopBar/Row/PillB",
            "text": "偏紧 -5 kWh",
            "visible": True,
            "nx": 0.28,
            "ny": 0.03,
            "nw": 0.08,
            "nh": 0.03,
        },
        {
            "kind": "text",
            "name": "PillC",
            "path": "Canvas/TopBar/Row/PillC",
            "text": "第 1 火星日",
            "visible": True,
            "nx": 0.45,
            "ny": 0.03,
            "nw": 0.10,
            "nh": 0.03,
        },
    ]
    report = analyze_ui_ux_hygiene(elements)
    sigs = {v["signature"] for v in report["violations"]}
    assert "ui_ux:sibling_overlap:PillA:PillB" in sigs
    assert not any("PillC" in s for s in sigs)


def test_attribute_frame_hitches_all_four_buckets(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-01"
    perf_dir = run_dir / "allowed" / "run-data" / "performance" / "20261203T033636986Z-test"
    ev_dir = run_dir / "evidence"
    perf_dir.mkdir(parents=True)
    ev_dir.mkdir(parents=True)

    # 2026-12-03T03:36:36.9869870Z -> 7-digit .NET UTC fractional seconds
    run_json = perf_dir / "run.json"
    run_json.write_text(
        json.dumps({"started_at_utc": "2026-12-03T03:36:36.9869870Z"}),
        encoding="utf-8",
    )
    base_ts = 1796268996.986987

    frames_csv = perf_dir / "frames.csv"
    frames_csv.write_text(
        "frame,time_s,frame_ms\n"
        "1,0.350,350.0\n"          # startup (frame <= 15)
        "2,1.400,900.0\n"          # startup (time_s <= 5.0)
        "500,32.500,120.0\n"       # capture (step 1 look at +33.0s)
        "1000,60.000,16.7\n"       # normal frame
        "1500,80.200,320.0\n"      # action (step 2 click at +81.0s)
        "2000,110.000,280.0\n"     # steady_state (mid-wait, 5s before wait end at +115.0s)
        "2300,114.600,130.0\n"     # capture (trailing wait capture at +115.0s)
        "2600,140.000,210.0\n",    # capture (sweep at +148.0s)
        encoding="utf-8",
    )

    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        "\n".join(
            [
                json.dumps({"kind": "step", "step": 1, "ts": base_ts + 33.0, "t": 33.0, "action": "look", "detail": ""}),
                json.dumps({"kind": "step", "step": 2, "ts": base_ts + 81.0, "t": 81.0, "action": "click", "detail": "@690,560(left)"}),
                json.dumps({"kind": "step", "step": 3, "ts": base_ts + 115.0, "t": 115.0, "action": "wait", "detail": "8.0s"}),
                json.dumps({"kind": "step", "step": 4, "ts": base_ts + 148.0, "t": 148.0, "action": "sweep", "detail": "pattern=full"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bridge_json = ev_dir / "bridge.json"
    bridge_json.write_text(json.dumps({"tcpPort": 12345, "pid": 99}), encoding="utf-8")
    assert discover_frames_csv(bridge_json) == frames_csv.resolve()

    attr = attribute_frame_hitches(frames_csv, journal, hitch_threshold_ms=100.0)
    assert attr["available"] is True
    assert attr["alignmentMode"] == "run_json_utc"
    assert attr["counts"] == {"startup": 2, "capture": 3, "action": 1, "steady_state": 1}
    assert attr["steadyStateMaxHitchMs"] == 280.0
    assert any("step 2 click @690,560(left)" in s for s in attr["actionSteps"])

    # Verify run_hygiene_audit escalates steady_state >= 250ms to blocker
    day_jpg = _make_jpeg((130, 100, 80), size=(640, 360))
    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "capture":
                return True, {"width": 640, "height": 360, "format": "jpeg", "seq": 1, "bytes": len(day_jpg)}, day_jpg, ""
            if op == "ui_audit":
                return True, {
                    "screenWidth": 1920, "screenHeight": 1080, "elementCount": 5, "totalViolations": 0,
                    "outOfBounds": [], "truncatedText": [], "overlaps": [], "textHygiene": [],
                }, b"", ""
            if op == "telemetry" and args.get("includeFindings"):
                return True, {
                    "telemetry": srv.telemetry_data,
                    "findings": [{"category": "perf_leak", "severity": "blocker", "signature": "perf_leak:frame_hitch_gt100ms", "summary": "Frame hitch >100ms"}],
                }, b"", ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        with BridgeClient(tcp_port=srv.tcp_port) as bridge:
            audit_steady = run_hygiene_audit(bridge, phase="day", frames_csv_path=frames_csv, journal_path=journal)
            assert audit_steady["passed"] is False
            assert any(b["signature"] == "perf_leak:steady_state_hitch" for b in audit_steady["blockers"])
            assert any(w["signature"] == "perf_leak:action_hitch" for w in audit_steady["warnings"])

            # Startup-only CSV should NOT trigger false warning/blocker from raw frame_hitch_gt100ms
            startup_only_csv = perf_dir / "frames_startup.csv"
            startup_only_csv.write_text("frame,time_s,frame_ms\n1,0.3,400.0\n20,10.0,16.5\n", encoding="utf-8")
            audit_clean = run_hygiene_audit(bridge, phase="day", frames_csv_path=startup_only_csv, journal_path=journal)
            assert audit_clean["passed"] is True
            assert not any(w.get("signature") == "perf_leak:frame_hitch_gt100ms" for w in audit_clean["warnings"])


def test_play_cli_aesthetic_pack_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    play_dir = tmp_path / "play"
    assets_dir = play_dir / "assets"
    assets_dir.mkdir(parents=True)

    f1 = play_dir / "step_001_look.jpg"
    f1_grid = play_dir / "step_001_look_grid.jpg"
    f2 = play_dir / "step_002_click.jpg"
    f3 = play_dir / "step_003_hover.jpg"
    f4 = play_dir / "step_004_wait.jpg"
    sweep = play_dir / "step_005_sweep_full_sheet.jpg"
    asset_img = assets_dir / "solar_2x2.png"

    for p, rgb in (
        (f1, (100, 90, 80)),
        (f1_grid, (0, 255, 255)),
        (f2, (150, 110, 75)),
        (f3, (140, 100, 70)),
        (f4, (30, 40, 70)),
        (sweep, (120, 95, 85)),
    ):
        p.write_bytes(_make_jpeg(rgb, size=(2000, 1000)))
    Image.new("RGB", (1800, 1800), (180, 180, 180)).save(asset_img, format="PNG")

    (play_dir / "journal.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"kind": "step", "step": 1, "action": "look", "frame_path": str(f1), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 2, "action": "click", "frame_path": str(f2), "reflectionReasons": ["phase_shift"]}),
                json.dumps({"kind": "step", "step": 3, "action": "hover", "frame_path": str(f3), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 4, "action": "wait", "frame_path": str(f4), "reflectionReasons": []}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (play_dir / "memory.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode_id": 1, "step_start": 1, "step_end": 2, "phase": "opening_hud"},
                    {"episode_id": 2, "step_start": 3, "step_end": 3, "phase": "build_solar"},
                    {"episode_id": 3, "step_start": 4, "step_end": 4, "phase": "night_storm"},
                ]
            }
        ),
        encoding="utf-8",
    )
    style_bible = tmp_path / "style.md"
    style_bible.write_text("# Mars Style Bible\nDark basalt + bright ochre dust + aerospace telemetry HUD.\n", encoding="utf-8")

    rc = cli_main(
        [
            "play",
            "aesthetic-pack",
            "--out",
            str(play_dir),
            "--style-bible",
            str(style_bible),
            "--stage",
            "p0",
            "--max-width",
            "1200",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["frameCount"] >= 5

    manifest = json.loads(Path(out["manifestPath"]).read_text(encoding="utf-8"))
    assert manifest["schema"] == "localpilot.aesthetic_pack.v1"
    assert manifest["stage"] == "p0"
    assert manifest["layers"]["asset_2x2"]
    assert manifest["layers"]["terrain_lighting"]
    assert manifest["layers"]["ui_ux"]

    for item in manifest["frames"]:
        assert "_grid" not in item["sourcePath"]
        packed = Path(item["packedPath"])
        assert packed.exists()
        with Image.open(packed) as im:
            assert im.size[0] <= 1200

    rubric = Path(out["rubricPromptPath"]).read_text(encoding="utf-8")
    assert "UI/UX 信息层级与质感" in rubric
    assert "资产造型与材质表现" in rubric
    assert "地形与光影氛围" in rubric
    assert "整体风格统一性" in rubric
    assert "EXIT_GATE: PASS" in rubric
    assert "P0" in rubric
    assert "Dark basalt" in rubric


def test_aesthetic_pack_does_not_mislabel_poststorm_as_storm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    play_dir = tmp_path / "play_r3"
    play_dir.mkdir(parents=True)

    f1 = play_dir / "step_001_look.jpg"
    f2 = play_dir / "step_002_click.jpg"
    f_night = play_dir / "step_015_wait.jpg"
    f_storm = play_dir / "step_017_wait.jpg"
    f_post = play_dir / "step_020_wait.jpg"

    f1.write_bytes(_make_jpeg((110, 90, 75), size=(640, 360)))
    f2.write_bytes(_make_jpeg((140, 100, 70), size=(640, 360)))
    f_night.write_bytes(_make_jpeg((22, 26, 38), size=(640, 360)))       # dark night luma ~26
    f_storm.write_bytes(_make_jpeg((135, 92, 62), size=(640, 360)))      # burnt ochre storm
    f_post.write_bytes(_make_jpeg((155, 112, 82), size=(640, 360)))      # bright post-storm day

    (play_dir / "journal.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"kind": "step", "step": 1, "action": "look", "frame_path": str(f1), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 2, "action": "click", "frame_path": str(f2), "reflectionReasons": ["phase_shift"]}),
                json.dumps({"kind": "step", "step": 15, "action": "wait", "frame_path": str(f_night), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 17, "action": "wait", "frame_path": str(f_storm), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 20, "action": "wait", "frame_path": str(f_post), "reflectionReasons": []}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (play_dir / "memory.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode_id": 1, "step_start": 1, "step_end": 2, "phase": "Sol1_Opening"},
                    {"episode_id": 2, "step_start": 15, "step_end": 15, "phase": "Sol2_Night"},
                    {"episode_id": 3, "step_start": 17, "step_end": 17, "phase": "Sol4_DustStorm"},
                    {"episode_id": 4, "step_start": 20, "step_end": 20, "phase": "Sol5_PostStorm_DustyDay"},
                ]
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["play", "aesthetic-pack", "--out", str(play_dir), "--stage", "p0", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    manifest = json.loads(Path(out["manifestPath"]).read_text(encoding="utf-8"))
    by_slot = {item["slot"]: item for item in manifest["frames"]}
    assert by_slot["storm_lighting"]["step"] == 17
    assert by_slot["night_lighting"]["step"] == 15
    assert by_slot["day_lighting"]["step"] == 20


def test_aesthetic_pack_skips_escape_and_pause_frames_for_ui_slots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    play_dir = tmp_path / "play_ui_filter"
    play_dir.mkdir(parents=True)

    f1 = play_dir / "step_001_look.jpg"
    f2 = play_dir / "step_002_click.jpg"
    f4_esc = play_dir / "step_004_key.jpg"
    f7_hover = play_dir / "step_007_hover.jpg"
    f10_pause = play_dir / "step_010_key.jpg"
    for p in (f1, f2, f4_esc, f7_hover, f10_pause):
        p.write_bytes(_make_jpeg((140, 100, 75), size=(640, 360)))

    (play_dir / "journal.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"kind": "step", "step": 1, "action": "look", "detail": "", "frame_path": str(f1), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 2, "action": "click", "detail": "@155,340", "frame_path": str(f2), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 4, "action": "key", "detail": "keys=escape", "frame_path": str(f4_esc), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 7, "action": "hover", "detail": "@500,450", "frame_path": str(f7_hover), "reflectionReasons": []}),
                json.dumps({"kind": "step", "step": 10, "action": "key", "detail": "keys=escape", "frame_path": str(f10_pause), "reflectionReasons": ["phase_shift"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (play_dir / "memory.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode_id": 1, "step_start": 1, "step_end": 1, "phase": "Title"},
                    {"episode_id": 2, "step_start": 2, "step_end": 2, "phase": "Sol1_Opening"},
                    {"episode_id": 3, "step_start": 4, "step_end": 7, "phase": "BuildMode_Solar_Blocked"},
                    {"episode_id": 4, "step_start": 10, "step_end": 10, "phase": "PauseMenu"},
                ]
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["play", "aesthetic-pack", "--out", str(play_dir), "--stage", "p0", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    manifest = json.loads(Path(out["manifestPath"]).read_text(encoding="utf-8"))
    by_slot = {item["slot"]: item for item in manifest["frames"]}
    assert by_slot["opening_hud"]["step"] == 2
    assert by_slot["buildmode_solar_blocked"]["step"] == 7


