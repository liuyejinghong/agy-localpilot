"""Unit & mock-bridge tests for play clip (hd/ring), keyframe selection, hitch attribution,
diegetic-plausibility blind critique, and Layer D 5-dimension aesthetic-pack.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from localpilot.cli import main as cli_main
from localpilot.runtime.aesthetic import build_aesthetic_pack
from localpilot.runtime.hitch_csv import attribute_frame_hitches
from localpilot.runtime.temporal import (
    ACTION_CLIP_SCHEMA,
    compute_roi_box,
    select_temporal_keyframes,
)
from tests.mock_servers import MockUnityBridgeServer


def _make_scene_jpeg(
    bg: tuple[int, int, int],
    *,
    box_color: tuple[int, int, int] | None = None,
    box_rect: tuple[int, int, int, int] = (460, 260, 620, 420),
    size: tuple[int, int] = (1280, 720),
) -> bytes:
    img = Image.new("RGB", size, bg)
    if box_color is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle(box_rect, fill=box_color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_select_temporal_keyframes_preserves_anchors_and_pre_post_peaks() -> None:
    # 20 frames with two distinct ROI transition spikes at index 6 and index 14
    deltas: list[float | None] = [None] + [0.4] * 19
    deltas[6] = 24.5
    deltas[14] = 18.2
    picked = select_temporal_keyframes(deltas, tiles=12, has_trigger=True)

    assert len(picked) == 12
    assert picked == sorted(set(picked))
    assert 0 in picked
    assert 1 in picked
    assert 19 in picked
    # Pre/post pairs around both peaks must be preserved
    assert 5 in picked and 6 in picked
    assert 13 in picked and 14 in picked

    # Global lighting shift (high global_delta) should not steal peak from localized ROI transition
    roi_d: list[float | None] = [None] + [0.3] * 19
    glob_d: list[float | None] = [None] + [0.3] * 19
    roi_d[7] = 15.0
    glob_d[7] = 2.0  # localized object transition
    roi_d[16] = 60.0
    glob_d[16] = 85.0  # global day->night lighting sweep
    picked_local = select_temporal_keyframes(roi_d, global_deltas=glob_d, tiles=9, has_trigger=True)
    assert 6 in picked_local and 7 in picked_local


def test_play_clip_hd_mode_with_click_roi_and_popin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame_base = _make_scene_jpeg((120, 95, 75))
    frame_pop = _make_scene_jpeg((120, 95, 75), box_color=(240, 240, 250))
    call_idx = {"n": 0}

    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "capture":
                call_idx["n"] += 1
                raw = frame_base if call_idx["n"] <= 2 else frame_pop
                return (
                    True,
                    {"width": 1280, "height": 720, "format": "jpeg", "seq": call_idx["n"], "bytes": len(raw)},
                    raw,
                    "",
                )
            return None  # type: ignore[return-value]

        orig = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig(op, args)  # type: ignore[method-assign]

        bridge_json = tmp_path / "bridge.json"
        bridge_json.write_text(json.dumps({"tcpPort": srv.tcp_port, "pid": 4242}), encoding="utf-8")
        out_dir = tmp_path / "play"

        rc = cli_main(
            [
                "play",
                "clip",
                "--label",
                "build_site",
                "--source",
                "hd",
                "--duration",
                "2.0",
                "--fps",
                "2.5",
                "--tiles",
                "9",
                "--click",
                "420",
                "470",
                "--no-mp4",
                "--bridge-json",
                str(bridge_json),
                "--out",
                str(out_dir),
                "--json",
            ]
        )
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["ok"] is True
        assert data["sourceMode"] == "hd"
        assert data["roiSource"] == "explicit"
        assert data["frameCount"] >= 3
        assert data["maxRoiStepDeltaPct"] >= 10.0
        assert Path(data["filmstripPath"]).is_file()
        assert Path(data["roiFilmstripPath"]).is_file()
        meta = json.loads(Path(data["metaPath"]).read_text(encoding="utf-8"))
        assert meta["schema"] == ACTION_CLIP_SCHEMA
        assert meta["sourceResolution"] == [1280, 720]
        assert any(p.get("nx") == pytest.approx(0.42) and p.get("ny") == pytest.approx(0.47) for p in srv.pointers)


def test_play_clip_ring_mode_dumps_via_tmp_and_cleans_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame_a = _make_scene_jpeg((110, 90, 70), size=(960, 540))
    frame_b = _make_scene_jpeg((110, 90, 70), box_color=(40, 210, 230), box_rect=(360, 200, 520, 320), size=(960, 540))
    dumped_dirs: list[Path] = []

    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "record":
                act = args.get("action")
                if act == "dump":
                    d = Path(str(args.get("dir")))
                    assert str(d).startswith("/tmp/")
                    d.mkdir(parents=True, exist_ok=True)
                    dumped_dirs.append(d)
                    for i, raw in enumerate([frame_a, frame_a, frame_b, frame_b], start=1):
                        (d / f"frame_{i:06d}.jpg").write_bytes(raw)
                    return True, {"written": 4, "dir": str(d)}, b"", ""
                return True, {"recording": act == "start", "fps": 2.0, "count": 4}, b"", ""
            return None  # type: ignore[return-value]

        orig = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig(op, args)  # type: ignore[method-assign]

        bridge_json = tmp_path / "bridge.json"
        bridge_json.write_text(json.dumps({"tcpPort": srv.tcp_port, "pid": 4243}), encoding="utf-8")
        out_dir = tmp_path / "play_ring"

        rc = cli_main(
            [
                "play",
                "clip",
                "--label",
                "ring_test",
                "--source",
                "ring",
                "--duration",
                "2.0",
                "--fps",
                "2.0",
                "--tiles",
                "9",
                "--no-mp4",
                "--bridge-json",
                str(bridge_json),
                "--out",
                str(out_dir),
                "--json",
            ]
        )
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["ok"] is True
        assert data["sourceMode"] == "ring"
        assert data["roiSource"] == "auto_uncertain"
        assert data["frameCount"] == 4
        assert Path(data["filmstripPath"]).is_file()
        assert Path(data["roiFilmstripPath"]).is_file()
        assert dumped_dirs and not dumped_dirs[0].exists()


def test_hitch_attribution_classifies_clip_as_capture(tmp_path: Path) -> None:
    frames_csv = tmp_path / "frames.csv"
    frames_csv.write_text(
        "frame,time_s,frame_ms\n"
        "100,25.0,16.5\n"
        "120,32.0,185.0\n",
        encoding="utf-8",
    )
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        json.dumps(
            {
                "kind": "step",
                "step": 4,
                "action": "clip",
                "detail": "label=build_site src=hd duration=20.0s fps=1.50",
                "t": 40.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res = attribute_frame_hitches(frames_csv, journal)
    assert res["available"] is True
    assert res["counts"]["capture"] == 1
    assert res["counts"]["steady_state"] == 0


def test_critique_diegetic_plausibility_dry_run_scrubs_names_and_is_zero_spoiler(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f1 = tmp_path / "clip_solar_magic_bug_filmstrip.jpg"
    f2 = tmp_path / "clip_solar_magic_bug_roi.jpg"
    f1.write_bytes(_make_scene_jpeg((100, 80, 60), size=(320, 180)))
    f2.write_bytes(_make_scene_jpeg((100, 80, 60), size=(320, 180)))

    rc = cli_main(
        [
            "play",
            "critique",
            str(f1),
            str(f2),
            "--preset",
            "diegetic-plausibility",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["blindNames"] is True
    prompt_l = out["prompt"].lower()
    assert "solar" not in prompt_l
    assert "magic" not in prompt_l
    assert "VERIFIED_CAUSAL_BREAK" in out["prompt"]
    assert "INSUFFICIENT_VISUAL_EVIDENCE" in out["prompt"]
    # Attached paths must be scrubbed to neutral evidence_01.jpg / evidence_02.jpg
    attached_names = [Path(p).name for p in out["attachedFrames"]]
    assert attached_names == ["evidence_01.jpg", "evidence_02.jpg"]
    assert all("solar" not in a and "magic" not in a for a in out["attachedFrames"])


def test_aesthetic_pack_layer_d_enables_5d_rubric_and_preserves_4d_without_clips(tmp_path: Path) -> None:
    # Case 1: Without action clips -> exact 4D rubric preserved
    dir_4d = tmp_path / "play_4d"
    dir_4d.mkdir()
    (dir_4d / "step_001_look.jpg").write_bytes(_make_scene_jpeg((120, 100, 80), size=(640, 360)))
    res_4d = build_aesthetic_pack(dir_4d, stage="p1")
    rubric_4d = Path(res_4d["rubricPromptPath"]).read_text(encoding="utf-8")
    assert "四维评级表" in rubric_4d
    assert "物理因果与题材可信度" not in rubric_4d

    # Case 2: With Layer D action clips -> 5D rubric + neutral blind captions (no label leak)
    dir_5d = tmp_path / "play_5d"
    dir_5d.mkdir()
    (dir_5d / "step_001_look.jpg").write_bytes(_make_scene_jpeg((120, 100, 80), size=(640, 360)))
    (dir_5d / "clip_step_005_clip_solar_magic_filmstrip.jpg").write_bytes(_make_scene_jpeg((110, 95, 80), size=(640, 360)))
    (dir_5d / "clip_step_005_clip_solar_magic_roi.jpg").write_bytes(_make_scene_jpeg((110, 95, 80), size=(480, 360)))
    res_5d = build_aesthetic_pack(dir_5d, stage="p1")
    rubric_5d = Path(res_5d["rubricPromptPath"]).read_text(encoding="utf-8")
    assert res_5d["layers"].get("action_clips") == 2
    assert "五维评级表" in rubric_5d
    assert "物理因果与题材可信度" in rubric_5d
    assert "VERIFIED_CAUSAL_BREAK" in rubric_5d
    assert "solar" not in rubric_5d.lower()
    assert "magic" not in rubric_5d.lower()
