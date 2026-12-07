"""Unit tests for Gemini Decision 1 visual slot classifier (`aesthetic-pack`) and Tier-0.5 `play gate`."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from localpilot.cli import main as cli_main
from localpilot.decision.cloud_gemini import DecisionSafetyBlockedError
from localpilot.runtime.aesthetic import build_aesthetic_pack
from localpilot.runtime.decision_gate import (
    DECISION_GATE_SCHEMA,
    run_clip_gate,
    run_decision_gate,
    run_visual_gate,
)


def _make_jpg(rgb: tuple[int, int, int], size: tuple[int, int] = (640, 360)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class _FakeVisualClassifierEngine:
    model_id = "gemini-decision-1"

    def __init__(self, table: dict[str, tuple[str, str, float]]) -> None:
        self._table = table
        self.calls: list[dict[str, Any]] = []

    def decide_multimodal(self, *, input_blocks: list[dict[str, Any]], questions: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.calls.append({"input_blocks": input_blocks, "questions": questions})
        assert len(input_blocks) == 1 and input_blocks[0]["type"] == "image"
        name = Path(input_blocks[0]["path"]).name
        role, light, settled = self._table.get(name, ("gameplay_hud", "day_clear", 0.95))
        return {
            "model": self.model_id,
            "latency_ms": 120.0,
            "usage": {"total_input_tokens": 350, "total_output_tokens": 0},
            "estimated_cost_usd": 0.000035,
            "answers": {
                "scene_role": {"type": "choice", "choice": role, "confidence": 0.93, "probabilities": {role: 0.93}},
                "lighting": {"type": "choice", "choice": light, "confidence": 0.91, "probabilities": {light: 0.91}},
                "settled": {"type": "noul", "noul": settled, "confidence": max(settled, 1.0 - settled)},
            },
        }


def test_aesthetic_pack_visual_classifier_overrides_misleading_names_and_skips_pause(tmp_path: Path) -> None:
    play_dir = tmp_path / "play_visual"
    play_dir.mkdir(parents=True)

    # Deliberately neutral / misleading filenames and NO phase labels in memory.json
    frames = [
        ("step_001_look.jpg", (90, 90, 90)),
        ("step_002_click.jpg", (130, 100, 80)),
        ("step_003_click.jpg", (130, 100, 80)),   # visually pause modal, no escape key recorded!
        ("step_004_click.jpg", (140, 105, 82)),   # visually mgmt_materials
        ("step_005_click.jpg", (140, 105, 82)),   # visually mgmt_research
        ("step_006_wait.jpg", (150, 95, 65)),     # visually day_storm
        ("step_007_wait.jpg", (25, 28, 42)),      # visually night
    ]
    journal_lines = []
    for idx, (fname, rgb) in enumerate(frames, start=1):
        fp = play_dir / fname
        fp.write_bytes(_make_jpg(rgb))
        journal_lines.append(json.dumps({"kind": "step", "step": idx, "action": "click", "detail": "", "frame_path": str(fp)}))
    (play_dir / "journal.jsonl").write_text("\n".join(journal_lines) + "\n", encoding="utf-8")

    fake_engine = _FakeVisualClassifierEngine(
        {
            "step_001_look.jpg": ("title_screen", "not_applicable", 0.96),
            "step_002_click.jpg": ("gameplay_hud", "day_clear", 0.95),
            "step_003_click.jpg": ("pause_or_system_modal", "not_applicable", 0.95),
            "step_004_click.jpg": ("mgmt_materials", "not_applicable", 0.94),
            "step_005_click.jpg": ("mgmt_research", "not_applicable", 0.94),
            "step_006_wait.jpg": ("gameplay_hud", "day_storm", 0.92),
            "step_007_wait.jpg": ("gameplay_hud", "night", 0.93),
        }
    )

    res = build_aesthetic_pack(
        play_dir,
        stage="p1",
        max_frames=10,
        classifier="decision1",
        classifier_resolution="low",
        decision_engine=fake_engine,
    )
    assert res["ok"] is True
    assert res["classifier"]["usedDecision1"] is True
    assert res["classifier"]["classifiedCount"] == 7

    manifest = json.loads(Path(res["manifestPath"]).read_text(encoding="utf-8"))
    by_slot = {item["slot"]: item for item in manifest["frames"]}
    assert by_slot["title_or_entry"]["step"] == 1
    assert by_slot["opening_hud"]["step"] == 2
    assert by_slot["mgmt_materials"]["step"] == 4
    assert by_slot["mgmt_research"]["step"] == 5
    assert by_slot["storm_lighting"]["step"] == 6
    assert by_slot["night_lighting"]["step"] == 7
    # Visually detected pause modal (step 3) must NOT be selected into UI/secondary slots
    assert all(item["step"] != 3 for item in manifest["frames"])
    assert by_slot["storm_lighting"]["visualClass"]["lighting"] == "day_storm"


def test_aesthetic_pack_classifier_auto_falls_back_cleanly_on_error(tmp_path: Path) -> None:
    play_dir = tmp_path / "play_auto_fb"
    play_dir.mkdir(parents=True)
    (play_dir / "step_001_look.jpg").write_bytes(_make_jpg((120, 90, 70)))

    class _FailingEngine:
        def decide_multimodal(self, **_: Any) -> dict[str, Any]:
            raise RuntimeError("API key missing")

    res = build_aesthetic_pack(play_dir, classifier="auto", decision_engine=_FailingEngine())
    assert res["ok"] is True
    assert res["classifier"]["usedDecision1"] is False
    assert "API key missing" in res["classifier"].get("fallbackReason", "")

    # Default classifier is "auto" and short-circuits cleanly to heuristic when no API key is present
    res_default = build_aesthetic_pack(play_dir)
    assert res_default["ok"] is True
    assert res_default["classifier"]["mode"] == "auto"
    assert res_default["classifier"]["usedDecision1"] is False
    assert "not set" in res_default["classifier"].get("fallbackReason", "")


def _clip_answers(*, pop_in: float = 0.05, conf: float = 0.95, plaus: float = 2.8, clarity: float = 2.7) -> dict[str, Any]:
    defect_keys = (
        "instant_pop_in",
        "actor_teleportation",
        "floating_or_ungrounded",
        "severe_clipping",
        "tether_or_beam_misaligned",
        "missing_causal_feedback",
        "visual_glitch_or_flicker",
        "hud_world_mismatch",
    )
    ans: dict[str, Any] = {}
    for k in defect_keys:
        p = pop_in if k == "instant_pop_in" else 0.04
        ans[k] = {"type": "noul", "noul": p, "confidence": conf}
    ans["physical_plausibility_score"] = {"type": "score", "score": plaus, "confidence": 0.9, "probabilities": {}}
    ans["visual_clarity_score"] = {"type": "score", "score": clarity, "confidence": 0.9, "probabilities": {}}
    return ans


def test_clip_gate_native_mp4_verdicts_zero_spoiler_and_storyboard_fallback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mp4_file = tmp_path / "clip_solar_magic_teleport_bug.mp4"
    mp4_file.write_bytes(b"\x00\x00\x00\x18ftypmp42fakevideo")

    captured_calls: list[dict[str, Any]] = []

    class _FakeClipEngine:
        model_id = "gemini-decision-1"

        def __init__(self, ans: dict[str, Any]) -> None:
            self.ans = ans

        def decide_multimodal(self, *, input_blocks: list[dict[str, Any]], questions: dict[str, Any], **_: Any) -> dict[str, Any]:
            captured_calls.append({"input_blocks": input_blocks, "questions": questions})
            return {
                "model": self.model_id,
                "latency_ms": 210.0,
                "usage": {"total_input_tokens": 4200, "total_output_tokens": 0},
                "estimated_cost_usd": 0.00042,
                "answers": self.ans,
            }

    # 1) Pass verdict + zero-spoiler check (filename must NOT leak into prompt text)
    pass_res = run_clip_gate(mp4_file, engine=_FakeClipEngine(_clip_answers()), out_dir=tmp_path / "gate_out")
    assert pass_res["schema"] == DECISION_GATE_SCHEMA
    assert pass_res["inputMode"] == "native_video"
    assert pass_res["decision"] == "pass_skip_deep_critique"
    assert pass_res["skipDeepCritique"] is True
    assert Path(pass_res["reportPath"]).is_file()
    sent_text = " ".join(b["text"] for b in captured_calls[-1]["input_blocks"] if b["type"] == "text").lower()
    assert "solar" not in sent_text and "magic" not in sent_text and "teleport" not in sent_text

    # 2) Defect escalation
    bad_res = run_clip_gate(mp4_file, engine=_FakeClipEngine(_clip_answers(pop_in=0.88, plaus=1.1)))
    assert bad_res["decision"] == "escalate_defect_detected"
    assert bad_res["skipDeepCritique"] is False
    assert bad_res["flaggedDefects"][0]["check"] == "instant_pop_in"

    # 3) Low confidence escalation
    low_res = run_clip_gate(mp4_file, engine=_FakeClipEngine(_clip_answers(pop_in=0.30, conf=0.52, plaus=2.4)))
    assert low_res["decision"] == "escalate_low_confidence"
    assert low_res["skipDeepCritique"] is False
    assert len(low_res["uncertainChecks"]) >= 1

    # 4) clip_*_meta.json fallback to storyboards when mp4Path is empty (--no-mp4) + zero-spoiler on label
    fs = tmp_path / "clip_01_filmstrip.jpg"
    roi = tmp_path / "clip_01_roi.jpg"
    fs.write_bytes(_make_jpg((110, 90, 70)))
    roi.write_bytes(_make_jpg((110, 90, 70)))
    meta_file = tmp_path / "clip_01_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "label": "secret_solar_popin_bug",
                "actualDurationSec": 20.0,
                "actualFps": 1.5,
                "frameCount": 30,
                "shownMaxGapSec": 2.0,
                "mp4Path": "",
                "filmstripPath": str(fs),
                "roiFilmstripPath": str(roi),
            }
        ),
        encoding="utf-8",
    )
    fb_res = run_clip_gate(meta_file, engine=_FakeClipEngine(_clip_answers()))
    assert fb_res["inputMode"] == "storyboard_fallback"
    sent_text_fb = " ".join(b["text"] for b in captured_calls[-1]["input_blocks"] if b["type"] == "text").lower()
    assert "secret_solar_popin_bug" not in sent_text_fb
    assert "duration=20.0s" in sent_text_fb

    # 5) CLI dry-run smoke check
    rc = cli_main(["play", "gate", str(mp4_file), "--dry-run", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["dryRun"] is True
    assert cli_out["preset"] == "clip-plausibility"
    assert cli_out["questionCount"] == 10


def test_visual_gate_on_aesthetic_pack_and_safety_block_and_fail_on_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack_dir = tmp_path / "aesthetic_pack"
    pack_dir.mkdir(parents=True)
    f1 = pack_dir / "01_ui_ux_hud.jpg"
    f2 = pack_dir / "02_terrain_storm.jpg"
    f1.write_bytes(_make_jpg((120, 100, 80)))
    f2.write_bytes(_make_jpg((140, 95, 65)))
    (pack_dir / "manifest.json").write_text(
        json.dumps({"frames": [{"packedPath": str(f1)}, {"packedPath": str(f2)}]}),
        encoding="utf-8",
    )

    def _make_visual_ans(*, clipping: float = 0.05, qual: float = 2.6) -> dict[str, Any]:
        keys = (
            "text_clipping_or_overlap",
            "missing_texture_or_corrupt",
            "terrain_seam_or_zfighting",
            "hud_prose_wall",
            "ai_slop_chrome",
            "unexplained_ground_visuals",
            "poor_lighting_readability",
            "duplicate_or_dead_controls",
        )
        ans = {k: {"type": "noul", "noul": clipping if k == "text_clipping_or_overlap" else 0.04, "confidence": 0.94} for k in keys}
        ans["ui_visual_quality_score"] = {"type": "score", "score": qual, "confidence": 0.9, "probabilities": {}}
        return ans

    class _FakeVisualEngine:
        model_id = "gemini-decision-1"

        def __init__(self, mode: str) -> None:
            self.mode = mode

        def decide_multimodal(self, *, input_blocks: list[dict[str, Any]], questions: dict[str, Any], **_: Any) -> dict[str, Any]:
            img_name = Path(input_blocks[1]["path"]).name
            if self.mode == "safety" and img_name.startswith("02_"):
                raise DecisionSafetyBlockedError("blocked", code="image_safety")
            if self.mode == "defect" and img_name.startswith("01_"):
                ans = _make_visual_ans(clipping=0.91, qual=1.0)
            else:
                ans = _make_visual_ans()
            return {
                "model": self.model_id,
                "latency_ms": 150.0,
                "usage": {"total_input_tokens": 1200, "total_output_tokens": 0},
                "estimated_cost_usd": 0.00012,
                "answers": ans,
            }

    # Clean pass
    res_ok = run_decision_gate([pack_dir], preset="auto", engine=_FakeVisualEngine("clean"))
    assert res_ok["preset"] == "visual-redlines"
    assert res_ok["decision"] == "pass_skip_deep_critique"
    assert res_ok["skipDeepCritique"] is True

    # Safety block escalates cleanly without crashing
    res_safe = run_visual_gate([pack_dir], engine=_FakeVisualEngine("safety"))
    assert res_safe["decision"] == "escalate_safety_blocked"
    assert res_safe["safetyBlockedCount"] == 1
    assert res_safe["skipDeepCritique"] is False

    # CLI --fail-on-defect returns exit code 1 when defect detected
    monkeypatch.setattr("localpilot.runtime.decision_gate._get_default_engine", lambda: _FakeVisualEngine("defect"))
    rc = cli_main(["play", "gate", str(pack_dir), "--fail-on-defect", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "escalate_defect_detected"
    assert out["defectFrameCount"] == 1
