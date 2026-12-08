"""Comprehensive unit & integration tests for agy-localpilot v0.4.0 upgrades."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from localpilot.cli import main as cli_main
from localpilot.decision.cloud_gemini import GeminiCloudDecisionEngine
from localpilot.runtime.aesthetic import build_aesthetic_pack
from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.decision_gate import (
    run_action_feedback_gate,
    run_decision_gate,
    run_pacing_flow_gate,
    run_visual_gate,
)
from localpilot.runtime.hygiene import analyze_copy_and_ia_hygiene, run_hygiene_audit
from localpilot.runtime.lifecycle import run_restart_check
from localpilot.runtime.memory import SashMemory
from localpilot.runtime.release_smoke import analyze_player_log, inspect_release_bundle, run_release_smoke
from localpilot.runtime.rules import load_project_rules
from tests.mock_servers import MockUnityBridgeServer


def _make_jpg(rgb: tuple[int, int, int], size: tuple[int, int] = (640, 360)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class _AuditFakeBridge:
    def __init__(self, ui_audit_resp: dict[str, Any], snap_els: list[dict[str, Any]], jpg: bytes = b"") -> None:
        self._ui_audit = ui_audit_resp
        self._snap = {"elements": snap_els}
        self._jpg = jpg
        self.last_ui_audit_args: dict[str, Any] = {}

    def ui_audit(self, **kwargs: Any) -> dict[str, Any]:
        self.last_ui_audit_args = dict(kwargs)
        return self._ui_audit

    def ui_snapshot(self) -> dict[str, Any]:
        return self._snap

    def capture(self, **_: Any) -> Any:
        jpg = self._jpg

        class _Cap:
            width = 640
            height = 360
            t = 1.0
            frame = 1

        _Cap.jpeg = jpg  # type: ignore[attr-defined]
        return _Cap()

    def telemetry(self, include_findings: bool = True) -> dict[str, Any]:
        return {"telemetry": {"fps": 60.0, "maxHitchMs": 10.0}, "findings": []}


def test_copy_hygiene_blockers_propagate_to_master_audit_and_new_rules(tmp_path: Path) -> None:
    rules_dir = tmp_path / ".localpilot"
    rules_dir.mkdir(parents=True)
    (rules_dir / "rules.json").write_text(
        json.dumps(
            {
                "version": 1,
                "projectName": "Yudian",
                "bannedTokens": ["自定义违禁词"],
                "bannedRegexes": [
                    {
                        "id": "custom_collision",
                        "pattern": "目标仓库：补给舱",
                        "severity": "blocker",
                        "summary": "Lander collided with pod name",
                    }
                ],
                "allowedProceduralNames": ["GroundRing"],
            }
        ),
        encoding="utf-8",
    )
    rules = load_project_rules(project_dir=tmp_path)
    assert rules["projectName"] == "Yudian"
    assert "GroundRing" in rules["allowedProceduralNames"]

    els = [
        {"name": "LevelTab", "path": "Canvas/Dock/LevelTab", "text": "整平 · 锁", "kind": "button", "visible": True, "active": True},
        {"name": "FlowHud", "path": "Canvas/TopBar/FlowHud", "text": "① 核心舱 → ② 太阳能", "kind": "text", "visible": True, "active": True},
        {"name": "RateLbl", "path": "Canvas/ManagementPanel/RateLbl", "text": "消耗 -0/时", "kind": "text", "visible": True, "active": True},
        {"name": "ManualLbl", "path": "Canvas/ContextScroll/ManualLbl", "text": "当前为手动模式；点击上方切换", "kind": "text", "visible": True, "active": True},
        {"name": "PodLbl", "path": "Canvas/ContextScroll/PodLbl", "text": "目标仓库：补给舱", "kind": "text", "visible": True, "active": True},
    ]
    copy_res = analyze_copy_and_ia_hygiene(els, rules=rules)
    sigs = {v["signature"] for v in copy_res["violations"]}
    assert "copy:locked_tab_suffix:LevelTab" in sigs
    assert "copy:flowchart_hud_prose:FlowHud" in sigs
    assert "copy:negative_zero:RateLbl" in sigs
    assert "copy:control_manual_prose:ManualLbl" in sigs
    assert "copy:project_rule:custom_collision:PodLbl" in sigs

    # Blocker propagation into run_hygiene_audit + proceduralDontSaveMeshCount + detect_progress_stall wiring
    bridge = _AuditFakeBridge(
        ui_audit_resp={
            "outOfBounds": [],
            "textHygiene": [],
            "truncatedText": [],
            "textOverflows": [],
            "textOverlaps": [],
            "overlaps": [],
            "maskedClipped": [],
            "sceneHygiene": {
                "activeOverlayLineCount": 2,
                "proceduralTrimMeshCount": 0,
                "proceduralDontSaveMeshCount": 1,
                "proceduralDontSaveMeshes": [{"name": "WorksiteFence", "material": "WorksiteHazardMat"}],
            },
        },
        snap_els=els,
    )
    audit = run_hygiene_audit(
        bridge,  # type: ignore[arg-type]
        rules=rules,
        progress_samples=[
            {"t": 10.0, "activeJobs": 1, "progressKey": "mining:100%", "blackout": False},
            {"t": 55.0, "activeJobs": 1, "progressKey": "mining:100%", "blackout": False},
        ],
    )
    assert bridge.last_ui_audit_args["allowedProceduralNames"] == ["GroundRing"]
    assert audit["passed"] is False
    b_sigs = {b["signature"] for b in audit["blockers"]}
    assert "copy:locked_tab_suffix:LevelTab" in b_sigs
    assert "copy:negative_zero:RateLbl" in b_sigs
    assert "scene:procedural_dontsave_mesh" in b_sigs
    assert "stall:active_job_no_progress" in b_sigs


def test_sweep_strict_and_input_smoke_fail_on_unresponsive_controls(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    static_jpg = _make_jpg((110, 100, 90))
    open_jpg = _make_jpg((40, 140, 210))
    state = {"build_open": False}

    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "capture":
                raw = open_jpg if state["build_open"] else static_jpg
                return True, {"width": 640, "height": 360, "format": "jpeg", "seq": 1, "bytes": len(raw)}, raw, ""
            if op == "input":
                keys = [str(k).lower() for k in (args.get("keys") or ())]
                if "x" in keys:
                    state["build_open"] = True
                return None  # still record in srv.inputs
            if op == "ui_audit":
                return True, {
                    "outOfBounds": [], "textHygiene": [], "truncatedText": [],
                    "textOverflows": [], "textOverlaps": [], "overlaps": [],
                    "maskedClipped": [], "sceneHygiene": {"activeOverlayLineCount": 0, "proceduralTrimMeshCount": 0, "proceduralDontSaveMeshCount": 0},
                }, b"", ""
            if op == "telemetry" and args.get("includeFindings"):
                return True, {"telemetry": srv.telemetry_data, "findings": []}, b"", ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        bridge_json = tmp_path / "standalone.bridge.json"
        bridge_json.write_text(json.dumps({"tcpPort": srv.tcp_port, "pid": 4321}), encoding="utf-8")
        out_dir = tmp_path / "play_dir"

        # 1) sweep --strict fails when pan & orbit produce static screen
        rc_sweep = cli_main([
            "play", "sweep", "--pattern", "pan", "--step-wait", "0.02", "--strict",
            "--bridge-json", str(bridge_json), "--out", str(out_dir), "--json",
        ])
        assert rc_sweep == 1
        sweep_out = json.loads(capsys.readouterr().out)
        assert sweep_out["ok"] is False
        assert any(b["signature"] == "sweep:camera_unresponsive" for b in sweep_out["blockers"])

        # 2) input-smoke catches dead WASD pan + dead 'b' hotkey while responsive 'x' passes
        rc_smoke = cli_main([
            "play", "input-smoke", "--pan-keys", "w,a,s,d", "--hotkeys", "b,x", "--test-drag", "none",
            "--step-wait", "0.02", "--strict", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--json",
        ])
        assert rc_smoke == 1
        smoke_out = json.loads(capsys.readouterr().out)
        assert smoke_out["passed"] is False
        s_sigs = {b["signature"] for b in smoke_out["blockers"]}
        assert "input_smoke:camera_pan_dead" in s_sigs
        assert "input_smoke:hotkey_unresponsive:b" in s_sigs
        assert "input_smoke:hotkey_unresponsive:x" not in s_sigs

        # 3) play audit inherits sweep/input_smoke blockers from journal.jsonl
        rc_audit = cli_main([
            "play", "audit", "--phase", "day", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--json",
        ])
        assert rc_audit == 1
        audit_out = json.loads(capsys.readouterr().out)
        assert audit_out["passed"] is False
        a_sigs = {b["signature"] for b in audit_out["blockers"]}
        assert "input_smoke:camera_pan_dead" in a_sigs
        assert "sweep:camera_unresponsive" in a_sigs


def test_cold_restart_check_passes_and_catches_save_load_errors(tmp_path: Path) -> None:
    save_dir = tmp_path / "saves"
    save_dir.mkdir(parents=True)
    save_file = save_dir / "slot-1.json"
    save_file.write_text(json.dumps({"Schema": 7, "ScenarioId": "scenario_2033"}), encoding="utf-8")

    # Helper script executed as relaunch_cmd: writes fresh bridge.json with its own PID and exits cleanly after 0.5s
    bridge_json = tmp_path / "bridge.json"
    helper_py = tmp_path / "relaunch_stub.py"

    with MockUnityBridgeServer() as srv:
        ui_mode = {"corrupt": False}

        def custom_dispatch(op: str, args: dict):
            if op == "ui_snapshot":
                if ui_mode["corrupt"]:
                    return True, {
                        "elements": [
                            {"name": "ContinueBtn", "text": "继续任务（暂无存档）", "interactable": False, "visible": True, "active": True},
                            {"name": "Slot1Err", "text": "无法读取：存档损坏、不支持或无法访问", "visible": True, "active": True},
                        ]
                    }, b"", ""
                return True, {
                    "elements": [
                        {"id": "btn_cont", "name": "ContinueBtn", "kind": "button", "text": "继续任务（第2日）", "interactable": True, "visible": True, "active": True},
                    ]
                }, b"", ""
            if op == "ui_act":
                return True, {"summary": "clicked:ContinueBtn"}, b"", ""
            if op == "telemetry" and args.get("includeFindings"):
                return True, {"telemetry": srv.telemetry_data, "findings": []}, b"", ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        helper_py.write_text(
            f"import json, os, time\nfrom pathlib import Path\n"
            f"Path({str(bridge_json)!r}).write_text(json.dumps({{'tcpPort': {srv.tcp_port}, 'pid': os.getpid()}}))\n"
            f"time.sleep(0.5)\n",
            encoding="utf-8",
        )
        relaunch_cmd = [sys.executable, str(helper_py)]

        # 1) Clean cold restart passes
        pass_res = run_restart_check(
            bridge_json_path=bridge_json,
            save_dir=save_dir,
            relaunch_cmd=relaunch_cmd,
            continue_text="继续任务",
            wait_ready_sec=5.0,
        )
        assert pass_res["passed"] is True
        assert pass_res["continueClicked"] is True
        assert pass_res["newPid"] > 0

        # 2) Corrupt save message on relaunched title screen triggers P0 blockers
        ui_mode["corrupt"] = True
        fail_res = run_restart_check(
            bridge_json_path=bridge_json,
            save_dir=save_dir,
            relaunch_cmd=relaunch_cmd,
            continue_text="继续任务",
            wait_ready_sec=5.0,
        )
        assert fail_res["passed"] is False
        f_sigs = {b["signature"] for b in fail_res["blockers"]}
        assert any(s.startswith("restart:forbidden_save_ui:") for s in f_sigs)
        assert "restart:continue_button_disabled" in f_sigs


def test_release_smoke_log_analyzer_and_bundle_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Build mock clean Release .app + dirty Release .app with leaked Bridge DLL
    clean_app = tmp_path / "Clean.app"
    (clean_app / "Contents" / "MacOS").mkdir(parents=True)
    exe = clean_app / "Contents" / "MacOS" / "Clean"
    exe.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(exe, 0o755)
    (clean_app / "Contents" / "Resources" / "Data" / "Managed").mkdir(parents=True)

    clean_bundle = inspect_release_bundle(clean_app)
    assert clean_bundle["ok"] is True
    assert clean_bundle["bridgeDllLeaked"] is False

    dirty_app = tmp_path / "Dirty.app"
    (dirty_app / "Contents" / "MacOS").mkdir(parents=True)
    d_exe = dirty_app / "Contents" / "MacOS" / "Dirty"
    d_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(d_exe, 0o755)
    managed = dirty_app / "Contents" / "Resources" / "Data" / "Managed"
    managed.mkdir(parents=True)
    (managed / "LocalPilot.Bridge.dll").write_bytes(b"MZ")

    dirty_bundle = inspect_release_bundle(dirty_app)
    assert dirty_bundle["ok"] is False
    assert dirty_bundle["bridgeDllLeaked"] is True

    # Log analysis catches stripped shaders, exceptions, font spam, and ConfigHash fallback
    bad_log = tmp_path / "Player.log"
    bad_log.write_text(
        "\n".join([
            "Error: Shader Hidden/Universal Render Pipeline/GaussianDepthOfField is not supported / stripped",
            "NullReferenceException: Object reference not set",
            *["The character with Unicode value \\u2026 was not found in font" for _ in range(7)],
            "[Config] ConfigHash fallback active",
        ]),
        encoding="utf-8",
    )
    log_res = analyze_player_log(bad_log.read_text(encoding="utf-8"))
    assert log_res["passed"] is False
    assert log_res["counts"]["strippedShaders"] == 1
    assert log_res["counts"]["exceptions"] == 1
    assert log_res["counts"]["missingGlyphs"] == 7
    assert any(w["signature"] == "release:font_glyph_spam" for w in log_res["warnings"])
    assert any(w["signature"] == "release:config_hash_fallback" for w in log_res["warnings"])

    # CLI offline log mode returns exit 1 on bad log and exit 0 on clean log
    rc_bad = cli_main(["release-smoke", "--app", str(clean_app), "--inspect-log-only", str(bad_log), "--json"])
    assert rc_bad == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False

    good_log = tmp_path / "CleanPlayer.log"
    good_log.write_text("Initialized player cleanly.\nLoaded scene Player.\n", encoding="utf-8")
    rc_good = cli_main(["release-smoke", "--app", str(clean_app), "--inspect-log-only", str(good_log), "--json"])
    assert rc_good == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_decision_1_action_feedback_pacing_reference_triage_and_usage_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "lp_cache"
    monkeypatch.setenv("AGY_LOCALPILOT_CACHE_DIR", str(cache_dir))

    # 1) Verify real GeminiCloudDecisionEngine writes decision_usage.jsonl via decide()
    class _FakeResp:
        def model_dump(self) -> dict[str, Any]:
            return {
                "usage": {"total_input_tokens": 1234, "total_output_tokens": 0},
                "answers": {"ok": {"type": "noul", "noul": 0.9, "confidence": 0.95}},
            }

    class _FakeClient:
        class decisions:
            @staticmethod
            def create(**_: Any) -> _FakeResp:
                return _FakeResp()

    eng = GeminiCloudDecisionEngine(api_key="dummy", client=_FakeClient())
    eng.decide_multimodal(
        input_blocks=[{"type": "text", "text": "hi"}],
        questions={"ok": {"type": "noul", "instructions": "is ok?"}},
        caller="unit_test",
    )
    ledger_file = cache_dir / "decision_usage.jsonl"
    assert ledger_file.is_file()
    ledger_rec = json.loads(ledger_file.read_text(encoding="utf-8").strip())
    assert ledger_rec["inputTokens"] == 1234
    assert ledger_rec["caller"] == "unit_test"

    # 2) Reference-anchored visual-redlines gate + action-feedback gate + pacing-flow gate
    ref_img = tmp_path / "ref.jpg"
    before_img = tmp_path / "before.jpg"
    after_img = tmp_path / "after.jpg"
    mp4 = tmp_path / "pacing.mp4"
    timeline = tmp_path / "timeline.txt"
    ref_img.write_bytes(_make_jpg((160, 140, 120)))
    before_img.write_bytes(_make_jpg((130, 110, 90)))
    after_img.write_bytes(_make_jpg((20, 20, 20)))
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    timeline.write_text("00:10 clicked mine -> stuck 100%", encoding="utf-8")

    class _FakeGateEngine:
        model_id = "gemini-decision-1"

        def decide_multimodal(self, *, input_blocks: list[dict[str, Any]], questions: dict[str, Any], **_: Any) -> dict[str, Any]:
            qkeys = set(questions.keys())
            ans: dict[str, Any] = {}
            for k, spec in questions.items():
                if spec["type"] == "noul":
                    p = 0.88 if k in ("preview_outcome_contradiction", "prolonged_dead_wait", "deviates_from_reference_style") else 0.05
                    ans[k] = {"type": "noul", "noul": p, "confidence": 0.92}
                else:
                    s = 1.2 if "deviates_from_reference_style" in qkeys or "preview_outcome_contradiction" in qkeys or "prolonged_dead_wait" in qkeys else 2.6
                    ans[k] = {"type": "score", "score": s, "confidence": 0.90, "probabilities": {}}
            return {
                "model": self.model_id,
                "latency_ms": 180.0,
                "usage": {"total_input_tokens": 900, "total_output_tokens": 0},
                "estimated_cost_usd": 0.00009,
                "answers": ans,
            }

    vis_ref = run_visual_gate([after_img], engine=_FakeGateEngine(), reference_paths=[ref_img])
    assert vis_ref["referenceCount"] == 1
    assert vis_ref["decision"] == "escalate_defect_detected"

    fb_res = run_action_feedback_gate(
        before_img, after_img, action_desc="Placed solar at 13m preview", engine=_FakeGateEngine()
    )
    assert fb_res["decision"] == "escalate_defect_detected"
    assert fb_res["contradictionDetected"] is True
    assert "preview_outcome_contradiction" in fb_res["contradictionSummary"]

    pacing_res = run_decision_gate(
        [mp4], preset="pacing-flow", timeline_path=timeline, engine=_FakeGateEngine()
    )
    assert pacing_res["preset"] == "pacing-flow"
    assert pacing_res["decision"] == "escalate_defect_detected"
    assert pacing_res["flaggedDefects"][0]["check"] == "prolonged_dead_wait"

    # 3) Suspicion triage in aesthetic-pack prioritizes flagged mid-run step into Layer T
    play_dir = tmp_path / "play_triage"
    play_dir.mkdir()
    frames = []
    for idx in range(1, 7):
        fp = play_dir / f"step_{idx:03d}_click.jpg"
        fp.write_bytes(_make_jpg((100 + idx * 10, 90, 75)))
        frames.append(fp)
    (play_dir / "journal.jsonl").write_text(
        "\n".join(
            json.dumps({"kind": "step", "step": i, "action": "click", "detail": "", "frame_path": str(fp)})
            for i, fp in enumerate(frames, start=1)
        ) + "\n",
        encoding="utf-8",
    )
    gate_dir = play_dir / "gate_visual"
    gate_dir.mkdir()
    (gate_dir / "decision_gate_report.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "framePath": str(frames[3].resolve()),
                        "decision": "escalate_defect_detected",
                        "uiVisualQualityScore": 1.1,
                        "flaggedDefects": [{"check": "web_dashboard_table_slop", "probability": 0.91, "confidence": 0.93}],
                        "uncertainChecks": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pack = build_aesthetic_pack(play_dir, max_frames=8, classifier="heuristic", triage="auto")
    manifest = json.loads(Path(pack["manifestPath"]).read_text(encoding="utf-8"))
    triage_frames = [f for f in manifest["frames"] if f["layer"] == "triage_suspects"]
    assert len(triage_frames) == 1
    assert triage_frames[0]["step"] == 4
    assert "Layer T" in Path(pack["rubricPromptPath"]).read_text(encoding="utf-8")


def test_sash_memory_exploratory_fields_roundtrip(tmp_path: Path) -> None:
    mem_path = tmp_path / "memory.json"
    mem = SashMemory()
    mem.record_step(
        "click",
        detail="@500,500(left)",
        t=12.0,
        changed_pct=15.0,
        expectation="Solar should auto-connect within 12m line",
        contradiction="13m preview dashed line shown but built inspector says disconnected",
        idle_wait_sec=22.0,
    )
    mem.reflect(
        summary="13m solar disconnected + mine stalled at 100%",
        phase="mid_sol2",
        contradictions=["Solar 13m false connection"],
        idle_wait_sec=35.0,
        boredom_note="Excess 12 rovers remove logistics urgency",
    )
    mem.save(mem_path)
    loaded = SashMemory.load(mem_path)
    assert len(loaded.contradictions) == 2
    assert loaded.total_idle_wait_sec == pytest.approx(57.0)
    assert loaded.episodes[0].boredom_note == "Excess 12 rovers remove logistics urgency"
    brief = loaded.brief()
    assert len(json.dumps(brief, ensure_ascii=False)) < 2000
    assert "contradictions" in brief
    assert brief["totalIdleWaitSec"] == pytest.approx(57.0)
