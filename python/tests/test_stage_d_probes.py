"""Unit tests for Stage D1 deterministic probes: maskedClipped, sceneHygiene, copy & IA hygiene."""

from __future__ import annotations

from localpilot.runtime.hygiene import analyze_copy_and_ia_hygiene, run_hygiene_audit


def test_copy_hygiene_catches_phrase_repetition_placeholder_and_banned_jargon():
    elements = [
        {"name": "SurveyDesc", "path": "Canvas/ContextScroll/Content/SurveyDesc", "text": "派遣望山勘探车扫描即可回收"},
        {"name": "SurveyStatus", "path": "Canvas/ContextScroll/Content/SurveyStatus", "text": "需派遣望山勘探车完成扫描"},
        {"name": "SurveyBtn", "path": "Canvas/ContextScroll/Content/SurveyBtn", "text": "派遣望山勘探车回收"},
        {"name": "PlacementEtaLine2", "path": "Canvas/Overlay/PlacementEta/PlacementEtaLine2", "text": "最近供料：着陆器 15m · 供电距离：--"},
        {"name": "BlueprintMeta_solar", "path": "Canvas/BuildShelf/BlueprintMeta_solar", "text": "地球 2/2 · 4.0h"},
        {"name": "MineProductsHeading", "path": "Canvas/ContextScroll/Content/MineProductsHeading", "text": "单批加工产出"},
    ]
    res = analyze_copy_and_ia_hygiene(elements)
    sigs = {v["signature"] for v in res["violations"]}
    assert any(s.startswith("copy:phrase_repetition:ContextScroll:") for s in sigs)
    assert "copy:unresolved_placeholder:PlacementEtaLine2" in sigs
    assert "copy:banned_jargon:BlueprintMeta_solar:地球 2/2" in sigs
    assert "copy:banned_jargon:MineProductsHeading:单批加工产出" in sigs


def test_copy_hygiene_passes_clean_stage_b_ui():
    elements = [
        {"name": "SurveyDesc", "path": "Canvas/ContextScroll/Content/SurveyDesc", "text": "轨道着陆阶段散落的精密物资舱，需勘探车近场解码开启。"},
        {"name": "SurveyBtn", "path": "Canvas/ContextScroll/Content/SurveyBtn", "text": "派望山前往回收"},
        {"name": "PlacementEtaLine2", "path": "Canvas/Overlay/PlacementEta/PlacementEtaLine2", "text": "供料 15m · 工期 4.9h（含整平）"},
        {"name": "BlueprintMeta_solar", "path": "Canvas/BuildShelf/BlueprintMeta_solar", "text": "剩 2 套 · 4.0h"},
        {"name": "MineProductsHeading", "path": "Canvas/ContextScroll/Content/MineProductsHeading", "text": "单趟采掘"},
    ]
    res = analyze_copy_and_ia_hygiene(elements)
    assert res["violations"] == []


class _FakeBridge:
    def __init__(self, ui_audit_resp, snap_els):
        self._ui_audit = ui_audit_resp
        self._snap = {"elements": snap_els}

    def ui_audit(self, forbiddenTokens=None):
        return self._ui_audit

    def ui_snapshot(self):
        return self._snap

    def capture(self, **kwargs):
        class _Cap:
            jpeg = b""
        return _Cap()

    def telemetry(self, include_findings=True):
        return {"telemetry": {"fps": 60.0, "maxHitchMs": 12.0}, "findings": []}


def test_master_audit_blocks_masked_clipped_and_procedural_trim_mesh():
    bridge = _FakeBridge(
        ui_audit_resp={
            "outOfBounds": [],
            "textHygiene": [],
            "truncatedText": [],
            "textOverflows": [],
            "textOverlaps": [],
            "overlaps": [],
            "maskedClipped": [
                {"name": "PlanPowerEchoLabel", "path": "Canvas/ContextScroll/PlanPowerEchoLabel", "text": "超出供电圈...", "clipBottomPx": 14.5, "clipRightPx": 0.0}
            ],
            "sceneHygiene": {"activeOverlayLineCount": 22, "proceduralTrimMeshCount": 3},
        },
        snap_els=[],
    )
    res = run_hygiene_audit(bridge)
    blocker_sigs = {b["signature"] for b in res["blockers"]}
    warn_sigs = {w["signature"] for w in res["warnings"]}
    assert not res["passed"]
    assert "ui_masked_clip:PlanPowerEchoLabel" in blocker_sigs
    assert "scene:procedural_trim_mesh" in blocker_sigs
    assert "scene:ground_ring_clutter" in warn_sigs
