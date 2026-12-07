"""Red-Green gate tests proving upgraded agy-localpilot catches all 5 v0.1.3 UI/UX defects."""

from __future__ import annotations

from localpilot.runtime.hygiene import analyze_copy_and_ia_hygiene


def test_v013_mine_card_triggers_blockers_and_warning() -> None:
    v013_mine = [
        {"name": "MineProductsHeading", "path": "Canvas/ContextScroll/MineProductsHeading", "text": "单趟开采原矿", "kind": "text", "visible": True, "active": True},
        {"name": "MineChainLabel", "path": "Canvas/ContextScroll/MineChainLabel", "text": "原矿 → 入仓暂存 → 提纯厂冶炼（铁锭）", "kind": "text", "visible": True, "active": True},
        {"name": "MinePrereqLabel", "path": "Canvas/ContextScroll/MinePrereqLabel", "text": "需先建好通电的提纯厂", "kind": "text", "visible": True, "active": True},
    ]
    res = analyze_copy_and_ia_hygiene(v013_mine)
    sigs = {v["signature"] for v in res["violations"]}
    blockers = [v for v in res["violations"] if v["severity"] == "blocker"]
    assert len(blockers) >= 2
    assert any("单趟开采原矿" in s for s in sigs)
    assert any("入仓暂存" in s for s in sigs)
    assert "ui_ia:warning_without_action:ContextScroll" in sigs


def test_v013_materials_modal_triggers_blockers() -> None:
    v013_materials = [
        {"name": "EarthKitPoolHeading", "path": "Canvas/ManagementPanel/ManagementBody/EarthKitPoolHeading", "text": "地球预制套件池（限量 · 耗尽需等轨道空投）", "kind": "text", "visible": True, "active": True},
        {"name": "MaterialSummaryHint", "path": "Canvas/ManagementPanel/ManagementBody/MaterialSummaryHint", "text": "库存现货与顶栏一致；建设可用量另按工程资格计算。保存计划不占用库存。", "kind": "text", "visible": True, "active": True},
    ]
    res = analyze_copy_and_ia_hygiene(v013_materials)
    blockers = [v for v in res["violations"] if v["severity"] == "blocker"]
    sigs = {v["signature"] for v in blockers}
    assert any("地球预制套件池" in s for s in sigs)
    assert any("工程资格" in s for s in sigs)
    assert "copy:title_parentheses:EarthKitPoolHeading" in sigs
    assert "copy:label_semicolon:MaterialSummaryHint" in sigs


def test_v013_tasks_modal_dead_plans_and_internal_log_triggers_blockers() -> None:
    v013_tasks = [
        {"name": "WorkInfo_goal-1", "path": "Canvas/ManagementPanel/ManagementBody/WorkInfo_goal-1", "text": "继续原工程，施工站路线已恢复；已付工时与物料保留", "kind": "text", "visible": True, "active": True},
        {"name": "NextPlansHeading", "path": "Canvas/ManagementPanel/ManagementBody/NextPlansHeading", "text": "建设计划（保存后不自动开工；开始时重新检查）", "kind": "text", "visible": True, "active": True},
        {"name": "PlansCountLabel", "path": "Canvas/ManagementPanel/ManagementBody/PlansCountLabel", "text": "已保存 0/8 份计划", "kind": "text", "visible": True, "active": True},
        {"name": "ManagementReturnButton", "path": "Canvas/ManagementPanel/ManagementFooter/ManagementReturnButton", "text": "返回局内", "kind": "button", "visible": True, "active": True, "interactable": True},
    ]
    res = analyze_copy_and_ia_hygiene(v013_tasks)
    sigs = {v["signature"] for v in res["violations"] if v["severity"] == "blocker"}
    assert any("已付工时与物料保留" in s for s in sigs)
    assert "ui_ia:dead_zero_feature:PlansCountLabel" in sigs
    assert any("返回局内" in s for s in sigs)


def test_v013_research_modal_void_footer_and_caption_triggers_blockers() -> None:
    v013_research = [
        {"name": "FirmwareCaption", "path": "Canvas/ManagementPanel/ManagementBody/FirmwareCaption", "text": "固件研发（耗余电 · 免矿石）", "kind": "text", "visible": True, "active": True},
        {"name": "ManagementFooter", "path": "Canvas/ManagementPanel/ManagementFooter", "text": "", "kind": "panel", "visible": True, "active": True, "containerHeightPx": 112.0, "childrenHeightPx": 32.0},
    ]
    res = analyze_copy_and_ia_hygiene(v013_research)
    sigs = {v["signature"] for v in res["violations"] if v["severity"] == "blocker"}
    assert "copy:title_parentheses:FirmwareCaption" in sigs
    assert any("免矿石" in s for s in sigs)
    assert "ui_layout:dead_void_ratio:ManagementFooter" in sigs


def test_clean_p0_snapshots_pass_zero_blockers() -> None:
    clean_p0 = [
        {"name": "MineProductsHeading", "path": "Canvas/ContextScroll/MineProductsHeading", "text": "单趟采掘", "kind": "text", "visible": True, "active": True, "fontBold": False},
        {"name": "MinePrereqLabel", "path": "Canvas/ContextScroll/MinePrereqLabel", "text": "缺少提纯厂，原矿暂无法冶炼", "kind": "text", "visible": True, "active": True, "fontBold": False},
        {"name": "MinePlaceProcessorButton", "path": "Canvas/ContextScroll/MinePlaceProcessorButton", "text": "放置提纯厂", "kind": "button", "visible": True, "active": True, "interactable": True, "fontBold": True},
        {"name": "FirmwareCaption", "path": "Canvas/ManagementPanel/ManagementBody/FirmwareCaption", "text": "余电研发", "kind": "text", "visible": True, "active": True, "fontBold": True},
        {"name": "FirmwareSubCaption", "path": "Canvas/ManagementPanel/ManagementBody/FirmwareSubCaption", "text": "研发功耗 2.0 kW · 当前电网余电 +3.4 kW", "kind": "text", "visible": True, "active": True, "fontBold": False},
    ]
    res = analyze_copy_and_ia_hygiene(clean_p0)
    assert res["violations"] == []
