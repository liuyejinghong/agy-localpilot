"""Three-layer aesthetic review capture pack bundler (`agy-localpilot play aesthetic-pack`).

Collects clean (non-grid) screenshots from a playtest directory plus optional isolated 2x2 asset
turntables, resizes them to a token-efficient width, writes `manifest.json`
(`localpilot.aesthetic_pack.v1`), and generates a self-contained `rubric_prompt.md` ready for a
blind multimodal aesthetic critic (e.g. Claude Opus 5.5 Medium).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

from .media_utils import (
    IMAGE_EXTS as _IMAGE_EXTS,
    frame_mean_luma as _frame_mean_luma,
    is_clean_image as _is_clean_image,
    load_journal_steps as _load_journal_steps,
    slug as _slug,
)

AESTHETIC_PACK_SCHEMA = "localpilot.aesthetic_pack.v1"

_STEP_NUM_RE = re.compile(r"step_(\d+)_", re.IGNORECASE)


def _extract_step_num(path: Path) -> int | None:
    m = _STEP_NUM_RE.search(path.name)
    return int(m.group(1)) if m else None


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _resolve_clean_frame(raw_path: str | None, play_dir: Path) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = play_dir / p
    if p.stem.lower().endswith("_grid"):
        alt = p.with_name(p.name.replace("_grid.", "."))
        if _is_clean_image(alt):
            return alt.resolve()
        return None
    if _is_clean_image(p):
        return p.resolve()
    local = play_dir / p.name
    if _is_clean_image(local):
        return local.resolve()
    return None


def _matches_lighting_slot(hay: str, kw: str, frame_path: Path) -> bool:
    hay_l = (hay or "").lower()
    if kw == "storm":
        if any(ex in hay_l for ex in ("poststorm", "post_storm", "post-storm", "after_storm", "dustyday", "clear")):
            return False
        return "storm" in hay_l or "duststorm" in hay_l
    if kw == "night":
        if "night" not in hay_l and "dark" not in hay_l:
            return False
        luma = _frame_mean_luma(frame_path)
        if luma is not None and luma > 85.0:
            return False
        return True
    if kw == "day":
        if "night" in hay_l:
            return False
        if "storm" in hay_l and not any(ok in hay_l for ok in ("poststorm", "post_storm", "dustyday", "clear")):
            return False
        if not any(tok in hay_l for tok in ("day", "noon", "clear", "sun", "poststorm", "dustyday")):
            return False
        luma = _frame_mean_luma(frame_path)
        if luma is not None and luma < 32.0:
            return False
        return True
    if kw == "dusk":
        return any(tok in hay_l for tok in ("dusk", "sunset", "dawn"))
    return kw in hay_l


def _pack_image(src: Path, dest: Path, *, max_width: int, quality: int) -> tuple[int, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        with Image.open(src) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if max_width > 0 and w > max_width:
                new_h = max(1, int(round(h * (max_width / float(w)))))
                rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
                w, h = rgb.size
            rgb.save(dest, format="JPEG", quality=max(50, min(98, int(quality))))
            return w, h
    except Exception:
        shutil.copy2(src, dest)
        return 0, 0


def _read_style_bible_excerpt(style_bible_path: Path | None, max_chars: int = 1800) -> str:
    if style_bible_path is None or not style_bible_path.is_file():
        return ""
    try:
        text = style_bible_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit("\n", 1)[0].strip()
    return cut + "\n...(style bible excerpt truncated)"


def _stage_guardrail(stage: str) -> str:
    st = (stage or "p0").strip().lower()
    if st in ("p0", "p1"):
        return (
            f"当前版本阶段为 **{st.upper()}**（核心玩法与可读性验证期）："
            "重点把关 UI/UX 信息层级、航天工业风一致性、昼夜与沙尘暴可读性、已有建筑/载具轮廓与材质回归；"
            "若项目规划将大尺度分块地表/天空盒重构排在 P2，则**不要**因尚未开始的 P2 地形重构而判 P0 阻断，"
            "请将远景/大地形系统性升级归类为 `P2 / Effort L`，将当前可快速修复的接缝穿帮、遮挡、排版挤压与对比度问题按实定级。"
        )
    if st == "p2":
        return (
            "当前版本阶段为 **P2**（核心视觉与环境美术升级期）："
            "严格审查地表四层地质层次、接缝/Z-fighting、蓝色日落与星夜光影、三层纵深沙尘暴、资产底部融合与整体商用美术统一性。"
        )
    return (
        "当前版本阶段为 **RELEASE**（对外发版/商店页验收期）："
        "按 Steam 玩家首印象标准零容忍审查全部四维质量，任何影响理解、观感割裂或明显穿帮的缺陷均应记为 P0/P1。"
    )


def _render_rubric_prompt(
    *,
    stage: str,
    frames: Sequence[dict[str, Any]],
    style_bible_path: Path | None,
    style_excerpt: str,
    audit_summary: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# 盲审审美评估任务书（Aesthetic Gate Rubric）",
        "",
        "你是一名严格、客观的独立游戏艺术总监兼首席 UI/UX 评审员。请**仅依据下方三层截图包与风格锚点**进行盲审（严禁脑补代码实现，严禁客套夸奖）。",
        "",
        "## 1. 阶段边界（Stage Scope Guardrail）",
        _stage_guardrail(stage),
        "",
    ]

    if style_excerpt:
        lines.extend(
            [
                f"## 2. 项目风格圣经锚点（来源：`{style_bible_path}`）",
                "```markdown",
                style_excerpt,
                "```",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## 2. 项目风格锚点",
                "未指定外部风格圣经，请按硬科幻航天工业策略游戏商用标准独立评估。",
                "",
            ]
        )

    if audit_summary:
        lines.extend(
            [
                "## 3. 确定性门禁背景（供去重，不必重复报已检出红线）",
                f"- `auditPassed`: {audit_summary.get('passed')} | `blockers`: {audit_summary.get('blockerCount')} | `warnings`: {audit_summary.get('warningCount')}",
                "",
            ]
        )

    has_action_clips = any(f.get("layer") == "action_clips" for f in frames)
    has_secondary_menus = any(f.get("layer") == "secondary_menus" for f in frames)
    layer_count_label = "五层" if (has_action_clips and has_secondary_menus) else ("四层" if (has_action_clips or has_secondary_menus) else "三层")
    lines.append(f"## 4. {layer_count_label}待审截图清单（请逐图核查，严禁参考历史轮次分数）")
    layer_titles = [
        ("asset_2x2", "Layer A — 单体资产 2×2 隔离转盘（造型轮廓 / 比例 / PBR 材质 / 接缝穿模）"),
        ("terrain_lighting", "Layer B — 地形、光影与多角度扫拍（地表层次 / 昼夜与沙尘暴氛围 / 接缝与对比度）"),
        ("ui_ux", "Layer C — 主界面 HUD 与交互态（信息层级 / 留白对齐 / 航天工业质感 / 模糊后层级可读性）"),
        ("action_clips", "Layer D — 动态物理因果与过程连贯性（Action-Clip 全景时序分镜 + 近景 ROI 特写）"),
        ("secondary_menus", "Layer E — 次级菜单与实体检视卡（底栏 / 物资 / 工程与车队 / 研究 / 矿点与工厂检视）"),
        ("triage_suspects", "Layer T — Decision 1 高嫌疑 / 低置信度优先争议帧（定向复核）"),
        ("explicit", "附加指定截图"),
    ]
    for layer_key, title in layer_titles:
        layer_items = [f for f in frames if f.get("layer") == layer_key]
        if not layer_items:
            continue
        lines.append(f"### {title}")
        for f in layer_items:
            dims = f"{f['width']}x{f['height']}" if f.get("width") else "orig"
            lines.append(
                f"- **[#{f['index']:02d} {f['slot']}]** `{f['packedPath']}` "
                f"({dims}; {f.get('caption', '')})"
            )
        lines.append("")

    if has_action_clips:
        lines.extend(
            [
                "### 动态物理因果判定标准（Layer D 强制遵循，防误报与防和稀泥）",
                "- `VERIFIED_CAUSAL_BREAK`（P0/P1）：仅当分镜时间戳 `[t=+Xs -> t=+Ys]` 正面呈现物理因果断裂（如无施工载具/工具接触即凭空生成或推进进度、相邻帧瞬间跳变完工、车辆瞬移/悬空/穿模、HUD 状态与 3D 画面矛盾）时判出。",
                "- `ACCEPTABLE_GENRE_ABSTRACTION`（不阻断/P2）：合理的策略可读性辅助（选中圈、预选虚影、`3x/6x` 变速）。",
                "- `INSUFFICIENT_VISUAL_EVIDENCE`：采样间隔（`maxGap`）、遮挡或片段截断导致无法判定因果时明确声明，严禁脑补未拍到的缺陷。",
                "",
            ]
        )

    dim_count_label = "六维" if has_action_clips else "五维"
    dim_rows = [
        "| UI/UX 信息层级与质感（含模糊层级检验） | A/B/C/D | ... |",
        "| 品类 UX、玩家心智与可操作性（逐页考核） | A/B/C/D | ... |",
        "| 资产造型与材质表现 | A/B/C/D | ... |",
        "| 地形与光影氛围 | A/B/C/D | ... |",
        "| 整体风格统一性 | A/B/C/D | ... |",
    ]
    if has_action_clips:
        dim_rows.append("| 物理因果与题材可信度 | A/B/C/D | ... |")

    lines.extend(
        [
            "### 任务式盲审校验（必答，答不出具体点击目标即判 FAIL）",
            "- 矿点/生产帧：这座矿现在为什么不产或产去哪？玩家下一步应该点哪个按钮？",
            "- 次级管理帧：当前是否有死功能、内部事务日志、免责声明或无操作出口的警告条？",
            "- 科技/研究帧：能否一眼看出前置关系、解锁能力与当前余电是否支撑？",
            "- 视觉层级检验：把文字模糊后，主操作按钮与次级说明的层级是否依然清晰（无加粗泛滥/色义冲突）？",
            "",
            "## 5. 强制输出格式（严格遵守，最多 8 条问题）",
            "",
            f"### A. {dim_count_label}评级表（A / B / C / D；逐界面考核，禁止用平均分掩盖次级页 C/D）",
            "| 维度 | 评级 | 一句话依据（引用具体帧号） |",
            "| :--- | :---: | :--- |",
            *dim_rows,
            "",
            "### B. 优先级问题清单（按影响从高到低排序，最多 8 条）",
            "| # | 严重度 | 改造成本 | 帧号 | 画面位置 | 问题描述与可执行修改建议 |",
            "| :-: | :---: | :---: | :-: | :--- | :--- |",
            "| 1 | P0/P1/P2 | S/M/L | #01 | 顶栏左侧 | ... |",
            "",
            "### C. 门禁结论（Exit Gate）",
            f"- 放行条件：**0 条审美/UX P0、全部必选次级页无缺漏、且{dim_count_label}评级均 >= B**。",
            "- 请在末尾明确输出：`EXIT_GATE: PASS` 或 `EXIT_GATE: FAIL`（附 1 句核心原因）。",
            "",
        ]
    )
    return "\n".join(lines)


def build_aesthetic_pack(
    play_dir: Path | str,
    *,
    dest_dir: Path | str | None = None,
    style_bible_path: Path | str | None = None,
    stage: str = "p0",
    asset_frames: Sequence[str | Path] | None = None,
    extra_frames: Sequence[str | Path] | None = None,
    max_frames: int = 10,
    max_width: int = 1600,
    quality: int = 88,
    classifier: str = "auto",
    classifier_resolution: str = "low",
    decision_engine: Any | None = None,
    triage: str = "auto",
    gate_report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Bundle a 3-layer clean screenshot pack + manifest.json + rubric_prompt.md offline."""
    src_dir = Path(play_dir).expanduser().resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Play directory not found: {src_dir}")

    out_dir = Path(dest_dir).expanduser().resolve() if dest_dir else (src_dir / "aesthetic_pack")
    out_dir.mkdir(parents=True, exist_ok=True)

    style_path = Path(style_bible_path).expanduser().resolve() if style_bible_path else None
    max_n = max(1, int(max_frames))

    steps = _load_journal_steps(src_dir)
    memory = _load_json_safe(src_dir / "memory.json")
    episodes = memory.get("episodes") if isinstance(memory.get("episodes"), list) else []

    # Map step_number -> episode phase label
    step_phase_map: dict[int, str] = {}
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        ph = str(ep.get("phase") or "").strip()
        if not ph:
            continue
        s_start = int(ep.get("step_start") or 0)
        s_end = int(ep.get("step_end") or s_start)
        for st_n in range(s_start, s_end + 1):
            step_phase_map[st_n] = ph

    # Load latest audit json if present
    audit_files = sorted(
        (p for p in src_dir.glob("audit*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    audit_data = _load_json_safe(audit_files[0]) if audit_files else {}
    audit_summary = (
        {
            "file": str(audit_files[0]),
            "passed": audit_data.get("passed"),
            "blockerCount": audit_data.get("blockerCount"),
            "warningCount": audit_data.get("warningCount"),
        }
        if audit_data
        else {}
    )

    selected: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    def _add(
        path: Path | None,
        *,
        layer: str,
        slot: str,
        step: int | None = None,
        phase: str = "",
        caption: str = "",
        visual: dict[str, Any] | None = None,
    ) -> bool:
        if path is None or len(selected) >= max_n:
            return False
        resolved = path.resolve()
        if not _is_clean_image(resolved) or resolved in seen_paths:
            return False
        seen_paths.add(resolved)
        entry: dict[str, Any] = {
            "layer": layer,
            "slot": _slug(slot),
            "sourcePath": str(resolved),
            "step": step,
            "phase": phase,
            "caption": caption or resolved.name,
        }
        if visual:
            entry["visualClass"] = visual
        selected.append(entry)
        return True

    # 1. Layer A: Isolated 2x2 asset turntables
    for raw in asset_frames or ():
        p = Path(raw).expanduser()
        _add(p, layer="asset_2x2", slot=p.stem, caption=f"isolated asset: {p.name}")
    assets_subdir = src_dir / "assets"
    if assets_subdir.is_dir():
        for p in sorted(assets_subdir.iterdir()):
            if _is_clean_image(p):
                _add(p, layer="asset_2x2", slot=p.stem, caption=f"asset turntable: {p.name}")

    # 2. Explicit caller-provided frames
    for raw in extra_frames or ():
        p = Path(raw).expanduser()
        _add(p, layer="explicit", slot=p.stem, caption=f"explicit frame: {p.name}")

    # 3. Layer B (part 1): Multi-angle sweep contact sheet (highest priority for 3D seams/Z-fighting)
    sweep_sheets = sorted(
        (p for p in src_dir.glob("*sweep*_sheet.*") if _is_clean_image(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if sweep_sheets:
        _add(
            sweep_sheets[0],
            layer="terrain_lighting",
            slot="sweep_contact_sheet",
            step=_extract_step_num(sweep_sheets[0]),
            phase="sweep",
            caption="multi-angle camera sweep contact sheet",
        )

    # 3b. Layer D: Temporal action-clip filmstrips + close-up ROI storyboards (neutral blind labels)
    clip_filmstrips = sorted(
        (p for p in src_dir.glob("clip_*_filmstrip.*") if _is_clean_image(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    clip_pairs_added = 0
    for fs_path in clip_filmstrips:
        if clip_pairs_added >= 2 or len(selected) >= max_n:
            break
        clip_idx = clip_pairs_added + 1
        added_full = _add(
            fs_path,
            layer="action_clips",
            slot=f"action_clip_{clip_idx:02d}_full",
            step=_extract_step_num(fs_path),
            phase="action_clip",
            caption=f"action clip #{clip_idx} (full-frame chronological sequence)",
        )
        roi_candidate = fs_path.with_name(fs_path.name.replace("_filmstrip.", "_roi."))
        added_roi = False
        if _is_clean_image(roi_candidate) and len(selected) < max_n:
            added_roi = _add(
                roi_candidate,
                layer="action_clips",
                slot=f"action_clip_{clip_idx:02d}_roi",
                step=_extract_step_num(roi_candidate),
                phase="action_clip",
                caption=f"action clip #{clip_idx} (close-up ROI sequence)",
            )
        if added_full or added_roi:
            clip_pairs_added += 1

    # Index clean step frames from journal (or directory fallback)
    step_records: list[dict[str, Any]] = []
    if steps:
        for st in steps:
            fp = _resolve_clean_frame(st.get("frame_path"), src_dir)
            if fp is None:
                continue
            s_num = int(st.get("step") or 0) or _extract_step_num(fp) or 0
            step_records.append(
                {
                    "path": fp,
                    "step": s_num,
                    "action": str(st.get("action") or ""),
                    "detail": str(st.get("detail") or ""),
                    "phase": step_phase_map.get(s_num, ""),
                    "reasons": st.get("reflectionReasons") or [],
                }
            )
    else:
        for p in sorted(src_dir.glob("step_*.*")):
            if not _is_clean_image(p) or "_sheet" in p.stem.lower():
                continue
            s_num = _extract_step_num(p) or 0
            step_records.append(
                {
                    "path": p.resolve(),
                    "step": s_num,
                    "action": "",
                    "detail": "",
                    "phase": step_phase_map.get(s_num, ""),
                    "reasons": [],
                }
            )

    # Optional Gemini Decision 1 visual slot classification (auto by default; falls back cleanly if no API key)
    classifier_mode = (classifier or "auto").strip().lower()
    classifier_meta: dict[str, Any] = {
        "mode": classifier_mode,
        "usedDecision1": False,
        "classifiedCount": 0,
        "errorCount": 0,
        "totalInputTokens": 0,
        "estimatedCostUsd": 0.0,
    }
    if classifier_mode == "auto" and decision_engine is None and not (
        os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    ):
        classifier_meta["fallbackReason"] = "GOOGLE_API_KEY / GEMINI_API_KEY not set"
    elif classifier_mode in ("decision1", "auto") and step_records:
        try:
            from .decision_gate import classify_aesthetic_frames

            cls_res = classify_aesthetic_frames(
                step_records,
                engine=decision_engine,
                resolution=classifier_resolution,
            )
            by_path = cls_res.get("byPath") or {}
            cls_errors = cls_res.get("errors") or []
            if not by_path and cls_errors:
                first_err = str(cls_errors[0].get("error") or "Decision 1 frame classification failed")
                if classifier_mode == "decision1":
                    raise RuntimeError(first_err)
                classifier_meta["fallbackReason"] = first_err
            for rec in step_records:
                v = by_path.get(str(rec["path"]))
                if v:
                    rec["visual"] = v
            classifier_meta.update(
                {
                    "usedDecision1": bool(by_path),
                    "model": cls_res.get("model", "gemini-decision-1"),
                    "resolution": cls_res.get("resolution", classifier_resolution),
                    "classifiedCount": int(cls_res.get("classifiedCount", 0)),
                    "errorCount": int(cls_res.get("errorCount", 0)),
                    "totalInputTokens": int(cls_res.get("totalInputTokens", 0)),
                    "estimatedCostUsd": float(cls_res.get("estimatedCostUsd", 0.0)),
                }
            )
        except Exception as exc:
            if classifier_mode == "decision1":
                raise
            classifier_meta["fallbackReason"] = str(exc)

    def _visual_role(rec: dict[str, Any], min_conf: float = 0.65) -> str:
        vis = rec.get("visual")
        if isinstance(vis, dict) and float(vis.get("sceneRoleConfidence", 0.0)) >= min_conf:
            return str(vis.get("sceneRole") or "")
        return ""

    def _visual_lighting(rec: dict[str, Any], min_conf: float = 0.65) -> str:
        vis = rec.get("visual")
        if isinstance(vis, dict) and float(vis.get("lightingConfidence", 0.0)) >= min_conf:
            return str(vis.get("lighting") or "")
        return ""

    def _visual_settled(rec: dict[str, Any], min_prob: float = 0.60) -> bool:
        vis = rec.get("visual")
        if not isinstance(vis, dict):
            return True
        return float(vis.get("settledProb", 1.0)) >= min_prob

    # 4. Layer C: Cold-read UI/UX key milestones (title -> opening HUD -> build/placement -> inspector)
    if step_records:
        title_rec = next(
            (r for r in step_records if _visual_role(r) == "title_screen" and _visual_settled(r)),
            step_records[0],
        )
        _add(
            title_rec["path"],
            layer="ui_ux",
            slot="title_or_entry",
            step=title_rec["step"],
            phase=title_rec["phase"],
            caption=f"step {title_rec['step']} ({title_rec['action'] or 'initial'})",
            visual=title_rec.get("visual"),
        )

        def _is_exit_or_menu_step(rec: dict[str, Any]) -> bool:
            vrole = _visual_role(rec)
            if vrole == "pause_or_system_modal":
                return True
            if vrole in (
                "gameplay_hud",
                "build_or_placement",
                "mgmt_materials",
                "mgmt_works",
                "mgmt_research",
                "entity_inspector",
            ):
                return False
            act = (rec.get("action") or "").strip().lower()
            det = (rec.get("detail") or "").strip().lower()
            ph = (rec.get("phase") or "").strip().lower()
            if act == "key" and ("escape" in det or "esc" in det):
                return True
            if any(tok in ph for tok in ("management", "inventory", "materials", "works", "research", "fleet", "base")):
                return False
            if any(tok in ph for tok in ("pause", "title", "quit", "exit")):
                return True
            return False

        # First gameplay step (preferring visual gameplay_hud, then opening/sol1/hud or first non-pause/non-escape step)
        non_title_records = [r for r in step_records if r["path"] not in seen_paths]
        opening = next(
            (
                r
                for r in non_title_records
                if _visual_role(r) == "gameplay_hud" and _visual_settled(r)
            ),
            None,
        ) or next(
            (
                r
                for r in non_title_records
                if not _is_exit_or_menu_step(r)
                and any(tok in (r.get("phase") or "").lower() for tok in ("opening", "sol1", "hud"))
            ),
            None,
        ) or next(
            (
                r
                for r in non_title_records
                if not _is_exit_or_menu_step(r) and "phase_shift" in (r.get("reasons") or [])
            ),
            None,
        ) or next(
            (r for r in non_title_records if not _is_exit_or_menu_step(r)),
            non_title_records[0] if non_title_records else None,
        )
        if opening:
            _add(
                opening["path"],
                layer="ui_ux",
                slot="opening_hud",
                step=opening["step"],
                phase=opening["phase"],
                caption=f"step {opening['step']} ({opening['phase'] or opening['action']})",
                visual=opening.get("visual"),
            )

        # Build / placement / breaker / inspector interaction frames (prefer latest settled non-escape step per phase)
        ui_keywords = (
            "build",
            "place",
            "solar",
            "breaker",
            "inspect",
            "hover",
            "inventory",
            "management",
            "research",
            "firmware",
            "work",
            "fleet",
            "mine",
            "warehouse",
            "factory",
            "dock",
            "materials",
            "base",
        )
        ui_picks = 0
        seen_ui_phases: set[str] = set()
        ui_candidates = [r for r in step_records[1:] if not _is_exit_or_menu_step(r)]
        # Group by phase in first-seen chronological order, but within each phase pick the latest settled
        # non-escape interactive frame so e.g. BuildMode_Solar_Valid captures the final green valid state.
        phase_first_step: dict[str, int] = {}
        for r in ui_candidates:
            pk = (r["phase"] or "").strip().lower()
            if pk and pk not in phase_first_step:
                phase_first_step[pk] = r["step"]
        ui_candidates.sort(
            key=lambda r: (
                phase_first_step.get((r["phase"] or "").strip().lower(), r["step"]),
                0 if (r.get("action") or "").lower() in ("hover", "click", "key") else 1,
                -r["step"],
            )
        )

        # Layer E: Secondary menus & core entity inspector coverage slots
        required_secondary_slots = (
            ("mgmt_materials", "mgmt_materials", ("materials", "inventory", "mgmt_materials")),
            ("mgmt_works", "mgmt_works", ("works", "fleet", "mgmt_works")),
            ("mgmt_research", "mgmt_research", ("research", "firmware", "mgmt_research")),
            ("inspector_mine", "entity_inspector", ("mine", "inspector_mine")),
            ("bottom_dock", "build_or_placement", ("dock", "breaker", "bottom_dock")),
        )
        matched_secondary_slots: set[str] = set()
        for slot_name, target_vrole, kws in required_secondary_slots:
            if len(selected) >= max_n:
                break
            match = next(
                (
                    r
                    for r in reversed(ui_candidates)
                    if r["path"] not in seen_paths
                    and _visual_role(r) == target_vrole
                    and _visual_settled(r)
                ),
                None,
            ) or next(
                (
                    r
                    for r in reversed(ui_candidates)
                    if r["path"] not in seen_paths
                    and any(kw in f"{r['phase']} {r['action']} {r['path'].stem}".lower() for kw in kws)
                ),
                None,
            )
            if match:
                if _add(
                    match["path"],
                    layer="secondary_menus",
                    slot=slot_name,
                    step=match["step"],
                    phase=match["phase"],
                    caption=f"step {match['step']} ({match['phase'] or match['action']})",
                    visual=match.get("visual"),
                ):
                    matched_secondary_slots.add(slot_name)

        for rec in ui_candidates:
            if ui_picks >= 3 or len(selected) >= max_n:
                break
            ph_key = (rec["phase"] or "").strip().lower()
            if ph_key and ph_key in seen_ui_phases:
                continue
            hay = f"{rec['phase']} {rec['action']} {rec['path'].stem}".lower()
            if any(kw in hay for kw in ui_keywords):
                if _add(
                    rec["path"],
                    layer="ui_ux",
                    slot=rec["phase"] or f"step_{rec['step']}_{rec['action'] or 'ui'}",
                    step=rec["step"],
                    phase=rec["phase"],
                    caption=f"step {rec['step']} ({rec['action']} {rec['detail']})".strip(),
                ):
                    ui_picks += 1
                    if ph_key:
                        seen_ui_phases.add(ph_key)

    # 5. Layer B (part 2): Distinct lighting / weather frames (storm, night, dusk, day)
    for kw, target_vlight, slot_name in (
        ("storm", "day_storm", "storm_lighting"),
        ("night", "night", "night_lighting"),
        ("dusk", "dusk_or_dawn", "dusk_lighting"),
        ("day", "day_clear", "day_lighting"),
    ):
        if len(selected) >= max_n:
            break
        match = next(
            (
                r
                for r in reversed(step_records)
                if r["path"] not in seen_paths
                and _visual_lighting(r) == target_vlight
                and _visual_settled(r)
                and _visual_role(r) != "pause_or_system_modal"
            ),
            None,
        )
        if match is None and kw == "storm":
            storm_matches = [
                r
                for r in reversed(step_records)
                if r["path"] not in seen_paths
                and _matches_lighting_slot(f"{r['phase']} {r['path'].stem}", kw, r["path"])
            ]
            # Prefer daytime storm frames (luma >= 35 and not tagged night) over pitch-dark night storms
            match = next(
                (
                    r
                    for r in storm_matches
                    if "night" not in f"{r['phase']} {r['path'].stem}".lower()
                    and ((luma := _frame_mean_luma(r["path"])) is None or luma >= 35.0)
                ),
                storm_matches[0] if storm_matches else None,
            )
        elif match is None:
            match = next(
                (
                    r
                    for r in reversed(step_records)
                    if r["path"] not in seen_paths
                    and _matches_lighting_slot(f"{r['phase']} {r['path'].stem}", kw, r["path"])
                ),
                None,
            )
        if match is None and kw == "storm" and sweep_sheets:
            sweep_step = _extract_step_num(sweep_sheets[0])
            if sweep_step is not None:
                match = next(
                    (
                        r
                        for r in reversed(step_records)
                        if r["path"] not in seen_paths
                        and r["step"] == sweep_step - 1
                        and r["action"] == "wait"
                    ),
                    None,
                )
        if match:
            _add(
                match["path"],
                layer="terrain_lighting",
                slot=slot_name,
                step=match["step"],
                phase=match["phase"],
                caption=f"step {match['step']} ({match['phase'] or kw})",
                visual=match.get("visual"),
            )

    # 5b. Layer T: Suspicion & low-confidence priority triage frames (from gate report / classifier)
    triage_mode = (triage or "auto").strip().lower()
    triage_picked = 0
    if triage_mode != "off" and step_records and len(selected) < max_n:
        gate_candidates = [
            Path(gate_report_path).expanduser().resolve() if gate_report_path else None,
            src_dir / "gate_visual" / "decision_gate_report.json",
            src_dir / "decision_gate_report.json",
        ]
        gate_by_path: dict[str, dict[str, Any]] = {}
        for gp in gate_candidates:
            if gp is not None and gp.is_file():
                gdata = _load_json_safe(gp)
                for gf in gdata.get("frames") or ():
                    if isinstance(gf, dict) and gf.get("framePath"):
                        gate_by_path[str(Path(str(gf["framePath"])).expanduser().resolve())] = gf
                if gate_by_path:
                    break

        suspect_pool: list[tuple[float, dict[str, Any], str]] = []
        for rec in step_records:
            rp = rec["path"]
            if rp in seen_paths:
                continue
            vis = rec.get("visual") if isinstance(rec.get("visual"), dict) else {}
            if vis.get("sceneRole") == "pause_or_system_modal":
                continue

            score = 0.0
            reasons: list[str] = []
            gf = gate_by_path.get(str(rp.resolve()))
            if gf:
                flagged = gf.get("flaggedDefects") or []
                uncertain = gf.get("uncertainChecks") or []
                qual = float(gf.get("uiVisualQualityScore", 3.0) or 3.0)
                if flagged:
                    max_p = max(float(d.get("probability", 0.0) or 0.0) for d in flagged)
                    score += max_p + max(0.0, 2.5 - qual) * 0.2
                    reasons.append("gate:" + ",".join(str(d.get("check", "")) for d in flagged[:2]))
                elif uncertain or gf.get("decision") == "escalate_low_confidence":
                    score += 0.35 + max(0.0, 2.2 - qual) * 0.15
                    reasons.append("gate:low_conf")

            if vis:
                min_c = min(
                    float(vis.get("sceneRoleConfidence", 1.0) or 1.0),
                    float(vis.get("lightingConfidence", 1.0) or 1.0),
                    float(vis.get("settledConfidence", 1.0) or 1.0),
                )
                settled_p = float(vis.get("settledProb", 1.0) or 1.0)
                if min_c < 0.75:
                    score += (0.75 - min_c) + (1.0 - settled_p) * 0.3
                    reasons.append(f"cls_low_conf={min_c:.2f}")

            if score >= 0.15:
                suspect_pool.append((score, rec, "; ".join(reasons)))

        suspect_pool.sort(key=lambda item: (-item[0], item[1]["step"]))
        for score, rec, reason_txt in suspect_pool:
            if triage_picked >= 3 or len(selected) >= max_n:
                break
            if _add(
                rec["path"],
                layer="triage_suspects",
                slot=f"suspect_step_{rec['step']}",
                step=rec["step"],
                phase=rec["phase"],
                caption=f"step {rec['step']} [suspicion={score:.2f}; {reason_txt}]",
                visual=rec.get("visual"),
            ):
                triage_picked += 1

    # Include latest audit frame if distinct
    audit_frame_raw = audit_data.get("framePath")
    if audit_frame_raw and len(selected) < max_n:
        af = _resolve_clean_frame(str(audit_frame_raw), src_dir)
        if af:
            pixel_audit_data = audit_data.get("pixelAudit") or {}
            audit_phase = str(pixel_audit_data.get("phase") or "final")
            _add(
                af,
                layer="terrain_lighting",
                slot=f"audit_{audit_phase}",
                step=_extract_step_num(af),
                phase=str(pixel_audit_data.get("phase") or ""),
                caption="post-run audit frame",
            )

    # Fill remaining slots up to min(max_n, 6) with evenly spaced remaining step frames
    target_min = min(max_n, 6)
    remaining = [r for r in step_records if r["path"] not in seen_paths]
    if remaining and len(selected) < target_min:
        need = target_min - len(selected)
        stride = max(1, len(remaining) // max(1, need))
        for rec in remaining[::stride]:
            if len(selected) >= target_min:
                break
            _add(
                rec["path"],
                layer="ui_ux",
                slot=f"step_{rec['step']}_{rec['action'] or 'mid'}",
                step=rec["step"],
                phase=rec["phase"],
                caption=f"step {rec['step']} ({rec['action']} {rec['detail']})".strip(),
            )

    # Materialize resized JPEGs & build manifest
    packed_frames: list[dict[str, Any]] = []
    layers_index: dict[str, list[str]] = {
        "asset_2x2": [],
        "terrain_lighting": [],
        "ui_ux": [],
        "action_clips": [],
        "secondary_menus": [],
        "triage_suspects": [],
        "explicit": [],
    }

    for idx, item in enumerate(selected, start=1):
        src_p = Path(item["sourcePath"])
        dest_name = f"{idx:02d}_{item['layer']}_{item['slot']}.jpg"
        dest_p = out_dir / dest_name
        w, h = _pack_image(src_p, dest_p, max_width=max_width, quality=quality)
        record: dict[str, Any] = {
            "index": idx,
            "layer": item["layer"],
            "slot": item["slot"],
            "sourcePath": str(src_p),
            "packedPath": str(dest_p),
            "width": w,
            "height": h,
            "step": item["step"],
            "phase": item["phase"],
            "caption": item["caption"],
        }
        if item.get("visualClass"):
            record["visualClass"] = item["visualClass"]
        packed_frames.append(record)
        layers_index.setdefault(item["layer"], []).append(str(dest_p))

    style_excerpt = _read_style_bible_excerpt(style_path)
    rubric_text = _render_rubric_prompt(
        stage=stage,
        frames=packed_frames,
        style_bible_path=style_path,
        style_excerpt=style_excerpt,
        audit_summary=audit_summary,
    )
    rubric_path = out_dir / "rubric_prompt.md"
    rubric_path.write_text(rubric_text, encoding="utf-8")

    required_slots_all = ("mgmt_materials", "mgmt_works", "mgmt_research", "inspector_mine", "bottom_dock")
    present_slots = {f["slot"] for f in packed_frames}
    missing_required_slots = [s for s in required_slots_all if s not in present_slots]

    manifest = {
        "schema": AESTHETIC_PACK_SCHEMA,
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sourcePlayDir": str(src_dir),
        "destDir": str(out_dir),
        "stage": (stage or "p0").strip().lower(),
        "styleBiblePath": str(style_path) if style_path else "",
        "frameCount": len(packed_frames),
        "layers": layers_index,
        "missingRequiredSlots": missing_required_slots,
        "classifier": classifier_meta,
        "triage": {"mode": triage_mode, "selectedCount": triage_picked},
        "frames": packed_frames,
        "auditSummary": audit_summary,
        "rubricPromptPath": str(rubric_path),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "action": "aesthetic-pack",
        "manifestPath": str(manifest_path),
        "rubricPromptPath": str(rubric_path),
        "destDir": str(out_dir),
        "stage": manifest["stage"],
        "frameCount": len(packed_frames),
        "classifier": classifier_meta,
        "layers": {k: len(v) for k, v in layers_index.items() if v},
        "frames": [f["packedPath"] for f in packed_frames],
    }
