"""Deterministic UI/UX anti-slop, stall detection, and master hygiene audit orchestrator.

Re-exports pixel analysis (`pixel_ops`) and CSV hitch correlation (`hitch_csv`) for full
backward compatibility with existing callers and tests.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from .bridge_client import BridgeClient, BridgeError
from .hitch_csv import attribute_frame_hitches, discover_frames_csv  # noqa: F401
from .pixel_ops import (  # noqa: F401
    analyze_frame_pixels,
    build_contact_sheet,
    compute_frame_diff_pct,
    draw_coord_grid,
)
from .profiler_sql import discover_hitch_profile_report, query_perfetto_hitches  # noqa: F401

_MODAL_OR_LOG_TOKENS = (
    "briefing",
    "dialog",
    "modal",
    "tutorial",
    "tooltip",
    "overlay",
    "settings",
    "save",
    "load",
    "ticker",
    "feed",
    "log",
    "telemetry",
)


def _normalize_ui_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def analyze_ui_ux_hygiene(
    elements: Sequence[dict[str, Any]],
    *,
    max_hud_text_chars: int = 48,
    min_dup_disabled: int = 2,
) -> dict[str, Any]:
    """Detect deterministic UI/UX anti-patterns: duplicate disabled buttons, HUD prose walls, sibling overlaps."""
    if not elements:
        return {
            "available": True,
            "elementCount": 0,
            "disabledButtonCount": 0,
            "hudProseCount": 0,
            "totalVisibleTextChars": 0,
            "violations": [],
        }

    violations: list[dict[str, Any]] = []
    visible_els = [
        el for el in elements if isinstance(el, dict) and el.get("visible", True) and el.get("active", True)
    ]

    # Check A: Duplicate / redundant disabled buttons
    disabled_buttons: list[dict[str, Any]] = []
    enabled_by_parent: dict[str, int] = {}
    disabled_by_parent: dict[str, list[dict[str, Any]]] = {}

    for el in visible_els:
        kind = str(el.get("kind") or el.get("role") or "").lower()
        if kind != "button":
            continue
        path = str(el.get("path") or "")
        parent = path.rsplit("/", 1)[0] if "/" in path else "<root>"
        if el.get("interactable", True) is False:
            disabled_buttons.append(el)
            disabled_by_parent.setdefault(parent, []).append(el)
        else:
            enabled_by_parent[parent] = enabled_by_parent.get(parent, 0) + 1

    by_reason: dict[str, list[dict[str, Any]]] = {}
    for btn in disabled_buttons:
        raw_text = str(btn.get("text") or "").strip()
        if not raw_text:
            continue
        norm_full = _normalize_ui_text(raw_text)
        keys: set[str] = set()
        if len(norm_full) >= 8:
            keys.add(norm_full)
        for seg in raw_text.replace("  ", "\n").replace("|", "\n").splitlines():
            seg_norm = _normalize_ui_text(seg)
            if len(seg_norm) >= 8:
                keys.add(seg_norm)
        for k in keys:
            by_reason.setdefault(k, []).append(btn)

    flagged_button_names: set[str] = set()
    reported_group_sets: set[frozenset[str]] = set()
    for reason_text, btns in sorted(by_reason.items(), key=lambda kv: -len(kv[0])):
        names = [str(b.get("name") or "button") for b in btns]
        name_set = frozenset(names)
        if len(btns) >= min_dup_disabled and name_set not in reported_group_sets:
            reported_group_sets.add(name_set)
            flagged_button_names.update(names)
            snippet = reason_text if len(reason_text) <= 60 else reason_text[:57] + "..."
            violations.append(
                {
                    "severity": "warning",
                    "signature": f"ui_ux:duplicate_disabled_button:{sorted(names)[0]}",
                    "summary": (
                        f"{len(btns)} disabled buttons ({', '.join(sorted(names))}) "
                        f"repeat identical text: '{snippet}'"
                    ),
                }
            )

    for parent, btns in disabled_by_parent.items():
        if len(btns) < min_dup_disabled:
            continue
        names = [str(b.get("name") or "button") for b in btns]
        if all(n in flagged_button_names for n in names):
            continue
        enabled_cnt = enabled_by_parent.get(parent, 0)
        total_nh = sum(float(b.get("nh") or 0.0) for b in btns)
        if len(btns) >= enabled_cnt and total_nh >= 0.08:
            parent_leaf = parent.rsplit("/", 1)[-1] if "/" in parent else parent
            violations.append(
                {
                    "severity": "warning",
                    "signature": f"ui_ux:disabled_button_cluster:{parent_leaf}",
                    "summary": (
                        f"Container '{parent_leaf}' shows {len(btns)} disabled buttons "
                        f"({', '.join(sorted(names))}, combined height {total_nh * 100:.1f}% viewport)"
                    ),
                }
            )

    # Check B: Permanent HUD prose-wall
    hud_prose_count = 0
    total_text_chars = 0
    for el in visible_els:
        kind = str(el.get("kind") or el.get("role") or "").lower()
        text = _normalize_ui_text(str(el.get("text") or ""))
        if not text:
            continue
        total_text_chars += len(text)
        if kind != "text":
            continue
        ident = f"{el.get('name', '')} {el.get('path', '')}".lower()
        if any(tok in ident for tok in _MODAL_OR_LOG_TOKENS):
            continue
        is_prose = len(text) >= max_hud_text_chars and (
            len(text) >= 65 or "。" in text or "；" in text or ". " in text or text.count("·") >= 2
        )
        if is_prose:
            hud_prose_count += 1
            snippet = text if len(text) <= 64 else text[:61] + "..."
            violations.append(
                {
                    "severity": "warning",
                    "signature": f"ui_ux:hud_prose_wall:{el.get('name', 'unknown')}",
                    "summary": f"Permanent HUD text wall in {el.get('name')} ({len(text)} chars): '{snippet}'",
                }
            )

    # Check C: Sibling normalized-rect overlap (supports same-name clones via index)
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for el in visible_els:
        nw = float(el.get("nw") or 0.0)
        nh = float(el.get("nh") or 0.0)
        if nw <= 0.0 or nh <= 0.0:
            continue
        path = str(el.get("path") or "")
        parent = path.rsplit("/", 1)[0] if "/" in path else "<root>"
        if parent == "<root>":
            continue
        by_parent.setdefault(parent, []).append(el)

    seen_sib_pairs: set[tuple[str, str, str]] = set()
    for parent, siblings in by_parent.items():
        if len(siblings) < 2:
            continue
        for i in range(len(siblings)):
            a = siblings[i]
            ax = float(a.get("nx", a.get("cx", 0.0)) or 0.0)
            ay = float(a.get("ny", a.get("cy", 0.0)) or 0.0)
            aw, ah = float(a.get("nw") or 0.0), float(a.get("nh") or 0.0)
            ax1, ax2 = ax - aw * 0.5, ax + aw * 0.5
            ay1, ay2 = ay - ah * 0.5, ay + ah * 0.5
            a_area = max(1e-9, aw * ah)
            a_name = str(a.get("name") or f"el_{i}")
            for j in range(i + 1, len(siblings)):
                b = siblings[j]
                b_name = str(b.get("name") or f"el_{j}")
                bx = float(b.get("nx", b.get("cx", 0.0)) or 0.0)
                by = float(b.get("ny", b.get("cy", 0.0)) or 0.0)
                bw, bh = float(b.get("nw") or 0.0), float(b.get("nh") or 0.0)
                bx1, bx2 = bx - bw * 0.5, bx + bw * 0.5
                by1, by2 = by - bh * 0.5, by + bh * 0.5
                iw = min(ax2, bx2) - max(ax1, bx1)
                ih = min(ay2, by2) - max(ay1, by1)
                if iw < 0.003 or ih < 0.008:
                    continue
                ratio = (iw * ih) / min(a_area, max(1e-9, bw * bh))
                if ratio >= 0.05:
                    pair_key = (parent, min(a_name, b_name), max(a_name, b_name))
                    if pair_key not in seen_sib_pairs:
                        seen_sib_pairs.add(pair_key)
                        violations.append(
                            {
                                "severity": "warning",
                                "signature": f"ui_ux:sibling_overlap:{pair_key[1]}:{pair_key[2]}",
                                "summary": f"Sibling UI rects overlap ({ratio * 100:.1f}%): {pair_key[1]} and {pair_key[2]}",
                            }
                        )

    return {
        "available": True,
        "elementCount": len(visible_els),
        "disabledButtonCount": len(disabled_buttons),
        "hudProseCount": hud_prose_count,
        "totalVisibleTextChars": total_text_chars,
        "violations": violations,
    }


_DEFAULT_BANNED_JARGON = (
    "与顶栏一致",
    "工程资格",
    "不占用库存",
    "保存后不自动开工",
    "开始时重新检查",
    "已付工时与物料保留",
    "路线已恢复",
    "继续原工程",
    "返回局内",
    "地球预制套件池",
    "地球 1/1",
    "地球 2/2",
    "本地取材",
    "单批加工产出",
    "单趟开采原矿",
    "入仓暂存",
    "免矿石",
    "烧余电",
    "无损挂起",
    "配电组【",
    "已将产线",
    "取消…",
    "尚无记录",
)

_CJK_PHRASE_RE = re.compile(r"[\u4e00-\u9fff]{4,}")
_TITLE_PARENS_RE = re.compile(r"(?:（[^）]{4,}）|\([^)]{4,}\))")
_DEAD_ZERO_PLAN_RE = re.compile(r"(?:已保存\s*0\s*/\s*\d+|0\s*/\s*8\s*份计划)")
_HEADING_NAME_RE = re.compile(r"(?:Caption|Heading|Title)", re.IGNORECASE)
_LOCKED_TAB_SUFFIX_RE = re.compile(r"(?:·\s*锁\s*$|\[locked\])", re.IGNORECASE)
_NEGATIVE_ZERO_RE = re.compile(r"(?:^|[\s:：(\[/])-0(?:\.0+)?(?=$|[\s/%,，。)\]时h])")
_FLOWCHART_ARROW_HUD_RE = re.compile(r"[①②③④⑤⑥].*→")
_CONTROL_MANUAL_PROSE_RE = re.compile(r"(?:当前为手动模式|选上方|选下方|点击下方按钮|请点击左侧|说明[:：]\s*(?:点击|选择))")


def _merge_unique_tokens(base: Sequence[str], extra: Sequence[str] | None) -> tuple[str, ...]:
    out = list(base)
    seen = set(out)
    for item in extra or ():
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def analyze_copy_and_ia_hygiene(
    elements: Sequence[dict[str, Any]],
    *,
    banned_tokens: Sequence[str] = _DEFAULT_BANNED_JARGON,
    max_phrase_repeats: int = 3,
    bold_overuse_ratio: float = 0.45,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic copy & IA hygiene across HUD and secondary management panels."""
    if not elements:
        return {"available": True, "elementCount": 0, "violations": []}

    merged_tokens = _merge_unique_tokens(
        banned_tokens,
        (rules or {}).get("bannedTokens") if isinstance(rules, dict) else None,
    )
    extra_panels = tuple((rules or {}).get("playerPanels") or ()) if isinstance(rules, dict) else ()
    custom_regexes: list[tuple[str, re.Pattern[str], str, str]] = []
    for r in ((rules or {}).get("bannedRegexes") or []) if isinstance(rules, dict) else []:
        if not isinstance(r, dict) or not r.get("pattern"):
            continue
        try:
            custom_regexes.append((
                str(r.get("id") or "custom"),
                re.compile(str(r["pattern"])),
                str(r.get("severity") or "warning"),
                str(r.get("summary") or "Matched project copy rule"),
            ))
        except re.error:
            continue

    visible_els = [
        el for el in elements if isinstance(el, dict) and el.get("visible", True) and el.get("active", True)
    ]
    violations: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    panel_texts: dict[str, list[str]] = {}
    panel_bold_counts: dict[str, list[bool]] = {}
    context_has_warning = False
    context_has_action_button = False
    has_save_plan_button = False

    for el in visible_els:
        name = str(el.get("name") or "unknown")
        path = str(el.get("path") or "")
        kind = str(el.get("kind") or el.get("role") or "").lower()
        text = _normalize_ui_text(str(el.get("text") or ""))
        hay_id = f"{name} {path}"

        if kind == "button" and el.get("interactable", True):
            if "SaveNext" in hay_id or "保存计划" in text:
                has_save_plan_button = True
            if "ContextScroll" in hay_id or "ContextActions" in hay_id or "Inspector" in hay_id:
                if not any(close_k in name for close_k in ("Close", "Focus")):
                    context_has_action_button = True

        if any(w in name for w in ("WarningStrip", "PrereqStrip", "PrereqLabel", "WarningLabel")):
            if "ContextScroll" in hay_id or "Inspector" in hay_id:
                context_has_warning = True

        # 4. Dead void ratio on footer containers (explicit heightPx or containerHeightPx metadata)
        if "ManagementFooter" in name or "Footer" in name:
            container_h = float(el.get("containerHeightPx") or el.get("heightPx") or 0.0)
            child_h = float(el.get("childrenHeightPx") or 0.0)
            if container_h >= 80.0 and child_h > 0.0 and (child_h / container_h) < 0.45:
                sig = f"ui_layout:dead_void_ratio:{name}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    violations.append(
                        {
                            "severity": "blocker",
                            "signature": sig,
                            "summary": f"Dead void in {name}: children {child_h:.0f}px / container {container_h:.0f}px ({child_h / container_h:.0%})",
                        }
                    )

        if not text:
            continue

        panel_key = "<root>"
        for seg in path.split("/"):
            if seg and any(
                k in seg
                for k in (
                    "ContextScroll",
                    "BuildShelf",
                    "PlacementEta",
                    "Inspector",
                    "SwarmBoard",
                    "ManagementPanel",
                    "ManagementBody",
                    "ManagementFooter",
                    "PowerBreakerPanel",
                )
            ):
                panel_key = seg
                break
        panel_texts.setdefault(panel_key, []).append(text)
        if "fontBold" in el:
            panel_bold_counts.setdefault(panel_key, []).append(bool(el.get("fontBold")))

        # 1. Banned designer/manual jargon tokens (Blocker on player-facing panels)
        for tok in merged_tokens:
            if tok and tok in text:
                sig = f"copy:banned_jargon:{name}:{tok}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    violations.append(
                        {
                            "severity": "blocker",
                            "signature": sig,
                            "summary": f"Banned designer/debug jargon '{tok}' in {name}: '{text[:64]}'",
                        }
                    )

        # 1b. Locked tab suffix anti-pattern ('整平 · 锁' / '[LOCKED]')
        if _LOCKED_TAB_SUFFIX_RE.search(text):
            sig = f"copy:locked_tab_suffix:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "blocker",
                        "signature": sig,
                        "summary": f"Locked state encoded as awkward text suffix in {name}: '{text[:64]}'",
                    }
                )

        # 1c. Negative-zero metric formatting ('消耗 -0/时')
        if _NEGATIVE_ZERO_RE.search(text):
            sig = f"copy:negative_zero:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "blocker",
                        "signature": sig,
                        "summary": f"Negative-zero display in {name}: '{text[:64]}'",
                    }
                )

        # 1d. Control manual prose & HUD flowchart arrow prose
        is_modal_or_log = any(tok in hay_id.lower() for tok in _MODAL_OR_LOG_TOKENS)
        if not is_modal_or_log and _FLOWCHART_ARROW_HUD_RE.search(text):
            sig = f"copy:flowchart_hud_prose:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "warning",
                        "signature": sig,
                        "summary": f"Flowchart arrow instruction on live HUD in {name}: '{text[:64]}'",
                    }
                )

        if _CONTROL_MANUAL_PROSE_RE.search(text):
            sig = f"copy:control_manual_prose:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "blocker",
                        "signature": sig,
                        "summary": f"Self-referential manual prose below/near control {name}: '{text[:64]}'",
                    }
                )

        # 1e. Custom project-specific regex rules (from .localpilot/rules.json)
        for rid, pat, sev, summary_tpl in custom_regexes:
            if pat.search(text):
                sig = f"copy:project_rule:{rid}:{name}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    violations.append(
                        {
                            "severity": sev,
                            "signature": sig,
                            "summary": f"{summary_tpl} in {name}: '{text[:64]}'",
                        }
                    )

        # 2. Unresolved '--' placeholder inside active placement/inspector cards
        if "--" in text and any(k in hay_id for k in ("PlacementEta", "ContextScroll", "PlanPower", "Inspector")):
            sig = f"copy:unresolved_placeholder:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "warning",
                        "signature": sig,
                        "summary": f"Unresolved '--' placeholder in {name}: '{text[:64]}'",
                    }
                )

        # 3a. Parenthetical manual-prose titles/headings inside management/context panels
        player_panel_tokens = (
            "ManagementPanel",
            "ManagementBody",
            "ContextScroll",
            "Inspector",
            "PowerBreakerPanel",
            *extra_panels,
        )
        in_player_panel = any(k in hay_id for k in player_panel_tokens)
        if in_player_panel and _HEADING_NAME_RE.search(name) and _TITLE_PARENS_RE.search(text):
            sig = f"copy:title_parentheses:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "blocker",
                        "signature": sig,
                        "summary": f"Parenthetical explanation in heading {name}: '{text[:64]}'",
                    }
                )

        # 3b. Semicolon developer/legal disclaimer prose inside player labels
        if in_player_panel and "Tooltip" not in hay_id and "；" in text:
            sig = f"copy:label_semicolon:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "blocker",
                        "signature": sig,
                        "summary": f"Semicolon disclaimer/debug prose in {name}: '{text[:64]}'",
                    }
                )

        # 3c. Dead zero-capacity legacy feature (e.g. '已保存 0/8 份计划')
        if _DEAD_ZERO_PLAN_RE.search(text) and not has_save_plan_button:
            sig = f"ui_ia:dead_zero_feature:{name}"
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                violations.append(
                    {
                        "severity": "blocker",
                        "signature": sig,
                        "summary": f"Dead zero-capacity legacy feature in {name}: '{text[:64]}'",
                    }
                )

    # 5. Actionable warning check in ContextScroll
    if context_has_warning and not context_has_action_button:
        sig = "ui_ia:warning_without_action:ContextScroll"
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            violations.append(
                {
                    "severity": "warning",
                    "signature": sig,
                    "summary": "ContextScroll displays a warning/prerequisite strip with no actionable button",
                }
            )

    # 6. Bold overuse ratio check per panel
    for panel, flags in panel_bold_counts.items():
        if len(flags) >= 6:
            ratio = sum(1 for f in flags if f) / len(flags)
            if ratio > bold_overuse_ratio:
                sig = f"ui_style:bold_overuse:{panel}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    violations.append(
                        {
                            "severity": "warning",
                            "signature": sig,
                            "summary": f"Panel '{panel}' bold text density {ratio:.0%} exceeds {bold_overuse_ratio:.0%} ({sum(flags)}/{len(flags)})",
                        }
                    )

    # 7. Single-panel CJK 4-gram phrase repetition (>= max_phrase_repeats distinct elements repeating same 4-char phrase)
    for panel, texts in panel_texts.items():
        if panel == "<root>" or len(texts) < max_phrase_repeats:
            continue
        counts: dict[str, int] = {}
        for t in texts:
            seen_in_el: set[str] = set()
            for m in _CJK_PHRASE_RE.finditer(t):
                run = m.group(0)
                for i in range(0, len(run) - 3):
                    gram = run[i : i + 4]
                    if gram not in seen_in_el:
                        seen_in_el.add(gram)
                        counts[gram] = counts.get(gram, 0) + 1
        for phrase, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
            if cnt >= max_phrase_repeats:
                sig = f"copy:phrase_repetition:{panel}:{phrase}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    violations.append(
                        {
                            "severity": "warning",
                            "signature": sig,
                            "summary": f"Panel '{panel}' repeats phrase '{phrase}' across {cnt} elements",
                        }
                    )
                    break  # One representative repetition warning per panel

    return {
        "available": True,
        "elementCount": len(visible_els),
        "violations": violations,
    }


def detect_progress_stall(
    samples: Sequence[dict[str, Any]],
    *,
    stall_threshold_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Detect active build/task jobs frozen without progress (tagging blackout build-freeze stalls)."""
    if len(samples) < 2:
        return []

    violations: list[dict[str, Any]] = []
    stall_start_t: float | None = None
    last_key: Any = None
    saw_blackout = False
    reported_signatures: set[str] = set()

    for sample in samples:
        t = float(sample.get("t", 0.0))
        active_jobs = int(sample.get("activeJobs", 0) or 0)
        progress_key = sample.get("progressKey")
        blackout = bool(sample.get("blackout", False))

        if active_jobs <= 0:
            stall_start_t = None
            last_key = None
            saw_blackout = False
            continue

        if stall_start_t is None or progress_key != last_key:
            stall_start_t = t
            last_key = progress_key
            saw_blackout = blackout
            continue

        saw_blackout = saw_blackout or blackout
        elapsed = t - stall_start_t
        if elapsed >= stall_threshold_sec:
            sig = "stall:blackout_build_freeze" if saw_blackout else "stall:active_job_no_progress"
            if sig not in reported_signatures:
                reported_signatures.add(sig)
                if saw_blackout:
                    summary = (
                        f"Active job(s) ({active_jobs}) froze for {elapsed:.1f}s under blackout/0kW mode "
                        f"with zero progress (progressKey={progress_key!r})"
                    )
                else:
                    summary = (
                        f"Active job(s) ({active_jobs}) made zero progress for {elapsed:.1f}s "
                        f"(progressKey={progress_key!r})"
                    )
                violations.append(
                    {
                        "category": "flow_stall",
                        "severity": "blocker",
                        "signature": sig,
                        "summary": summary,
                    }
                )
    return violations


def _collect_journal_audit_signals(
    journal_path: Path | None,
    *,
    progress_samples: Sequence[dict[str, Any]] | None = None,
    stall_threshold_sec: float = 30.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract sweep/input/feedback/restart issues and run detect_progress_stall across samples."""
    extra_blockers: list[dict[str, Any]] = []
    extra_warnings: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    derived_samples: list[dict[str, Any]] = list(progress_samples or ())

    def _push(entry: dict[str, Any], default_cat: str) -> None:
        sig = str(entry.get("signature") or "").strip()
        if not sig or sig in seen_sigs:
            return
        seen_sigs.add(sig)
        sev = str(entry.get("severity") or "warning").lower()
        normalized = {
            "category": str(entry.get("category") or default_cat),
            "severity": sev,
            "signature": sig,
            "summary": str(entry.get("summary") or sig),
        }
        if sev == "blocker":
            extra_blockers.append(normalized)
        else:
            extra_warnings.append(normalized)

    if journal_path is not None and journal_path.is_file():
        try:
            lines = journal_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            kind = str(rec.get("kind") or "")
            if kind in ("sweep", "input_smoke", "action_feedback", "restart_check"):
                for item in rec.get("blockers") or []:
                    if isinstance(item, dict):
                        _push(item, "visual_ui" if kind != "restart_check" else "script_error")
                for item in rec.get("warnings") or []:
                    if isinstance(item, dict):
                        _push(item, "visual_ui")
            if progress_samples is None and (
                "progressKey" in rec or (rec.get("activeJobs") is not None and "t" in rec)
            ):
                derived_samples.append(rec)

    if len(derived_samples) >= 2:
        for stall in detect_progress_stall(derived_samples, stall_threshold_sec=stall_threshold_sec):
            _push(stall, "flow_stall")

    return extra_blockers, extra_warnings


def run_hygiene_audit(
    bridge: BridgeClient,
    *,
    phase: str = "day",
    forbidden_tokens: Sequence[str] | None = None,
    max_width: int = 1920,
    max_height: int = 1080,
    full_res: bool = False,
    save_frame_path: Path | str | None = None,
    clearance_names: Sequence[str] | None = None,
    min_fps: float = 30.0,
    max_hitch_ms: float = 120.0,
    frames_csv_path: Path | str | None = None,
    journal_path: Path | str | None = None,
    bridge_started_at: float | None = None,
    hitch_profile_report_path: Path | str | None = None,
    rules: dict[str, Any] | None = None,
    progress_samples: Sequence[dict[str, Any]] | None = None,
    stall_threshold_sec: float = 30.0,
) -> dict[str, Any]:
    """Run deterministic UI, pixel, telemetry/findings, hitch-attribution, and optional 3D clearance audit."""
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    failed_core_probes: list[str] = []

    ui_args: dict[str, Any] = {}
    if forbidden_tokens:
        ui_args["forbiddenTokens"] = list(forbidden_tokens)
    allowed_proc = (rules or {}).get("allowedProceduralNames") if isinstance(rules, dict) else None
    if allowed_proc:
        ui_args["allowedProceduralNames"] = list(allowed_proc)

    ui_audit: dict[str, Any] = {}
    try:
        ui_audit = bridge.ui_audit(**ui_args)
    except BridgeError as exc:
        failed_core_probes.append(f"ui_audit: {exc}")
        warnings.append({"signature": "audit:ui_audit_unavailable", "summary": str(exc)})

    for item in ui_audit.get("outOfBounds") or []:
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": f"ui_oob:{item.get('name', 'unknown')}",
                "summary": f"UI element out of bounds: {item.get('name')} ({item.get('path')})",
            }
        )
    for item in ui_audit.get("textHygiene") or []:
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": f"ui_text_hygiene:{item.get('name', 'unknown')}:{item.get('token', '')}",
                "summary": f"Forbidden token '{item.get('token')}' visible in {item.get('name')}: {item.get('text')}",
            }
        )
    for item in ui_audit.get("truncatedText") or []:
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": f"ui_truncated:{item.get('name', 'unknown')}",
                "summary": f"Truncated TMP_Text in {item.get('name')}: {item.get('text')}",
            }
        )
    for item in ui_audit.get("textOverflows") or []:
        over_x = float(item.get("overflowPxX") or 0.0)
        over_y = float(item.get("overflowPxY") or 0.0)
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": f"ui_text_overflow:{item.get('name', 'unknown')}",
                "summary": (
                    f"TMP_Text rendered bounds overflow in {item.get('name')} "
                    f"(+{over_x:.1f}px X, +{over_y:.1f}px Y): {item.get('text')}"
                ),
            }
        )
    for item in ui_audit.get("textOverlaps") or []:
        a_name, b_name = str(item.get("a", "")), str(item.get("b", ""))
        ov_x = float(item.get("overlapPxX") or 0.0)
        ov_y = float(item.get("overlapPxY") or 0.0)
        kind = str(item.get("kind") or "text_overlap")
        if kind == "glyph_collision" and ov_x >= 6.0 and ov_y >= 6.0:
            blockers.append(
                {
                    "category": "visual_ui",
                    "severity": "blocker",
                    "signature": f"ui_glyph_collision:{a_name}:{b_name}",
                    "summary": (
                        f"Direct TMP glyph collision ({ov_x:.1f}x{ov_y:.1f}px) between "
                        f"{a_name} ('{item.get('textA', '')}') and {b_name} ('{item.get('textB', '')}')"
                    ),
                }
            )
        else:
            warnings.append(
                {
                    "category": "visual_ui",
                    "severity": "warning",
                    "signature": f"ui_text_overlap:{a_name}:{b_name}",
                    "summary": f"TMP {kind} ({ov_x:.1f}x{ov_y:.1f}px) between {a_name} and {b_name}",
                }
            )
    for item in ui_audit.get("overlaps") or []:
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": f"ui_overlap:{item.get('a', '')}:{item.get('b', '')}",
                "summary": f"UI overlap ({item.get('ratio')}) between {item.get('a')} and {item.get('b')}",
            }
        )

    for item in ui_audit.get("maskedClipped") or []:
        clip_b = float(item.get("clipBottomPx") or 0.0)
        clip_r = float(item.get("clipRightPx") or 0.0)
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": f"ui_masked_clip:{item.get('name', 'unknown')}",
                "summary": (
                    f"Masked panel clips TMP_Text '{item.get('name')}' "
                    f"(bottom={clip_b:.1f}px, right={clip_r:.1f}px): {item.get('text')}"
                ),
            }
        )
    scene_hygiene = ui_audit.get("sceneHygiene") or {}
    if isinstance(scene_hygiene, dict):
        proc_trim = int(scene_hygiene.get("proceduralTrimMeshCount") or 0)
        if proc_trim > 0:
            blockers.append(
                {
                    "category": "visual_ui",
                    "severity": "blocker",
                    "signature": "scene:procedural_trim_mesh",
                    "summary": f"Detected {proc_trim} procedural DontSave mesh(es) bound to TrimSheet material (UV stretch risk)",
                }
            )
        proc_dont_save = int(scene_hygiene.get("proceduralDontSaveMeshCount") or 0)
        if proc_dont_save > 0:
            samples = scene_hygiene.get("proceduralDontSaveMeshes") or []
            sample_desc = ", ".join(
                f"{m.get('name', '?')}({m.get('material', '?')})"
                for m in samples[:3]
                if isinstance(m, dict)
            )
            blockers.append(
                {
                    "category": "visual_ui",
                    "severity": "blocker",
                    "signature": "scene:procedural_dontsave_mesh",
                    "summary": (
                        f"Detected {proc_dont_save} unregistered procedural DontSave mesh(es)"
                        + (f": {sample_desc}" if sample_desc else "")
                    ),
                }
            )
        overlay_lines = int(scene_hygiene.get("activeOverlayLineCount") or 0)
        if overlay_lines > 16:
            warnings.append(
                {
                    "category": "visual_ui",
                    "severity": "warning",
                    "signature": "scene:ground_ring_clutter",
                    "summary": f"Excessive world-space overlay rings active ({overlay_lines} > 16)",
                }
            )

    ui_ux_audit: dict[str, Any] = {"available": False, "violations": []}
    copy_hygiene_audit: dict[str, Any] = {"available": False, "violations": []}
    try:
        snap = bridge.ui_snapshot()
        if isinstance(snap, dict):
            els = snap.get("elements") or []
            ui_ux_audit = analyze_ui_ux_hygiene(els)
            for v in ui_ux_audit.get("violations") or []:
                entry = {"category": "visual_ui", **v}
                if str(v.get("severity", "")).lower() == "blocker":
                    blockers.append(entry)
                else:
                    warnings.append(entry)
            copy_hygiene_audit = analyze_copy_and_ia_hygiene(els, rules=rules)
            for v in copy_hygiene_audit.get("violations") or []:
                entry = {"category": "visual_ui", **v}
                if str(v.get("severity", "")).lower() == "blocker":
                    blockers.append(entry)
                else:
                    warnings.append(entry)
    except BridgeError as exc:
        warnings.append({"signature": "audit:ui_snapshot_unavailable", "summary": str(exc)})

    frame_path_str = ""
    pixel_audit: dict[str, Any] = {"available": False, "violations": []}
    try:
        cap = bridge.capture(
            fresh=True,
            quality=90,
            full_res=full_res,
            max_width=0 if full_res else max_width,
            max_height=0 if full_res else max_height,
        )
        if cap.jpeg:
            if save_frame_path is not None:
                p = Path(save_frame_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(cap.jpeg)
                frame_path_str = str(p)
            pixel_audit = analyze_frame_pixels(cap.jpeg, phase=phase)
            for v in pixel_audit.get("violations") or []:
                entry = {"category": "visual_ui", **v}
                if v.get("severity") == "blocker":
                    blockers.append(entry)
                else:
                    warnings.append(entry)
    except BridgeError as exc:
        failed_core_probes.append(f"capture: {exc}")
        warnings.append({"signature": "audit:capture_failed", "summary": str(exc)})

    bounds_audit: dict[str, Any] = {}
    if clearance_names:
        try:
            bounds_audit = bridge.bounds_audit(nameContains=list(clearance_names))
            for v in bounds_audit.get("violations") or []:
                warnings.append(
                    {
                        "category": "visual_ui",
                        "severity": "warning",
                        "signature": f"clearance:{v.get('a', '')}:{v.get('b', '')}",
                        "summary": f"3D clearance violation {v.get('a')} vs {v.get('b')} (dist={v.get('distM')}m < sumR={v.get('sumRadiusM')}m)",
                    }
                )
        except BridgeError as exc:
            warnings.append({"signature": "audit:bounds_audit_unavailable", "summary": str(exc)})

    # Telemetry + bridge anomaly findings + top-level hitchFrames (matching LocalPilotBridgeHost.cs)
    telemetry_raw: dict[str, Any] = {}
    findings: list[dict[str, Any]] = []
    raw_hitch_frames: list[Any] = []
    try:
        resp = bridge.telemetry(include_findings=True)
        if isinstance(resp, dict) and "telemetry" in resp:
            telemetry_raw = resp.get("telemetry") or {}
            findings = list(resp.get("findings") or [])
            top_hf = resp.get("hitchFrames")
            if isinstance(top_hf, list):
                raw_hitch_frames = list(top_hf)
        elif isinstance(resp, dict):
            telemetry_raw = resp
        if not raw_hitch_frames and isinstance(telemetry_raw.get("hitchFrames"), list):
            raw_hitch_frames = list(telemetry_raw["hitchFrames"])
    except BridgeError as exc:
        failed_core_probes.append(f"telemetry: {exc}")
        warnings.append({"signature": "audit:telemetry_failed", "summary": str(exc)})

    if failed_core_probes:
        blockers.append(
            {
                "category": "bridge_fault",
                "severity": "blocker",
                "signature": "audit:bridge_probe_failed",
                "summary": f"Core bridge probe(s) failed ({len(failed_core_probes)}): {'; '.join(failed_core_probes)}",
            }
        )

    fps = telemetry_raw.get("fps")
    if isinstance(fps, (int, float)) and fps > 0 and fps < min_fps:
        blockers.append(
            {
                "category": "perf_leak",
                "severity": "blocker",
                "signature": "perf:low_fps",
                "summary": f"Sustained FPS {fps:.1f} below threshold {min_fps:.1f}",
            }
        )
    max_hitch = telemetry_raw.get("maxHitchMs")
    if isinstance(max_hitch, (int, float)) and max_hitch > max_hitch_ms:
        warnings.append(
            {
                "category": "perf_leak",
                "severity": "warning",
                "signature": "perf:hitch_gt_threshold",
                "summary": f"Max hitch {max_hitch:.1f}ms exceeded {max_hitch_ms:.1f}ms",
            }
        )

    profiler_attribution: dict[str, Any] = {"available": False, "hitchFrames": []}
    if raw_hitch_frames:
        profiler_attribution["hitchFrames"] = raw_hitch_frames
        profiler_attribution["available"] = True

    if hitch_profile_report_path is not None:
        prof_res = query_perfetto_hitches(
            report_json_path=hitch_profile_report_path,
            threshold_ms=min(100.0, float(max_hitch_ms)),
        )
        if prof_res.get("available"):
            profiler_attribution = {**prof_res, "hitchFrames": profiler_attribution["hitchFrames"]}

    culprit_suffix = ""
    primary_culprit = profiler_attribution.get("primaryCulprit")
    if isinstance(primary_culprit, dict) and primary_culprit.get("culpritSample"):
        culprit_suffix = f" | {profiler_attribution.get('diagnosisSummary', '')}"

    hitch_attribution: dict[str, Any] = {"available": False}
    if frames_csv_path is not None:
        hitch_attribution = attribute_frame_hitches(
            frames_csv_path,
            journal_path,
            bridge_started_at=bridge_started_at,
            hitch_threshold_ms=min(100.0, float(max_hitch_ms)),
        )
        if hitch_attribution.get("available"):
            h_counts = hitch_attribution.get("counts") or {}
            steady_cnt = int(h_counts.get("steady_state") or 0)
            action_cnt = int(h_counts.get("action") or 0)
            steady_max = float(hitch_attribution.get("steadyStateMaxHitchMs") or 0.0)
            if steady_cnt > 0:
                sev = "blocker" if (steady_cnt >= 2 or steady_max >= 250.0) else "warning"
                target_list = blockers if sev == "blocker" else warnings
                target_list.append(
                    {
                        "category": "perf_leak",
                        "severity": sev,
                        "signature": "perf_leak:steady_state_hitch",
                        "summary": (
                            f"Unattributed steady-state hitches: {steady_cnt} frame(s) "
                            f"(max {steady_max:.1f}ms). {hitch_attribution.get('summary', '')}{culprit_suffix}"
                        ),
                    }
                )
            if action_cnt > 0:
                steps_txt = ", ".join((hitch_attribution.get("actionSteps") or [])[:5])
                warnings.append(
                    {
                        "category": "perf_leak",
                        "severity": "warning",
                        "signature": "perf_leak:action_hitch",
                        "summary": f"Action-triggered hitches ({action_cnt} frame(s)): {steps_txt}",
                    }
                )

    for f in findings:
        sev = str(f.get("severity", "warning"))
        sig = str(f.get("signature", ""))
        if sig == "perf_leak:frame_hitch_gt100ms" and hitch_attribution.get("available"):
            f["attributionSummary"] = hitch_attribution.get("summary", "")
            h_counts = hitch_attribution.get("counts") or {}
            if int(h_counts.get("steady_state") or 0) == 0:
                f["attributedOnly"] = True
                continue
        if sev == "blocker":
            blockers.append(f)
        elif sev == "warning":
            warnings.append(f)

    resolved_journal = Path(journal_path).expanduser() if journal_path else None
    j_blockers, j_warnings = _collect_journal_audit_signals(
        resolved_journal,
        progress_samples=progress_samples,
        stall_threshold_sec=stall_threshold_sec,
    )
    blockers.extend(j_blockers)
    warnings.extend(j_warnings)

    return {
        "passed": len(blockers) == 0,
        "blockerCount": len(blockers),
        "warningCount": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
        "uiAudit": ui_audit,
        "uiUxAudit": ui_ux_audit,
        "copyHygieneAudit": copy_hygiene_audit,
        "pixelAudit": pixel_audit,
        "boundsAudit": bounds_audit,
        "telemetry": telemetry_raw,
        "hitchAttribution": hitch_attribution,
        "profilerAttribution": profiler_attribution,
        "findings": findings,
        "framePath": frame_path_str,
    }
