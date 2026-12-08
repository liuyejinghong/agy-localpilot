"""Tier-0.5 Gemini Decision 1 visual slot classifier and video/visual pre-gate (pure stdlib + lazy SDK).

Provides:
  - `classify_aesthetic_frames`: Isolated per-frame visual classification for `aesthetic-pack`
    (scene role, outdoor lighting/weather, visual stability) with bounded parallelism.
  - `run_clip_gate`: Zero-spoiler native MP4 (or storyboard fallback) Layer D physical-causality pre-gate.
  - `run_visual_gate`: Isolated per-frame semantic visual/UI redline pre-gate for screenshots or packs.
  - `run_decision_gate`: Unified dispatcher supporting `--preset auto|clip-plausibility|visual-redlines`.
"""

from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from .media_utils import is_clean_image as _is_clean_image

DECISION_GATE_SCHEMA = "localpilot.decision_gate.v1"

_VIDEO_EXTS = frozenset({".mp4", ".mov", ".webm", ".avi", ".mpeg", ".mpg", ".wmv", ".flv", ".3gp"})

FRAME_CLASSIFIER_QUESTIONS: dict[str, Any] = {
    "scene_role": {
        "type": "choice",
        "instructions": "Classify the primary UI or screen state visible in this single game frame.",
        "criteria": {
            "build_or_placement": "Active building placement preview, blueprint ghost, construction shelf, or bottom build dock interaction.",
            "entity_inspector": "Focused inspector card or side panel showing details/actions for a selected mine, building, rover, or map entity.",
            "gameplay_hud": "Normal active 3D gameplay view with main HUD visible and no full-screen modal dialog blocking the scene.",
            "mgmt_materials": "Large management modal focused on inventory, materials, cargo, resource stocks, or supply pools.",
            "mgmt_research": "Large management modal focused on technology tree, research nodes, firmware upgrades, or unlocks.",
            "mgmt_works": "Large management modal focused on engineering jobs, construction tasks, work queue, or vehicle fleet dispatch.",
            "other": "Blank loading screen, transition fade, or screen state not matching any other option.",
            "pause_or_system_modal": "Pause menu, Escape system dialog, settings screen, or quit/exit confirmation overlay blocking gameplay.",
            "title_screen": "Main title screen, entry menu, or save-slot selection screen before entering live gameplay.",
        },
    },
    "lighting": {
        "type": "choice",
        "instructions": "Classify the outdoor 3D world lighting and weather atmosphere visible in this frame.",
        "criteria": {
            "day_clear": "Bright daytime sunlight with clear terrain visibility and no heavy airborne dust haze.",
            "day_storm": "Lit daytime or sunlit scene with heavy dust storm, dense ochre/orange haze, blowing wind streaks, or storm atmosphere.",
            "dusk_or_dawn": "Low-angle sunset, sunrise, or twilight transitional lighting with warm horizon or blue dusk tint.",
            "night": "Dark nighttime 3D scene with deep shadows, artificial lights, or dark starry sky.",
            "not_applicable": "Full-screen opaque menu, title screen, or modal where outdoor 3D world lighting is not clearly visible.",
        },
    },
    "settled": {
        "type": "noul",
        "instructions": "Is this frame visually settled and crisp (not a black loading screen, not mid-fade transition, and not severely blurred or blank)?",
    },
}

CLIP_PLAUSIBILITY_QUESTIONS: dict[str, Any] = {
    "instant_pop_in": {
        "type": "noul",
        "instructions": "Does any building, structure, or large object suddenly appear or complete instantaneously between moments without a visible progressive construction or delivery process?",
    },
    "actor_teleportation": {
        "type": "noul",
        "instructions": "Does any vehicle, rover, worker, or character abruptly teleport, snap across distance, or vanish and reappear discontinuously?",
    },
    "floating_or_ungrounded": {
        "type": "noul",
        "instructions": "Is any ground vehicle, building, or prop visibly hovering above the terrain or detached from the ground surface where it should rest?",
    },
    "severe_clipping": {
        "type": "noul",
        "instructions": "Do any solid 3D objects, vehicles, or structures visibly pass through or interpenetrate each other unrealistically?",
    },
    "tether_or_beam_misaligned": {
        "type": "noul",
        "instructions": "Is any laser, construction beam, tether, or effect visibly aimed at empty space or misaligned from its intended target object?",
    },
    "missing_causal_feedback": {
        "type": "noul",
        "instructions": "When a player click, command, or interaction appears to occur in the clip, does the scene fail to show any visible responsive feedback or state change?",
    },
    "visual_glitch_or_flicker": {
        "type": "noul",
        "instructions": "Does the clip exhibit severe rendering artifacts such as bright magenta missing textures, Z-fighting flicker, black screen flashes, or frozen corrupted frames?",
    },
    "hud_world_mismatch": {
        "type": "noul",
        "instructions": "Do visible HUD progress indicators, icons, or status counters clearly contradict what is visibly happening in the 3D scene?",
    },
    "physical_plausibility_score": {
        "type": "score",
        "instructions": "Rate the overall physical causality and motion plausibility observed in this gameplay clip.",
        "criteria": [
            "Severe immersion-breaking causal break (instant pop-in, teleportation, or major clipping).",
            "Noticeable spatial grounding, contact, or continuity flaws.",
            "Mostly grounded with only minor genre-acceptable tactical abstractions.",
            "Coherent, grounded physical cause-and-effect and smooth motion throughout.",
        ],
    },
    "visual_clarity_score": {
        "type": "score",
        "instructions": "Rate how clearly the key gameplay action and feedback can be visually verified in this clip.",
        "criteria": [
            "Unreadable, corrupted, severely occluded, or too dark to judge.",
            "Partial occlusion or low clarity makes cause-and-effect uncertain.",
            "Clear enough to verify the primary action and resulting feedback.",
            "Crisp, unobstructed view of action, actors, and feedback throughout.",
        ],
    },
}

VISUAL_REDLINE_QUESTIONS: dict[str, Any] = {
    "text_clipping_or_overlap": {
        "type": "noul",
        "instructions": "Is any UI text visibly truncated, cut off by container borders, or overlapping adjacent text, icons, or progress-bar dividers?",
    },
    "missing_texture_or_corrupt": {
        "type": "noul",
        "instructions": "Does the frame show bright magenta missing textures, a solid black void screen, extreme white blowout, or broken shader corruption?",
    },
    "terrain_seam_or_zfighting": {
        "type": "noul",
        "instructions": "Are there visible hard terrain tile seams, UV/normal breaks, floating base collars, or Z-fighting stripes on the 3D environment?",
    },
    "hud_prose_wall": {
        "type": "noul",
        "instructions": "Are long multi-sentence prose paragraphs permanently cluttering the live gameplay HUD instead of concise numbers, labels, or icons?",
    },
    "ai_slop_chrome": {
        "type": "noul",
        "instructions": "Does the UI look like generic SaaS web-dashboard slop (pricing-card chrome, green online status dots, oversized bright yellow CTAs, or clashing mixed 2D/3D icon styles)?",
    },
    "unexplained_ground_visuals": {
        "type": "noul",
        "instructions": "Are there cluttered, D-clipped, or unexplained ground rings, overlays, or lines that obscure the 3D playfield?",
    },
    "poor_lighting_readability": {
        "type": "noul",
        "instructions": "Is the scene too dark, washed out, or low-contrast to clearly distinguish terrain, structures, and HUD elements?",
    },
    "duplicate_or_dead_controls": {
        "type": "noul",
        "instructions": "Are there visibly duplicated disabled buttons or unresolved placeholder strings like '--', 'TODO', or 'null' in the UI?",
    },
    "web_dashboard_table_slop": {
        "type": "noul",
        "instructions": "Does a build catalog, storage inventory, or entity inspector panel resemble a plain text-heavy admin table or web form (walls of text rows lacking game thumbnails, resource chips, or diegetic gauges)?",
    },
    "missing_active_button_state": {
        "type": "noul",
        "instructions": "In a visible multi-option mode bar, speed bar, or power tier switch, is the currently active selection indistinguishable from inactive options?",
    },
    "stale_modal_tab_highlight": {
        "type": "noul",
        "instructions": "While no management modal is open over the 3D scene, does a bottom-dock tab (such as Research, Materials, or Works) still show a bright selected highlight border as if its window were open?",
    },
    "control_manual_prose": {
        "type": "noul",
        "instructions": "Are explanatory tutorial/manual prose sentences ('currently in manual mode; click above...') printed directly underneath switches or buttons inside an inspector or management card?",
    },
    "procedural_placeholder_geometry": {
        "type": "noul",
        "instructions": "Does the 3D scene show crude untextured primitive box fences, glowing flat placeholder bars, or blocky gray-box props clipping through terrain or rocks?",
    },
    "contradictory_or_negative_zero_metrics": {
        "type": "noul",
        "instructions": "Does the HUD display obviously contradictory metrics, broken negative-zero formatting like '-0', or an illogical status mismatch between adjacent bars?",
    },
    "ui_visual_quality_score": {
        "type": "score",
        "instructions": "Rate the overall visual polish, UI legibility, and rendering cleanliness of this game screenshot.",
        "criteria": [
            "Severe visual or UI breakage (clipping, overlap, corruption, or unreadable layout).",
            "Noticeable visual clutter, contrast, or polish defects that need fixing.",
            "Clean and functional with only minor polish opportunities.",
            "Crisp, cohesive, legible, and free of visible UI or rendering defects.",
        ],
    },
    "game_craft_authenticity_score": {
        "type": "score",
        "instructions": "Rate how authentic and crafted this screenshot looks as a commercial sci-fi strategy game rather than a prototype web dashboard.",
        "criteria": [
            "Feels like a web admin panel or gray-box prototype with procedural props and manual prose.",
            "Usable functionality but noticeably text-heavy, web-form-like, or uneven.",
            "Credible strategy game UI/3D presentation with minor rough edges.",
            "Cohesive, crafted, iconic game presentation.",
        ],
    },
}

REFERENCE_ANCHOR_QUESTIONS: dict[str, Any] = {
    "deviates_from_reference_style": {
        "type": "noul",
        "instructions": "Compared against the supplied reference style/design anchor(s), does the candidate frame visibly break style consistency, lighting readability, material lookdev, or UI craft standards?",
    },
    "reference_consistency_score": {
        "type": "score",
        "instructions": "Rate how faithfully the candidate frame matches the quality and visual language of the reference anchor(s).",
        "criteria": [
            "Major mismatch or visual regression compared to reference.",
            "Noticeable drift in tone, contrast, materials, or UI craft.",
            "Generally aligned with only minor polish gaps.",
            "Strongly aligned with the reference bar.",
        ],
    },
}

ACTION_FEEDBACK_QUESTIONS: dict[str, Any] = {
    "silent_no_response": {
        "type": "noul",
        "instructions": "Compare BEFORE (first image) and AFTER (second image) for the described player action: did the screen, camera, HUD, and controls remain virtually unchanged as if the input were ignored?",
    },
    "unexplained_ui_disappearance": {
        "type": "noul",
        "instructions": "Did the action cause side panels or primary HUD elements to abruptly vanish into a mostly empty viewport without displaying a clear active-tool banner or exit prompt?",
    },
    "silent_blocked_interaction": {
        "type": "noul",
        "instructions": "Did the player activate an interactive-looking control that silently failed to switch state without showing any warning, disabled cue, or prerequisite hint?",
    },
    "preview_outcome_contradiction": {
        "type": "noul",
        "instructions": "Does the AFTER state visibly contradict a promise, connection line, valid indicator, or metric shown in BEFORE (e.g., green connected preview followed by disconnected error)?",
    },
    "unexpected_error_or_corrupt_state": {
        "type": "noul",
        "instructions": "Did the action produce broken overlapping modals, error strings, stale selection highlights, or unintended button position shifts making follow-up clicks miss?",
    },
    "feedback_clarity_score": {
        "type": "score",
        "instructions": "Rate how clearly the UI and 3D world communicate the result of the player's action between BEFORE and AFTER.",
        "criteria": [
            "Zero feedback, confusing panel disappearance, or misleading silent failure.",
            "Ambiguous or delayed response requiring guesswork.",
            "Clear visual response with minor polish opportunities.",
            "Immediate, unmistakable object->action->feedback clarity.",
        ],
    },
    "state_consistency_score": {
        "type": "score",
        "instructions": "Rate logical consistency between BEFORE promises/cues and AFTER resulting state.",
        "criteria": [
            "Direct contradiction between preview/button affordance and resulting state.",
            "Partial mismatch or confusing mode label.",
            "Consistent aside from minor cosmetic discrepancy.",
            "Fully self-consistent from preview/cue to outcome.",
        ],
    },
}

PACING_FLOW_QUESTIONS: dict[str, Any] = {
    "prolonged_dead_wait": {
        "type": "noul",
        "instructions": "Does the gameplay sequence contain extended stretches of passive waiting with virtually nothing meaningful for the player to decide, build, optimize, or manage?",
    },
    "stuck_progress_indicator": {
        "type": "noul",
        "instructions": "Does a task, construction, or mining progress indicator remain visibly stalled (e.g., stuck at 100% or unmoving) across the sequence without resolving?",
    },
    "early_resource_oversupply_idle": {
        "type": "noul",
        "instructions": "Do idle vehicles/workers or abundant surplus power/resources leave the player without genuine scarcity tension or interesting allocation trade-offs?",
    },
    "missing_tension_or_stakes": {
        "type": "noul",
        "instructions": "Does the sequence feel like consequence-free timer watching lacking clear milestone stakes or risk-reward urgency?",
    },
    "repetitive_unresponsive_ui_loop": {
        "type": "noul",
        "instructions": "Does the player appear stuck hunting through unclear controls, blocked placement zones, or unresponsive camera/menu actions?",
    },
    "core_loop_tension_score": {
        "type": "score",
        "instructions": "Rate the moment-to-moment strategic tension and purposeful decision-making visible in this gameplay sequence.",
        "criteria": [
            "Flat/idle waiting or severe mechanic stall with no real decisions.",
            "Low urgency or quickly solved scarcity leaving long flat stretches.",
            "Solid strategic trade-offs with occasional lulls.",
            "Compelling continuous risk-reward pressure and rewarding choices.",
        ],
    },
    "pacing_engagement_score": {
        "type": "score",
        "instructions": "Rate overall gameplay pacing and engagement across the observed clip.",
        "criteria": [
            "Tedious dead wait, broken stalls, or frustrating UI friction.",
            "Pacing drops noticeably between milestones.",
            "Steady engaging flow with minor wait pockets.",
            "Crisp, rewarding cadence throughout.",
        ],
    },
    "feedback_responsiveness_score": {
        "type": "score",
        "instructions": "Rate how clearly the world and HUD communicate active progress, bottlenecks, and payoffs during the sequence.",
        "criteria": [
            "Static bars or cryptic pauses leave progress unreadable.",
            "Delayed or sparse feedback during wait windows.",
            "Clear operational status across HUD and 3D actors.",
            "Rich diegetic and HUD causality keeps every moment readable.",
        ],
    },
}

_CLIP_DEFECT_KEYS = tuple(k for k, v in CLIP_PLAUSIBILITY_QUESTIONS.items() if v["type"] == "noul")
_VISUAL_DEFECT_KEYS = tuple(k for k, v in VISUAL_REDLINE_QUESTIONS.items() if v["type"] == "noul")
_REFERENCE_DEFECT_KEYS = tuple(k for k, v in REFERENCE_ANCHOR_QUESTIONS.items() if v["type"] == "noul")
_ACTION_FEEDBACK_DEFECT_KEYS = tuple(k for k, v in ACTION_FEEDBACK_QUESTIONS.items() if v["type"] == "noul")
_PACING_FLOW_DEFECT_KEYS = tuple(k for k, v in PACING_FLOW_QUESTIONS.items() if v["type"] == "noul")


def _get_default_engine() -> Any:
    from ..decision.cloud_gemini import GeminiCloudDecisionEngine

    return GeminiCloudDecisionEngine()


def _is_safety_blocked_error(exc: Exception) -> bool:
    from ..decision.cloud_gemini import DecisionSafetyBlockedError

    return isinstance(exc, DecisionSafetyBlockedError)


def _select_candidate_indices(records: Sequence[dict[str, Any]], max_candidates: int) -> list[int]:
    n = len(records)
    cap = max(1, int(max_candidates))
    if n <= cap:
        return list(range(n))

    chosen: set[int] = {0, n - 1}
    prev_phase = str(records[0].get("phase") or "").strip().lower()
    for i in range(1, n - 1):
        ph = str(records[i].get("phase") or "").strip().lower()
        if ph and ph != prev_phase:
            chosen.add(i)
            if i - 1 >= 0:
                chosen.add(i - 1)
            prev_phase = ph
        if len(chosen) >= cap:
            break

    if len(chosen) < cap:
        remaining = [i for i in range(n) if i not in chosen]
        need = cap - len(chosen)
        stride = max(1, len(remaining) // max(1, need))
        for idx in remaining[::stride]:
            chosen.add(idx)
            if len(chosen) >= cap:
                break
        for idx in remaining:
            if len(chosen) >= cap:
                break
            chosen.add(idx)

    return sorted(chosen)[:cap]


def classify_aesthetic_frames(
    records: Sequence[dict[str, Any]],
    *,
    engine: Any | None = None,
    max_candidates: int = 24,
    resolution: str = "low",
    max_workers: int = 4,
) -> dict[str, Any]:
    """Classify candidate screenshots via isolated per-frame Gemini Decision 1 calls."""
    eng = engine if engine is not None else _get_default_engine()
    indices = _select_candidate_indices(records, max_candidates)
    workers = max(1, min(8, int(max_workers)))

    by_path: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    total_tokens = 0
    total_cost = 0.0
    model_used = getattr(eng, "model_id", "gemini-decision-1")

    def _classify_one(rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        p = Path(rec["path"]).expanduser().resolve()
        resp = eng.decide_multimodal(
            input_blocks=[{"type": "image", "path": str(p), "resolution": resolution}],
            questions=FRAME_CLASSIFIER_QUESTIONS,
        )
        answers = resp.get("answers") or {}
        role_ans = answers.get("scene_role") or {}
        light_ans = answers.get("lighting") or {}
        settled_ans = answers.get("settled") or {}
        usage = resp.get("usage") or {}
        return str(p), {
            "sceneRole": str(role_ans.get("choice") or "other"),
            "sceneRoleConfidence": round(float(role_ans.get("confidence", 0.0)), 4),
            "lighting": str(light_ans.get("choice") or "not_applicable"),
            "lightingConfidence": round(float(light_ans.get("confidence", 0.0)), 4),
            "settledProb": round(float(settled_ans.get("noul", 0.5)), 4),
            "settledConfidence": round(float(settled_ans.get("confidence", 0.0)), 4),
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 2),
            "inputTokens": int(usage.get("total_input_tokens", 0) or 0),
            "estimatedCostUsd": float(resp.get("estimated_cost_usd", 0.0) or 0.0),
            "model": str(resp.get("model") or model_used),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_classify_one, records[i]): records[i] for i in indices}
        for fut in as_completed(future_map):
            rec = future_map[fut]
            p_str = str(Path(rec["path"]).expanduser().resolve())
            try:
                key, item = fut.result()
                total_tokens += item.pop("inputTokens", 0)
                total_cost += item.pop("estimatedCostUsd", 0.0)
                model_used = item.pop("model", model_used)
                by_path[key] = item
            except Exception as exc:
                errors.append({"path": p_str, "error": str(exc)})

    return {
        "model": model_used,
        "resolution": resolution,
        "candidateCount": len(indices),
        "classifiedCount": len(by_path),
        "errorCount": len(errors),
        "errors": errors,
        "totalInputTokens": total_tokens,
        "estimatedCostUsd": round(total_cost, 8),
        "byPath": by_path,
    }


def _evaluate_defect_checks(
    answers: dict[str, Any],
    defect_keys: Sequence[str],
    *,
    defect_threshold: float,
    min_confidence: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    flagged: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    for key in defect_keys:
        ans = answers.get(key)
        if not isinstance(ans, dict):
            continue
        prob = round(float(ans.get("noul", 0.0)), 4)
        conf = round(float(ans.get("confidence", 0.0)), 4)
        if prob >= defect_threshold:
            flagged.append({"check": key, "probability": prob, "confidence": conf})
        elif conf < min_confidence:
            uncertain.append({"check": key, "probability": prob, "confidence": conf})
    flagged.sort(key=lambda x: (-x["probability"], x["check"]))
    uncertain.sort(key=lambda x: (x["confidence"], x["check"]))
    return flagged, uncertain


def _resolve_clip_inputs(
    target: Path | str,
    *,
    resolution: str,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Resolve MP4 / clip_*_meta.json / image target into zero-spoiler input blocks."""
    p = Path(target).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Clip target not found: {p}")

    ext = p.suffix.lower()
    if ext == ".json":
        meta = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Expected JSON object in clip meta file: {p}")
        cadence_parts: list[str] = []
        if meta.get("actualDurationSec") is not None:
            cadence_parts.append(f"duration={meta['actualDurationSec']}s")
        if meta.get("actualFps") is not None:
            cadence_parts.append(f"fps={meta['actualFps']}")
        if meta.get("frameCount") is not None:
            cadence_parts.append(f"frames={meta['frameCount']}")
        if meta.get("shownMaxGapSec") is not None:
            cadence_parts.append(f"max_frame_gap={meta['shownMaxGapSec']}s")
        cadence_line = f"\nCapture cadence: {', '.join(cadence_parts)}." if cadence_parts else ""
        neutral_text = f"Evaluate this chronological gameplay clip strictly from visible evidence.{cadence_line}"

        mp4_raw = str(meta.get("mp4Path") or "").strip()
        mp4_path = Path(mp4_raw).expanduser().resolve() if mp4_raw else None
        if mp4_path is not None and mp4_path.is_file():
            blocks = [
                {"type": "text", "text": neutral_text},
                {"type": "video", "path": str(mp4_path), "resolution": resolution},
            ]
            return "native_video", blocks, {"sourceMeta": str(p), "resolvedMedia": [str(mp4_path)]}

        # Fallback to full + ROI storyboards when --no-mp4 was used
        storyboards: list[Path] = []
        for key in ("filmstripPath", "roiFilmstripPath"):
            raw = str(meta.get(key) or "").strip()
            if raw:
                sp = Path(raw).expanduser().resolve()
                if sp.is_file():
                    storyboards.append(sp)
        if not storyboards:
            raise FileNotFoundError(f"Neither mp4Path nor storyboard filmstrips exist in {p}")
        img_res = "high" if resolution in ("low", "medium") else resolution
        blocks = [{"type": "text", "text": neutral_text}]
        for sp in storyboards:
            blocks.append({"type": "image", "path": str(sp), "resolution": img_res})
        return "storyboard_fallback", blocks, {"sourceMeta": str(p), "resolvedMedia": [str(s) for s in storyboards]}

    neutral_text = "Evaluate this chronological gameplay clip strictly from visible evidence."
    if ext in _VIDEO_EXTS:
        blocks = [
            {"type": "text", "text": neutral_text},
            {"type": "video", "path": str(p), "resolution": resolution},
        ]
        return "native_video", blocks, {"resolvedMedia": [str(p)]}

    if _is_clean_image(p):
        blocks = [
            {"type": "text", "text": neutral_text},
            {"type": "image", "path": str(p), "resolution": resolution},
        ]
        return "image_fallback", blocks, {"resolvedMedia": [str(p)]}

    raise ValueError(f"Unsupported clip gate target: {p}")


def _write_gate_report(report: dict[str, Any], out_dir: Path | str | None) -> dict[str, Any]:
    if out_dir is None:
        report["reportPath"] = ""
        return report
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rp = out_root / "decision_gate_report.json"
    report["reportPath"] = str(rp)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def run_clip_gate(
    target: Path | str,
    *,
    engine: Any | None = None,
    resolution: str = "medium",
    defect_threshold: float = 0.65,
    min_confidence: float = 0.70,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Tier-0.5 zero-spoiler Layer D physical-causality pre-gate on a clip MP4 or meta JSON."""
    input_mode, blocks, resolve_info = _resolve_clip_inputs(target, resolution=resolution)
    media_preview = [
        {"type": b["type"], "path": b.get("path", ""), "resolution": b.get("resolution", "")}
        for b in blocks
        if b.get("type") != "text"
    ]
    if dry_run:
        return _write_gate_report(
            {
                "schema": DECISION_GATE_SCHEMA,
                "ok": True,
                "dryRun": True,
                "preset": "clip-plausibility",
                "target": str(Path(target).expanduser().resolve()),
                "inputMode": input_mode,
                "mediaBlocks": media_preview,
                "questionCount": len(CLIP_PLAUSIBILITY_QUESTIONS),
                "questionIds": list(CLIP_PLAUSIBILITY_QUESTIONS.keys()),
                "skipDeepCritique": False,
                "decision": "dry_run",
                **resolve_info,
            },
            out_dir,
        )

    eng = engine if engine is not None else _get_default_engine()
    try:
        resp = eng.decide_multimodal(input_blocks=blocks, questions=CLIP_PLAUSIBILITY_QUESTIONS)
    except Exception as exc:
        if _is_safety_blocked_error(exc):
            return _write_gate_report(
                {
                    "schema": DECISION_GATE_SCHEMA,
                    "ok": True,
                    "preset": "clip-plausibility",
                    "target": str(Path(target).expanduser().resolve()),
                    "inputMode": input_mode,
                    "decision": "escalate_safety_blocked",
                    "skipDeepCritique": False,
                    "reason": f"Gemini Decisions API 安全过滤拦截（{getattr(exc, 'code', 'safety')}），需人工或深度盲审复核。",
                    "flaggedDefects": [],
                    "uncertainChecks": [],
                    **resolve_info,
                },
                out_dir,
            )
        raise

    answers = resp.get("answers") or {}
    flagged, uncertain = _evaluate_defect_checks(
        answers, _CLIP_DEFECT_KEYS, defect_threshold=defect_threshold, min_confidence=min_confidence
    )
    plaus_score = round(float((answers.get("physical_plausibility_score") or {}).get("score", 0.0)), 4)
    clarity_score = round(float((answers.get("visual_clarity_score") or {}).get("score", 0.0)), 4)

    if flagged or plaus_score < 1.8:
        decision = "escalate_defect_detected"
        skip_deep = False
        top_names = ", ".join(f"{d['check']}({d['probability']:.2f})" for d in flagged[:3])
        reason = (
            f"检出疑似物理因果/动态缺陷 [{top_names or f'plausibility={plaus_score:.2f}'}]，"
            "请运行 `play critique --preset diegetic-plausibility` 或 Opus 5.5 做深度归因。"
        )
    elif uncertain or clarity_score < 1.5 or plaus_score < 2.2:
        decision = "escalate_low_confidence"
        skip_deep = False
        reason = (
            f"未命中硬缺陷，但置信度/清晰度偏低（plausibility={plaus_score:.2f}, clarity={clarity_score:.2f}, "
            f"uncertain={len(uncertain)}），建议升级深度盲审复核。"
        )
    else:
        decision = "pass_skip_deep_critique"
        skip_deep = True
        reason = (
            f"全部 {len(_CLIP_DEFECT_KEYS)} 项物理因果探针高置信度通过"
            f"（plausibility={plaus_score:.2f}/3.0, clarity={clarity_score:.2f}/3.0），常规迭代可跳过昂贵深度盲审。"
        )

    usage = resp.get("usage") or {}
    return _write_gate_report(
        {
            "schema": DECISION_GATE_SCHEMA,
            "ok": True,
            "preset": "clip-plausibility",
            "target": str(Path(target).expanduser().resolve()),
            "inputMode": input_mode,
            "model": str(resp.get("model") or getattr(eng, "model_id", "gemini-decision-1")),
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 2),
            "inputTokens": int(usage.get("total_input_tokens", 0) or 0),
            "estimatedCostUsd": float(resp.get("estimated_cost_usd", 0.0) or 0.0),
            "physicalPlausibilityScore": plaus_score,
            "visualClarityScore": clarity_score,
            "defectThreshold": float(defect_threshold),
            "minConfidence": float(min_confidence),
            "flaggedDefects": flagged,
            "uncertainChecks": uncertain,
            "skipDeepCritique": skip_deep,
            "decision": decision,
            "reason": reason,
            "answers": answers,
            **resolve_info,
        },
        out_dir,
    )


def _collect_visual_gate_images(targets: Sequence[Path | str]) -> list[Path]:
    images: list[Path] = []
    seen: set[Path] = set()

    def _push(p: Path) -> None:
        rp = p.expanduser().resolve()
        if rp not in seen and _is_clean_image(rp):
            seen.add(rp)
            images.append(rp)

    for raw in targets:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Visual gate target not found: {p}")
        if p.is_dir():
            manifest_path = p / "manifest.json"
            if manifest_path.is_file():
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                for item in (data.get("frames") or []):
                    if isinstance(item, dict) and item.get("packedPath"):
                        _push(Path(str(item["packedPath"])))
            else:
                for child in sorted(p.iterdir()):
                    _push(child)
        elif p.is_file():
            _push(p)

    if not images:
        raise ValueError("No valid clean image frames found for visual-redlines gate")
    return images


def run_visual_gate(
    targets: Sequence[Path | str],
    *,
    engine: Any | None = None,
    resolution: str = "high",
    defect_threshold: float = 0.65,
    min_confidence: float = 0.70,
    max_workers: int = 4,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
    reference_paths: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Run Tier-0.5 isolated per-frame semantic visual/UI redline pre-gate."""
    images = _collect_visual_gate_images(targets)
    refs: list[Path] = []
    for raw_ref in reference_paths or ():
        rp = Path(raw_ref).expanduser().resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Reference anchor file not found: {rp}")
        refs.append(rp)

    questions = dict(VISUAL_REDLINE_QUESTIONS)
    defect_keys = list(_VISUAL_DEFECT_KEYS)
    if refs:
        questions.update(REFERENCE_ANCHOR_QUESTIONS)
        defect_keys.extend(_REFERENCE_DEFECT_KEYS)

    if dry_run:
        return _write_gate_report(
            {
                "schema": DECISION_GATE_SCHEMA,
                "ok": True,
                "dryRun": True,
                "preset": "visual-redlines",
                "frameCount": len(images),
                "frames": [str(p) for p in images],
                "referenceCount": len(refs),
                "references": [str(p) for p in refs],
                "resolution": resolution,
                "questionCount": len(questions),
                "questionIds": list(questions.keys()),
                "skipDeepCritique": False,
                "decision": "dry_run",
            },
            out_dir,
        )

    eng = engine if engine is not None else _get_default_engine()
    workers = max(1, min(8, int(max_workers)))

    def _eval_one(img_path: Path) -> dict[str, Any]:
        if refs:
            blocks: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        "First come visual style/design reference anchor(s). "
                        "Evaluate ONLY the final candidate screenshot strictly from visible evidence."
                    ),
                }
            ]
            for rp in refs:
                blk_type = "document" if rp.suffix.lower() == ".pdf" else "image"
                blk: dict[str, Any] = {"type": blk_type, "path": str(rp)}
                if blk_type == "image":
                    blk["resolution"] = "medium"
                blocks.append(blk)
            blocks.append({"type": "text", "text": "Candidate game screenshot:"})
            blocks.append({"type": "image", "path": str(img_path), "resolution": resolution})
        else:
            blocks = [
                {"type": "text", "text": "Evaluate this game screenshot strictly from visible evidence."},
                {"type": "image", "path": str(img_path), "resolution": resolution},
            ]
        try:
            resp = eng.decide_multimodal(input_blocks=blocks, questions=questions)
        except Exception as exc:
            if _is_safety_blocked_error(exc):
                return {
                    "framePath": str(img_path),
                    "decision": "escalate_safety_blocked",
                    "flaggedDefects": [],
                    "uncertainChecks": [],
                    "uiVisualQualityScore": 0.0,
                    "inputTokens": 0,
                    "estimatedCostUsd": 0.0,
                    "safetyCode": getattr(exc, "code", "safety"),
                }
            raise

        answers = resp.get("answers") or {}
        flagged, uncertain = _evaluate_defect_checks(
            answers, defect_keys, defect_threshold=defect_threshold, min_confidence=min_confidence
        )
        qual = round(float((answers.get("ui_visual_quality_score") or {}).get("score", 0.0)), 4)
        craft = (
            round(float((answers.get("game_craft_authenticity_score") or {}).get("score", 0.0)), 4)
            if isinstance(answers.get("game_craft_authenticity_score"), dict)
            else None
        )
        ref_score = (
            round(float((answers.get("reference_consistency_score") or {}).get("score", 0.0)), 4)
            if refs and isinstance(answers.get("reference_consistency_score"), dict)
            else None
        )
        if flagged or qual < 1.6:
            f_dec = "escalate_defect_detected"
        elif uncertain or qual < 2.0:
            f_dec = "escalate_low_confidence"
        else:
            f_dec = "pass_skip_deep_critique"

        usage = resp.get("usage") or {}
        item_out: dict[str, Any] = {
            "framePath": str(img_path),
            "decision": f_dec,
            "uiVisualQualityScore": qual,
            "flaggedDefects": flagged,
            "uncertainChecks": uncertain,
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 2),
            "inputTokens": int(usage.get("total_input_tokens", 0) or 0),
            "estimatedCostUsd": float(resp.get("estimated_cost_usd", 0.0) or 0.0),
            "model": str(resp.get("model") or getattr(eng, "model_id", "gemini-decision-1")),
        }
        if craft is not None:
            item_out["gameCraftAuthenticityScore"] = craft
        if ref_score is not None:
            item_out["referenceConsistencyScore"] = ref_score
        return item_out

    ordered_results: list[dict[str, Any] | None] = [None] * len(images)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_eval_one, img): idx for idx, img in enumerate(images)}
        for fut in as_completed(future_map):
            ordered_results[future_map[fut]] = fut.result()

    frame_results = [r for r in ordered_results if r is not None]
    total_tokens = sum(int(r.get("inputTokens", 0)) for r in frame_results)
    total_cost = round(sum(float(r.get("estimatedCostUsd", 0.0)) for r in frame_results), 8)
    model_used = next((r.get("model") for r in frame_results if r.get("model")), getattr(eng, "model_id", "gemini-decision-1"))

    defect_frames = [r for r in frame_results if r["decision"] == "escalate_defect_detected"]
    safety_frames = [r for r in frame_results if r["decision"] == "escalate_safety_blocked"]
    low_conf_frames = [r for r in frame_results if r["decision"] == "escalate_low_confidence"]

    if defect_frames:
        decision = "escalate_defect_detected"
        skip_deep = False
        reason = f"在 {len(defect_frames)}/{len(frame_results)} 张截图中检出视觉/UI 红线缺陷，需送入 Opus 5.5 或 agy-pi 深度盲审。"
    elif safety_frames:
        decision = "escalate_safety_blocked"
        skip_deep = False
        reason = f"{len(safety_frames)}/{len(frame_results)} 张截图触发安全过滤拦截，需人工或深度盲审复核。"
    elif low_conf_frames:
        decision = "escalate_low_confidence"
        skip_deep = False
        reason = f"{len(low_conf_frames)}/{len(frame_results)} 张截图存在低置信度红线判定，建议升级深度盲审复核。"
    else:
        decision = "pass_skip_deep_critique"
        skip_deep = True
        reason = f"全部 {len(frame_results)} 张截图通过 {len(_VISUAL_DEFECT_KEYS)} 项视觉/UI 红线高置信度检查，常规迭代可跳过昂贵深度盲审。"

    return _write_gate_report(
        {
            "schema": DECISION_GATE_SCHEMA,
            "ok": True,
            "preset": "visual-redlines",
            "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": model_used,
            "resolution": resolution,
            "frameCount": len(frame_results),
            "defectFrameCount": len(defect_frames),
            "safetyBlockedCount": len(safety_frames),
            "lowConfidenceCount": len(low_conf_frames),
            "totalInputTokens": total_tokens,
            "estimatedCostUsd": total_cost,
            "defectThreshold": float(defect_threshold),
            "minConfidence": float(min_confidence),
            "referenceCount": len(refs),
            "references": [str(p) for p in refs],
            "skipDeepCritique": skip_deep,
            "decision": decision,
            "reason": reason,
            "frames": frame_results,
        },
        out_dir,
    )


def run_action_feedback_gate(
    before_target: Path | str,
    after_target: Path | str | None = None,
    *,
    action_desc: str = "",
    engine: Any | None = None,
    resolution: str = "high",
    defect_threshold: float = 0.65,
    min_confidence: float = 0.70,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate BEFORE/AFTER frames for silent failures, panel disappearance, or preview-outcome contradiction."""
    p1 = Path(before_target).expanduser().resolve()
    resolved_desc = (action_desc or "").strip()
    if p1.suffix.lower() == ".json" and after_target is None:
        meta = json.loads(p1.read_text(encoding="utf-8"))
        before_p = Path(str(meta["beforePath"])).expanduser().resolve()
        after_p = Path(str(meta["afterPath"])).expanduser().resolve()
        resolved_desc = resolved_desc or str(meta.get("actionDesc") or "")
    else:
        if after_target is None:
            raise ValueError("action-feedback gate requires BEFORE and AFTER image paths (or a JSON pair manifest)")
        before_p = p1
        after_p = Path(after_target).expanduser().resolve()

    if not _is_clean_image(before_p):
        raise FileNotFoundError(f"BEFORE image not found or invalid: {before_p}")
    if not _is_clean_image(after_p):
        raise FileNotFoundError(f"AFTER image not found or invalid: {after_p}")

    desc_line = resolved_desc or "Player performed an input action between BEFORE and AFTER."
    blocks = [
        {"type": "text", "text": f"Action performed: {desc_line}\nImage 1 is BEFORE:"},
        {"type": "image", "path": str(before_p), "resolution": resolution},
        {"type": "text", "text": "Image 2 is AFTER:"},
        {"type": "image", "path": str(after_p), "resolution": resolution},
    ]

    if dry_run:
        return _write_gate_report(
            {
                "schema": DECISION_GATE_SCHEMA,
                "ok": True,
                "dryRun": True,
                "preset": "action-feedback",
                "beforePath": str(before_p),
                "afterPath": str(after_p),
                "actionDesc": desc_line,
                "resolution": resolution,
                "questionCount": len(ACTION_FEEDBACK_QUESTIONS),
                "questionIds": list(ACTION_FEEDBACK_QUESTIONS.keys()),
                "skipDeepCritique": False,
                "decision": "dry_run",
            },
            out_dir,
        )

    eng = engine if engine is not None else _get_default_engine()
    try:
        resp = eng.decide_multimodal(input_blocks=blocks, questions=ACTION_FEEDBACK_QUESTIONS)
    except Exception as exc:
        if _is_safety_blocked_error(exc):
            return _write_gate_report(
                {
                    "schema": DECISION_GATE_SCHEMA,
                    "ok": True,
                    "preset": "action-feedback",
                    "beforePath": str(before_p),
                    "afterPath": str(after_p),
                    "actionDesc": desc_line,
                    "decision": "escalate_safety_blocked",
                    "skipDeepCritique": False,
                    "contradictionDetected": False,
                    "flaggedDefects": [],
                    "uncertainChecks": [],
                    "reason": f"安全过滤拦截（{getattr(exc, 'code', 'safety')}），需人工或深度盲审复核。",
                },
                out_dir,
            )
        raise

    answers = resp.get("answers") or {}
    flagged, uncertain = _evaluate_defect_checks(
        answers, _ACTION_FEEDBACK_DEFECT_KEYS, defect_threshold=defect_threshold, min_confidence=min_confidence
    )
    clarity = round(float((answers.get("feedback_clarity_score") or {}).get("score", 0.0)), 4)
    consistency = round(float((answers.get("state_consistency_score") or {}).get("score", 0.0)), 4)
    contradiction_keys = {"preview_outcome_contradiction", "silent_blocked_interaction", "unexplained_ui_disappearance"}
    contradiction_hits = [d for d in flagged if d["check"] in contradiction_keys]

    if flagged or clarity < 1.5 or consistency < 1.5:
        decision = "escalate_defect_detected"
        skip_deep = False
        top_names = ", ".join(f"{d['check']}({d['probability']:.2f})" for d in flagged[:3])
        reason = f"BEFORE/AFTER 动作反馈异常 [{top_names or f'clarity={clarity:.2f}, consistency={consistency:.2f}'}]"
    elif uncertain or clarity < 2.0:
        decision = "escalate_low_confidence"
        skip_deep = False
        reason = f"BEFORE/AFTER 反馈置信度偏低（clarity={clarity:.2f}, consistency={consistency:.2f}）"
    else:
        decision = "pass_skip_deep_critique"
        skip_deep = True
        reason = f"BEFORE/AFTER 反馈与一致性通过（clarity={clarity:.2f}/3.0, consistency={consistency:.2f}/3.0）"

    usage = resp.get("usage") or {}
    contradiction_summary = ""
    if contradiction_hits:
        contradiction_summary = f"{desc_line} -> {', '.join(d['check'] for d in contradiction_hits)}"
    return _write_gate_report(
        {
            "schema": DECISION_GATE_SCHEMA,
            "ok": True,
            "preset": "action-feedback",
            "beforePath": str(before_p),
            "afterPath": str(after_p),
            "actionDesc": desc_line,
            "resolution": resolution,
            "model": str(resp.get("model") or getattr(eng, "model_id", "gemini-decision-1")),
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 2),
            "inputTokens": int(usage.get("total_input_tokens", 0) or 0),
            "estimatedCostUsd": float(resp.get("estimated_cost_usd", 0.0) or 0.0),
            "feedbackClarityScore": clarity,
            "stateConsistencyScore": consistency,
            "contradictionDetected": bool(contradiction_hits),
            "contradictionSummary": contradiction_summary,
            "flaggedDefects": flagged,
            "uncertainChecks": uncertain,
            "skipDeepCritique": skip_deep,
            "decision": decision,
            "reason": reason,
            "answers": answers,
        },
        out_dir,
    )


def run_pacing_flow_gate(
    target: Path | str,
    *,
    timeline_path: Path | str | None = None,
    engine: Any | None = None,
    resolution: str = "medium",
    defect_threshold: float = 0.65,
    min_confidence: float = 0.70,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate long-form MP4 gameplay recording (+ optional timeline) for pacing, dead waits, and tension."""
    input_mode, blocks, resolve_info = _resolve_clip_inputs(target, resolution=resolution)
    timeline_file = ""
    if timeline_path:
        tp = Path(timeline_path).expanduser().resolve()
        if not tp.is_file():
            raise FileNotFoundError(f"Timeline file not found: {tp}")
        timeline_file = str(tp)
        excerpt = tp.read_text(encoding="utf-8", errors="replace").strip()[-3000:]
        if excerpt:
            blocks.insert(1, {"type": "text", "text": f"Chronological event timeline excerpt:\n{excerpt}"})

    if dry_run:
        return _write_gate_report(
            {
                "schema": DECISION_GATE_SCHEMA,
                "ok": True,
                "dryRun": True,
                "preset": "pacing-flow",
                "target": str(Path(target).expanduser().resolve()),
                "inputMode": input_mode,
                "timelinePath": timeline_file,
                "questionCount": len(PACING_FLOW_QUESTIONS),
                "questionIds": list(PACING_FLOW_QUESTIONS.keys()),
                "skipDeepCritique": False,
                "decision": "dry_run",
                **resolve_info,
            },
            out_dir,
        )

    eng = engine if engine is not None else _get_default_engine()
    try:
        resp = eng.decide_multimodal(input_blocks=blocks, questions=PACING_FLOW_QUESTIONS)
    except Exception as exc:
        if _is_safety_blocked_error(exc):
            return _write_gate_report(
                {
                    "schema": DECISION_GATE_SCHEMA,
                    "ok": True,
                    "preset": "pacing-flow",
                    "target": str(Path(target).expanduser().resolve()),
                    "inputMode": input_mode,
                    "decision": "escalate_safety_blocked",
                    "skipDeepCritique": False,
                    "flaggedDefects": [],
                    "uncertainChecks": [],
                    "reason": f"安全过滤拦截（{getattr(exc, 'code', 'safety')}）。",
                    **resolve_info,
                },
                out_dir,
            )
        raise

    answers = resp.get("answers") or {}
    flagged, uncertain = _evaluate_defect_checks(
        answers, _PACING_FLOW_DEFECT_KEYS, defect_threshold=defect_threshold, min_confidence=min_confidence
    )
    tension = round(float((answers.get("core_loop_tension_score") or {}).get("score", 0.0)), 4)
    engagement = round(float((answers.get("pacing_engagement_score") or {}).get("score", 0.0)), 4)
    resp_score = round(float((answers.get("feedback_responsiveness_score") or {}).get("score", 0.0)), 4)

    if flagged or tension < 1.5 or engagement < 1.5:
        decision = "escalate_defect_detected"
        skip_deep = False
        top_names = ", ".join(f"{d['check']}({d['probability']:.2f})" for d in flagged[:3])
        reason = f"长程心流/节奏门禁命中问题 [{top_names or f'tension={tension:.2f}, engagement={engagement:.2f}'}]"
    elif uncertain or tension < 2.0 or engagement < 2.0:
        decision = "escalate_low_confidence"
        skip_deep = False
        reason = f"节奏/张力置信度偏低（tension={tension:.2f}, engagement={engagement:.2f}）"
    else:
        decision = "pass_skip_deep_critique"
        skip_deep = True
        reason = (
            f"核心循环张力与节奏通过（tension={tension:.2f}/3.0, engagement={engagement:.2f}/3.0, "
            f"feedback={resp_score:.2f}/3.0）"
        )

    usage = resp.get("usage") or {}
    return _write_gate_report(
        {
            "schema": DECISION_GATE_SCHEMA,
            "ok": True,
            "preset": "pacing-flow",
            "target": str(Path(target).expanduser().resolve()),
            "inputMode": input_mode,
            "timelinePath": timeline_file,
            "model": str(resp.get("model") or getattr(eng, "model_id", "gemini-decision-1")),
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 2),
            "inputTokens": int(usage.get("total_input_tokens", 0) or 0),
            "estimatedCostUsd": float(resp.get("estimated_cost_usd", 0.0) or 0.0),
            "coreLoopTensionScore": tension,
            "pacingEngagementScore": engagement,
            "feedbackResponsivenessScore": resp_score,
            "flaggedDefects": flagged,
            "uncertainChecks": uncertain,
            "skipDeepCritique": skip_deep,
            "decision": decision,
            "reason": reason,
            "answers": answers,
            **resolve_info,
        },
        out_dir,
    )


def run_decision_gate(
    targets: Sequence[Path | str],
    *,
    preset: str = "auto",
    engine: Any | None = None,
    resolution: str | None = None,
    defect_threshold: float = 0.65,
    min_confidence: float = 0.70,
    max_workers: int = 4,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
    reference_paths: Sequence[Path | str] | None = None,
    action_desc: str = "",
    timeline_path: Path | str | None = None,
) -> dict[str, Any]:
    """Unified Tier-0.5 Decision 1 gate entry point."""
    if not targets:
        raise ValueError("At least one target file or directory is required")
    mode = (preset or "auto").strip().lower()
    if mode == "auto":
        first = Path(targets[0]).expanduser()
        if len(targets) == 1 and first.suffix.lower() in (_VIDEO_EXTS | {".json"}):
            mode = "clip-plausibility"
        else:
            mode = "visual-redlines"

    if mode == "clip-plausibility":
        if len(targets) != 1:
            raise ValueError("clip-plausibility preset expects exactly one MP4/video or clip_*_meta.json target")
        return run_clip_gate(
            targets[0],
            engine=engine,
            resolution=resolution or "medium",
            defect_threshold=defect_threshold,
            min_confidence=min_confidence,
            out_dir=out_dir,
            dry_run=dry_run,
        )
    if mode == "pacing-flow":
        if len(targets) != 1:
            raise ValueError("pacing-flow preset expects exactly one MP4/video or clip_*_meta.json target")
        return run_pacing_flow_gate(
            targets[0],
            timeline_path=timeline_path,
            engine=engine,
            resolution=resolution or "medium",
            defect_threshold=defect_threshold,
            min_confidence=min_confidence,
            out_dir=out_dir,
            dry_run=dry_run,
        )
    if mode == "action-feedback":
        if len(targets) not in (1, 2):
            raise ValueError("action-feedback preset expects BEFORE+AFTER image paths or 1 pair manifest JSON")
        return run_action_feedback_gate(
            targets[0],
            targets[1] if len(targets) == 2 else None,
            action_desc=action_desc,
            engine=engine,
            resolution=resolution or "high",
            defect_threshold=defect_threshold,
            min_confidence=min_confidence,
            out_dir=out_dir,
            dry_run=dry_run,
        )
    if mode == "visual-redlines":
        return run_visual_gate(
            targets,
            engine=engine,
            resolution=resolution or "high",
            defect_threshold=defect_threshold,
            min_confidence=min_confidence,
            max_workers=max_workers,
            out_dir=out_dir,
            dry_run=dry_run,
            reference_paths=reference_paths,
        )
    raise ValueError(f"Unsupported gate preset: {preset!r}")
