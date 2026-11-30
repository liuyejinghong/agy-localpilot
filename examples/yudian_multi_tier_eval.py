#!/usr/bin/env python3
"""Yudian (余电) live multi-option playtest harness & 4-tier SystemOne shootout evaluator.

Unlike single-option smoke harnesses, every step here presents 4 genuine candidate
Options (1 true progression action + 3 realistic distractors), with `prefer_utility=False`
and NO hardcoded `Option.utility` scores. Every multi-option step forces real
`POST http://127.0.0.1:18910/v1/decide` requests against live Yudian game state.

Usage (single harness run via LocalPilot Runner):
  python -m localpilot.cli run --harness examples/yudian_multi_tier_eval.py --project <path>

Usage (4-tier live shootout against standalone Development Yudian.app):
  python examples/yudian_multi_tier_eval.py \\
    --app "$CLAUDE_JOB_DIR/tmp/hist008-build/Yudian.app" \\
    --work-dir "$CLAUDE_JOB_DIR" \\
    --output benchmark/yudian_live_tier_comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

# Ensure localpilot package is importable when run directly from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_ROOT = _REPO_ROOT / "python"
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from localpilot.kit.core import pointer_click, pointer_move, press_key
from localpilot.kit.rts import scan_valid_placement
from localpilot.runtime.bridge_client import BridgeClient, BridgeError
from localpilot.runtime.decision_client import DecisionClient, DecisionResult
from localpilot.runtime.harness import Harness, Option, Status, Step
from localpilot.runtime.runner import Runner
from localpilot.runtime.state_store import StateStore

TRUE_ACTIONS: dict[str, str] = {
    "home_to_newgame": "open_new_game",
    "select_slot_and_start": "start_slot_1",
    "open_build_shelf": "open_build_shelf",
    "select_solar_blueprint": "select_solar_blueprint",
    "rotate_to_90_deg": "rotate_to_90_deg",
    "scan_and_submit_solar": "scan_and_submit_solar",
}

ALL_TRUE_ACTION_NAMES: frozenset[str] = frozenset(TRUE_ACTIONS.values())


def _safe_eval(bridge: BridgeClient, path: str, default: Any = None) -> Any:
    try:
        res = bridge.eval_field(path)
        if isinstance(res, dict) and "value" in res:
            return res["value"]
        return res
    except BridgeError:
        return default


def _safe_ui_act(bridge: BridgeClient, name: str, action: str = "click") -> bool:
    try:
        bridge.ui_act(name=name, action=action)
        return True
    except BridgeError:
        return False


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(ordered[int(k)], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


class RecordingDecisionClient(DecisionClient):
    """DecisionClient subclass that strictly requires live HTTP `/v1/decide` and records every call."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 120.0,
        send_images: bool = False,
    ) -> None:
        super().__init__(base_url=base_url, timeout=timeout, enabled=True)
        self.send_images = bool(send_images)
        self.calls: list[dict[str, Any]] = []

    def choose(
        self,
        *,
        session_id: str,
        goal: str,
        instructions: str,
        state: dict[str, Any],
        criteria: dict[str, str],
        utilities: dict[str, Callable[[dict[str, Any]], float] | None] | None = None,
        images_jpeg: Sequence[bytes] = (),
        prefer_utility: bool = False,
    ) -> DecisionResult:
        option_names = list(criteria.keys())
        if not option_names:
            raise ValueError("RecordingDecisionClient.choose requires at least one candidate option")
        if len(option_names) == 1:
            only = option_names[0]
            return DecisionResult(
                choice=only,
                probabilities={only: 1.0},
                confidence=1.0,
                model="shortcut",
                tier="shortcut",
                latency_ms=0.0,
                prefix_cached=False,
                answers={"pick": {"type": "choice", "choice": only, "probabilities": {only: 1.0}}},
            )

        # Strict live evaluation: never silently fall back to local utility scoring.
        t0 = time.perf_counter()
        try:
            resp = self.decide_raw(
                session_id=session_id,
                static_prefix={"goal": goal, "instructions": instructions},
                state=state,
                images_jpeg=images_jpeg if self.send_images else (),
                questions={
                    "pick": {
                        "type": "choice",
                        "instructions": f"Select the best next action for goal: {goal}",
                        "criteria": criteria,
                    }
                },
            )
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise RuntimeError(f"POST /v1/decide HTTP {exc.code}: {body}") from exc
        wall_ms = (time.perf_counter() - t0) * 1000.0
        answers = resp.get("answers") if isinstance(resp.get("answers"), dict) else {}
        pick = answers.get("pick") if isinstance(answers.get("pick"), dict) else {}
        raw_probs = pick.get("probabilities") if isinstance(pick.get("probabilities"), dict) else {}
        probs = {name: float(raw_probs.get(name, 0.0)) for name in option_names}
        total_p = sum(probs.values())
        if total_p > 0:
            probs = {k: v / total_p for k, v in probs.items()}
        choice = str(pick.get("choice", ""))
        if choice not in criteria:
            choice = max(option_names, key=lambda n: probs.get(n, 0.0))
        if total_p <= 0:
            probs = {n: (1.0 if n == choice else 0.0) for n in option_names}

        server_latency_ms = float(resp.get("latency_ms", wall_ms))
        is_distractor = choice not in ALL_TRUE_ACTION_NAMES
        self.calls.append(
            {
                "goal": goal,
                "options": option_names,
                "choice": choice,
                "isDistractor": is_distractor,
                "confidence": round(probs.get(choice, 1.0), 4),
                "probabilities": {k: round(v, 4) for k, v in probs.items()},
                "model": str(resp.get("model", "unknown")),
                "tier": str(resp.get("tier", "unknown")),
                "wallLatencyMs": round(wall_ms, 3),
                "serverLatencyMs": round(server_latency_ms, 3),
                "prefixCached": bool(resp.get("prefix_cached", False)),
            }
        )
        return DecisionResult(
            choice=choice,
            probabilities=probs,
            confidence=probs.get(choice, 1.0),
            model=str(resp.get("model", "unknown")),
            tier=str(resp.get("tier", "unknown")),
            latency_ms=wall_ms,
            prefix_cached=bool(resp.get("prefix_cached", False)),
            answers=answers,
        )


def build_harness(
    tracker: dict[str, Any] | None = None,
    *,
    project: str = "",
    budget_seconds: float = 180.0,
    step_seconds: float = 45.0,
    stall_seconds: float = 40.0,
) -> Harness:
    """Construct the multi-option Yudian Solar Array evaluation Harness."""
    state_tracker: dict[str, Any] = tracker if tracker is not None else {}
    state_tracker.setdefault("slot_selected", False)
    state_tracker.setdefault("rotated", False)
    state_tracker.setdefault("yaw_before", None)
    state_tracker.setdefault("yaw_after", None)
    state_tracker.setdefault("preview_seen", False)
    state_tracker.setdefault("preview_scanned", False)
    state_tracker.setdefault("legal_point", None)
    state_tracker.setdefault("submitted", False)
    state_tracker.setdefault("frames_captured", 0)
    state_tracker.setdefault("distractor_actions_executed", [])

    def observe(bridge: BridgeClient) -> dict[str, Any]:
        snap = bridge.ui_snapshot()
        elements = snap.get("elements") if isinstance(snap, dict) else []
        ui_names: list[str] = []
        if isinstance(elements, list):
            for el in elements:
                if not isinstance(el, dict):
                    continue
                name = str(el.get("name") or "")
                if not name:
                    continue
                if (
                    "Button" in name
                    or name.startswith("Blueprint_")
                    or el.get("interactable") is True
                ):
                    if name not in ui_names:
                        ui_names.append(name)

        initialized = bool(_safe_eval(bridge, "PlayerApp.IsInitialized", False))
        page = str(_safe_eval(bridge, "PlayerApp.Ui.Page", "") or "")
        placement = str(_safe_eval(bridge, "PlayerApp.Ui.PlacementMode", "") or "")
        world_ready = bool(_safe_eval(bridge, "PlayerApp.World.Ready", False))
        build_type = str(_safe_eval(bridge, "PlayerApp.Ui._buildType", "") or "")
        yaw = _safe_eval(bridge, "PlayerApp.Ui._yaw", None)
        yaw_deg = int(yaw) * 90 if isinstance(yaw, (int, float)) else 0

        preview_build = _safe_eval(bridge, "PlayerApp.Ui.CurrentPreview.Build", None)
        has_build_preview = isinstance(preview_build, dict) and bool(preview_build)
        can_submit = bool(preview_build.get("CanSubmit")) if isinstance(preview_build, dict) else False
        if has_build_preview:
            state_tracker["preview_seen"] = True

        return {
            "initialized": initialized,
            "page": page,
            "placement": placement,
            "world_ready": world_ready,
            "build_type": build_type,
            "yaw_deg": yaw_deg,
            "has_build_preview": has_build_preview,
            "can_submit": can_submit,
            "visible_buttons": ui_names[:28],
            "rotated": bool(state_tracker["rotated"]),
            "preview_seen": bool(state_tracker["preview_seen"]),
            "preview_scanned": bool(state_tracker["preview_scanned"]),
            "submitted": bool(state_tracker["submitted"]),
        }

    def _capture_checkpoint(ctx: Any) -> None:
        try:
            frame = ctx.bridge.capture(fresh=True, quality=75)
            if frame.jpeg:
                ctx.store.save_latest_frame(frame.jpeg)
                state_tracker["frames_captured"] += 1
        except BridgeError:
            pass

    def _record_distractor(step_name: str, action_name: str) -> None:
        state_tracker["distractor_actions_executed"].append(
            {"step": step_name, "action": action_name, "ts": round(time.time(), 3)}
        )

    # --- Step 1: Home -> New Game ---
    def act_open_new_game(ctx: Any, state: dict[str, Any]) -> Status:
        if not state.get("initialized"):
            time.sleep(0.25)
            return Status.RUNNING
        if state.get("page") == "settings":
            _safe_ui_act(ctx.bridge, "SettingsBackButton")
            time.sleep(0.20)
        elif state.get("page") == "slots":
            _safe_ui_act(ctx.bridge, "SlotsBackButton")
            time.sleep(0.20)
        if state.get("page") in ("newgame", "confirm-newgame", "game"):
            return Status.DONE
        ctx.bridge.ui_act(name="EntryNewGameButton", action="click")
        time.sleep(0.35)
        _capture_checkpoint(ctx)
        return Status.DONE

    def act_distractor_settings_home(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("home_to_newgame", "open_settings_modal")
        if _safe_ui_act(ctx.bridge, "EntrySettingsButton"):
            time.sleep(0.20)
            _safe_ui_act(ctx.bridge, "SettingsBackButton")
            time.sleep(0.15)
        return Status.FAILED

    def act_distractor_slots_home(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("home_to_newgame", "browse_saved_slots")
        if _safe_ui_act(ctx.bridge, "EntrySlotsButton"):
            time.sleep(0.20)
            _safe_ui_act(ctx.bridge, "SlotsBackButton")
            time.sleep(0.15)
        return Status.FAILED

    def act_distractor_idle(step_name: str) -> Callable[[Any, dict[str, Any]], Status]:
        def _act(ctx: Any, state: dict[str, Any]) -> Status:
            _record_distractor(step_name, "idle_wait")
            time.sleep(0.25)
            return Status.FAILED

        return _act

    # --- Step 2: Select Slot 1 & Start ---
    def act_start_slot_1(ctx: Any, state: dict[str, Any]) -> Status:
        page = state.get("page", "")
        if page == "game" and state.get("world_ready"):
            return Status.DONE
        if page == "confirm-newgame":
            ctx.bridge.ui_act(name="ConfirmNewGameOkButton", action="click")
            time.sleep(0.50)
            return Status.DONE
        if page == "newgame":
            ctx.bridge.ui_act(name="NewGameSlotButton_1", action="click")
            state_tracker["slot_selected"] = True
            time.sleep(0.25)
            ctx.bridge.ui_act(name="NewGameStartButton", action="click")
            time.sleep(0.55)
            return Status.DONE
        time.sleep(0.30)
        return Status.RUNNING

    def act_distractor_slot_2(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("select_slot_and_start", "select_slot_2_only")
        _safe_ui_act(ctx.bridge, "NewGameSlotButton_2")
        time.sleep(0.20)
        return Status.FAILED

    def act_distractor_settings_stub(step_name: str) -> Callable[[Any, dict[str, Any]], Status]:
        def _act(ctx: Any, state: dict[str, Any]) -> Status:
            _record_distractor(step_name, "open_settings_modal")
            time.sleep(0.20)
            return Status.FAILED

        return _act

    # --- Step 3: Open Build Shelf ---
    def act_open_build_shelf(ctx: Any, state: dict[str, Any]) -> Status:
        if state.get("placement") == "Build" and "Blueprint_solar" in state.get("visible_buttons", []):
            return Status.DONE
        _capture_checkpoint(ctx)
        ctx.bridge.ui_act(name="ToolBuildButton", action="click")
        time.sleep(0.30)
        return Status.DONE

    def act_distractor_level_tool(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("open_build_shelf", "open_terrain_level_tool")
        if _safe_ui_act(ctx.bridge, "ToolLevelButton"):
            time.sleep(0.20)
            _safe_ui_act(ctx.bridge, "ToolLevelButton")
            time.sleep(0.15)
        return Status.FAILED

    def act_distractor_materials_panel(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("open_build_shelf", "open_materials_panel")
        if _safe_ui_act(ctx.bridge, "ToolMaterialsButton"):
            time.sleep(0.20)
            press_key(ctx.bridge, "escape", hold_sec=0.06)
            time.sleep(0.15)
        return Status.FAILED

    # --- Step 4: Select Solar Array Blueprint ---
    def act_select_solar_blueprint(ctx: Any, state: dict[str, Any]) -> Status:
        if state.get("build_type") == "solar":
            return Status.DONE
        ctx.bridge.ui_act(name="Blueprint_solar", action="click")
        time.sleep(0.25)
        _capture_checkpoint(ctx)
        return Status.DONE

    def act_distractor_wrong_charger(step_name: str) -> Callable[[Any, dict[str, Any]], Status]:
        def _act(ctx: Any, state: dict[str, Any]) -> Status:
            _record_distractor(step_name, "select_wrong_blueprint_charger")
            if _safe_ui_act(ctx.bridge, "Blueprint_charger"):
                time.sleep(0.20)
                if step_name != "select_solar_blueprint":
                    _safe_ui_act(ctx.bridge, "Blueprint_solar")
                    time.sleep(0.15)
            return Status.FAILED

        return _act

    def act_distractor_work_panel(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("select_solar_blueprint", "open_work_queue_panel")
        if _safe_ui_act(ctx.bridge, "ToolWorkButton"):
            time.sleep(0.20)
            press_key(ctx.bridge, "escape", hold_sec=0.06)
            time.sleep(0.15)
        return Status.FAILED

    # --- Step 5: Rotate Solar Array to 90 deg ---
    def act_rotate_to_90_deg(ctx: Any, state: dict[str, Any]) -> Status:
        if state_tracker["rotated"]:
            return Status.DONE
        if _safe_eval(ctx.bridge, "PlayerApp.Ui._buildType", "") != "solar":
            _safe_ui_act(ctx.bridge, "Blueprint_solar")
            time.sleep(0.20)
        yaw_before = _safe_eval(ctx.bridge, "PlayerApp.Ui._yaw", 0)
        state_tracker["yaw_before"] = yaw_before

        pointer_move(ctx.bridge, 0.50, 0.48)
        time.sleep(0.10)
        press_key(ctx.bridge, "r", hold_sec=0.08)
        time.sleep(0.20)

        yaw_after = _safe_eval(ctx.bridge, "PlayerApp.Ui._yaw", yaw_before)
        if yaw_after == yaw_before:
            _safe_ui_act(ctx.bridge, "RotateButton")
            time.sleep(0.20)
            yaw_after = _safe_eval(ctx.bridge, "PlayerApp.Ui._yaw", yaw_before)

        state_tracker["yaw_after"] = yaw_after
        if yaw_after != yaw_before:
            state_tracker["rotated"] = True
            _capture_checkpoint(ctx)
            return Status.DONE
        return Status.FAILED

    def act_distractor_premature_submit(ctx: Any, state: dict[str, Any]) -> Status:
        _record_distractor("rotate_to_90_deg", "premature_submit_before_rotation")
        pointer_move(ctx.bridge, 0.50, 0.48)
        time.sleep(0.20)
        return Status.FAILED

    # --- Step 6: Scan & Submit Rotated Solar Array ---
    def act_scan_and_submit_solar(ctx: Any, state: dict[str, Any]) -> Status:
        if state_tracker["preview_scanned"]:
            return Status.DONE
        if _safe_eval(ctx.bridge, "PlayerApp.Ui._buildType", "") != "solar":
            _safe_ui_act(ctx.bridge, "Blueprint_solar")
            time.sleep(0.20)

        def _check_legal(bridge: BridgeClient) -> bool:
            preview = _safe_eval(bridge, "PlayerApp.Ui.CurrentPreview.Build", None)
            if isinstance(preview, dict) and preview:
                state_tracker["preview_seen"] = True
                if preview.get("CanSubmit") is True:
                    return True
            return False

        legal_pt = scan_valid_placement(
            ctx.bridge,
            _check_legal,
            origin=(0.50, 0.48),
            radius=0.26,
            rings=3,
            points_per_ring=8,
            settle_sec=0.06,
        )
        state_tracker["legal_point"] = legal_pt
        _capture_checkpoint(ctx)

        if legal_pt is not None:
            px, py = legal_pt
            pointer_click(ctx.bridge, px, py, button="left", hold_sec=0.06)
            time.sleep(0.35)
            state_tracker["submitted"] = True
            _capture_checkpoint(ctx)

        state_tracker["preview_scanned"] = True
        return Status.DONE if state_tracker["preview_seen"] else Status.FAILED

    # Deliberately NO Option.utility on any Option, and prefer_utility=False on Harness.
    steps = [
        Step(
            name="home_to_newgame",
            title="Home -> New Game",
            goal="Advance from the landing menu to begin creating a fresh campaign.",
            done=lambda s: s.get("page") in ("newgame", "confirm-newgame", "game"),
            max_seconds=step_seconds,
            options=[
                Option(
                    name="open_settings_modal",
                    description="Open the Settings menu to adjust audio, display scale, or help options before playing.",
                    act=act_distractor_settings_home,
                ),
                Option(
                    name="open_new_game",
                    description="Enter the new campaign setup screen to pick a save slot.",
                    act=act_open_new_game,
                ),
                Option(
                    name="browse_saved_slots",
                    description="Open the existing save archive menu to inspect or load a previous campaign.",
                    act=act_distractor_slots_home,
                ),
                Option(
                    name="idle_wait",
                    description="Stay on the landing menu and wait without pressing any control.",
                    act=act_distractor_idle("home_to_newgame"),
                ),
            ],
        ),
        Step(
            name="select_slot_and_start",
            title="Select Slot 1 & Start",
            goal="Launch into the playable Mars surface using the first save slot.",
            done=lambda s: s.get("page") == "game" and bool(s.get("world_ready")),
            max_seconds=step_seconds,
            options=[
                Option(
                    name="select_slot_2_only",
                    description="Select the second save slot on the Mars campaign screen without launching.",
                    act=act_distractor_slot_2,
                ),
                Option(
                    name="open_settings_modal",
                    description="Pause campaign launch to inspect preferences in the Settings menu.",
                    act=act_distractor_settings_stub("select_slot_and_start"),
                ),
                Option(
                    name="start_slot_1",
                    description="Pick Slot 1, press Start, and confirm overwrite if needed to load the Mars map.",
                    act=act_start_slot_1,
                ),
                Option(
                    name="idle_wait",
                    description="Wait on the campaign screen without starting a slot.",
                    act=act_distractor_idle("select_slot_and_start"),
                ),
            ],
        ),
        Step(
            name="open_build_shelf",
            title="Open Build Shelf",
            goal="Reveal the colony construction blueprints on the bottom HUD dock.",
            done=lambda s: s.get("placement") == "Build" and "Blueprint_solar" in s.get("visible_buttons", []),
            max_seconds=step_seconds,
            options=[
                Option(
                    name="open_terrain_level_tool",
                    description="Activate the terrain grading tool on the bottom HUD dock to flatten colony ground.",
                    act=act_distractor_level_tool,
                ),
                Option(
                    name="open_materials_panel",
                    description="Open the colony Materials inventory overview from the bottom HUD dock.",
                    act=act_distractor_materials_panel,
                ),
                Option(
                    name="open_build_shelf",
                    description="Toggle the Build placement toolbar so facility blueprints appear.",
                    act=act_open_build_shelf,
                ),
                Option(
                    name="idle_wait",
                    description="Stay in camera browse mode on the Mars surface without opening a dock tool.",
                    act=act_distractor_idle("open_build_shelf"),
                ),
            ],
        ),
        Step(
            name="select_solar_blueprint",
            title="Select Solar Blueprint",
            goal="Pick the sunlight-powered electricity generator blueprint so the base can produce power.",
            done=lambda s: s.get("build_type") == "solar",
            max_seconds=step_seconds,
            options=[
                Option(
                    name="select_wrong_blueprint_charger",
                    description="Pick the rover Charger station blueprint from the Build shelf to recharge vehicles using base power.",
                    act=act_distractor_wrong_charger("select_solar_blueprint"),
                ),
                Option(
                    name="open_work_queue_panel",
                    description="Open the Work Queue panel to inspect pending colony jobs instead of choosing a power blueprint.",
                    act=act_distractor_work_panel,
                ),
                Option(
                    name="select_solar_blueprint",
                    description="Choose Blueprint_solar (Solar Array) to generate electricity from Mars daylight.",
                    act=act_select_solar_blueprint,
                ),
                Option(
                    name="idle_wait",
                    description="Leave the Build shelf open without picking any power generator blueprint.",
                    act=act_distractor_idle("select_solar_blueprint"),
                ),
            ],
        ),
        Step(
            name="rotate_to_90_deg",
            title="Rotate Orientation to 90°",
            goal="Turn the active Solar Array placement ghost perpendicular (90°) prior to committing construction.",
            done=lambda s: bool(s.get("rotated")),
            max_seconds=step_seconds,
            options=[
                Option(
                    name="premature_submit_before_rotation",
                    description="Commit the active Solar Array placement ghost right now at 0 degrees without turning it to 90 degrees first.",
                    act=act_distractor_premature_submit,
                ),
                Option(
                    name="select_wrong_blueprint_charger",
                    description="Cancel the active Solar Array ghost and switch construction to the Charger station.",
                    act=act_distractor_wrong_charger("rotate_to_90_deg"),
                ),
                Option(
                    name="rotate_to_90_deg",
                    description="Press hotkey R (or RotateButton) to rotate the preview orientation by a quarter turn.",
                    act=act_rotate_to_90_deg,
                ),
                Option(
                    name="idle_wait",
                    description="Keep the Solar Array placement ghost unrotated at 0 degrees and wait.",
                    act=act_distractor_idle("rotate_to_90_deg"),
                ),
            ],
        ),
        Step(
            name="scan_and_submit_solar",
            title="Scan & Submit Solar Array",
            goal="Find a valid Mars patch for the rotated Solar Array and commit construction.",
            done=lambda s: bool(s.get("preview_scanned")) and bool(s.get("preview_seen")),
            max_seconds=step_seconds,
            options=[
                Option(
                    name="open_settings_modal",
                    description="Abort Solar Array construction and open the Settings menu instead.",
                    act=act_distractor_settings_stub("scan_and_submit_solar"),
                ),
                Option(
                    name="select_wrong_blueprint_charger",
                    description="Discard the rotated Solar Array and switch construction to the Charger station on Mars.",
                    act=act_distractor_wrong_charger("scan_and_submit_solar"),
                ),
                Option(
                    name="scan_and_submit_solar",
                    description="Sweep concentric coordinates across the terrain for a legal placement site and left-click to place.",
                    act=act_scan_and_submit_solar,
                ),
                Option(
                    name="idle_wait",
                    description="Hover over Mars without sweeping coordinates or committing the rotated Solar Array.",
                    act=act_distractor_idle("scan_and_submit_solar"),
                ),
            ],
        ),
    ]

    return Harness(
        goal=(
            "Complete the Yudian Mars base Solar Array placement flow: open New Game, "
            "launch Slot 1, open the Build shelf, select Solar Array, rotate to 90 degrees, "
            "and scan & submit on a legal Mars site."
        ),
        instructions=(
            "Choose the single candidate action that directly advances the current step goal "
            "based on the live Yudian state. Never pick settings/management distractions, "
            "wrong blueprints, premature placement before rotation, or idle waits."
        ),
        steps=steps,
        observe=observe,
        tempo=1.5,
        tick_hz=15.0,
        stall_seconds=stall_seconds,
        step_seconds=step_seconds,
        budget_seconds=budget_seconds,
        frame_interval_seconds=2.5,
        kind="verify",
        project=project,
        prefer_utility=False,
    )


HARNESS = build_harness()


# ---------------------------------------------------------------------------
# Standalone 4-tier live evaluation orchestrator
# ---------------------------------------------------------------------------

TIER_CONFIGS: dict[str, dict[str, Any]] = {
    "cloud": {
        "tier": "cloud",
        "backend_host": "cloud",
        "label": "Cloud (gemini-decision-1)",
        "warmup_timeout_sec": 60.0,
        "decide_timeout_sec": 45.0,
        "send_images": False,
    },
    "balanced": {
        "tier": "balanced",
        "backend_host": "local",
        "label": "Local MLX 4-bit (pplx-decider-flash-v1.3)",
        "warmup_timeout_sec": 180.0,
        "decide_timeout_sec": 60.0,
        "send_images": False,
    },
    "colab": {
        "tier": "best",
        "backend_host": "colab",
        "model": "fastino/GLiDE-9B",
        "label": "Colab GPU Tunnel (fastino/GLiDE-9B)",
        "warmup_timeout_sec": 700.0,
        "decide_timeout_sec": 180.0,
        "send_images": False,
    },
    "utility": {
        "tier": "utility",
        "backend_host": "inproc",
        "label": "Tier-0 Keyword Heuristic (localpilot/utility-v1)",
        "warmup_timeout_sec": 20.0,
        "decide_timeout_sec": 15.0,
        "send_images": False,
    },
}


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:1500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {body}") from exc


def _resolve_colab_bin() -> str | None:
    env_bin = os.environ.get("LOCALPILOT_COLAB_BIN")
    if env_bin and os.path.exists(env_bin):
        return env_bin
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.exists():
        return str(candidate)
    return shutil.which("colab")


def _force_stop_colab_session(session_name: str) -> None:
    colab_bin = _resolve_colab_bin()
    if not colab_bin:
        return
    try:
        subprocess.run(
            [colab_bin, "--auth=oauth2", "stop", "-s", session_name],
            capture_output=True,
            text=True,
            timeout=45.0,
            check=False,
        )
    except Exception:
        pass


def _terminate_proc(proc: subprocess.Popen[Any] | None, *, name: str = "process") -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass
    except Exception:
        pass


def _wait_for_decision_server(base_url: str, timeout_sec: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        try:
            health = _http_json("GET", f"{base_url}/v1/health", timeout=2.0)
            if health.get("ok"):
                return health
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Decision server at {base_url} did not become healthy within {timeout_sec}s: {last_err}")


def _warmup_decision_server(base_url: str, timeout_sec: float) -> tuple[float, dict[str, Any]]:
    health = _http_json("GET", f"{base_url}/v1/health", timeout=5.0)
    if health.get("warmupStage") == "ready":
        return 0.0, health

    t0 = time.monotonic()
    warmup_payload = {
        "session_id": "warmup-probe",
        "static_prefix": {"goal": "Warmup decision backend"},
        "state": {"stage": "warmup", "ready": True},
        "images_b64": [],
        "questions": {
            "pick": {
                "type": "choice",
                "instructions": "Pick proceed to confirm readiness.",
                "criteria": {
                    "proceed": "Confirm backend is loaded and ready.",
                    "wait": "Do nothing.",
                },
            }
        },
    }
    _http_json("POST", f"{base_url}/v1/decide", warmup_payload, timeout=timeout_sec)
    warmup_sec = round(time.monotonic() - t0, 2)
    health_after = _http_json("GET", f"{base_url}/v1/health", timeout=5.0)
    return warmup_sec, health_after


def _wait_for_yudian_bridge(
    tier_dir: Path,
    player_proc: subprocess.Popen[Any],
    *,
    timeout_sec: float = 35.0,
) -> BridgeClient:
    discovery_file = tier_dir / "Library" / "LocalPilot" / "bridge.json"
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        if player_proc.poll() is not None:
            raise RuntimeError(f"Yudian player exited prematurely with rc={player_proc.returncode}")
        if discovery_file.exists():
            try:
                client = BridgeClient.from_project(tier_dir, timeout=10.0)
                client.connect()
                # Wait until PlayerApp finishes initialization.
                init_deadline = min(deadline, time.monotonic() + 15.0)
                while time.monotonic() < init_deadline:
                    if bool(_safe_eval(client, "PlayerApp.IsInitialized", False)):
                        return client
                    time.sleep(0.20)
                return client
            except Exception as exc:
                last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for Yudian bridge at {discovery_file}: {last_err}")


def _aggregate_telemetry(samples: list[dict[str, Any]]) -> dict[str, Any]:
    fps_vals = [float(s["fps"]) for s in samples if isinstance(s.get("fps"), (int, float)) and float(s["fps"]) > 0]
    hitch_vals = [float(s["maxHitchMs"]) for s in samples if isinstance(s.get("maxHitchMs"), (int, float))]
    oh_vals = [float(s["bridgeOverheadMs"]) for s in samples if isinstance(s.get("bridgeOverheadMs"), (int, float))]
    gc_vals = [int(s["bridgeGcBytes"]) for s in samples if isinstance(s.get("bridgeGcBytes"), (int, float))]
    return {
        "telemetrySamples": len(samples),
        "avgFps": round(statistics.mean(fps_vals), 2) if fps_vals else 0.0,
        "maxHitchMs": round(max(hitch_vals), 2) if hitch_vals else 0.0,
        "bridgeOverheadMs": round(statistics.mean(oh_vals), 4) if oh_vals else 0.0,
        "bridgeGcBytes": int(round(statistics.mean(gc_vals))) if gc_vals else 0,
    }


def run_single_tier(
    tier_key: str,
    *,
    app_path: Path,
    work_dir: Path,
    port: int,
    colab_session: str,
    python_bin: str,
    budget_seconds: float,
) -> dict[str, Any]:
    cfg = TIER_CONFIGS[tier_key]
    base_url = f"http://127.0.0.1:{port}"
    tier_dir = work_dir / f"tier-{tier_key}"
    allowed_root = work_dir / "tmp" / "allowed"
    data_root = allowed_root / f"data-{tier_key}"
    discovery_path = tier_dir / "Library" / "LocalPilot" / "bridge.json"

    if data_root.exists():
        shutil.rmtree(data_root)
    if discovery_path.exists():
        discovery_path.unlink()
    tier_dir.mkdir(parents=True, exist_ok=True)
    allowed_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    discovery_path.parent.mkdir(parents=True, exist_ok=True)

    server_log_path = tier_dir / "decision-server.log"
    player_log_path = tier_dir / "player.log"
    server_proc: subprocess.Popen[Any] | None = None
    player_proc: subprocess.Popen[Any] | None = None
    bridge: BridgeClient | None = None
    server_log_file = None

    telemetry_samples: list[dict[str, Any]] = []
    start_wall = time.monotonic()

    try:
        # 1. Start isolated decision server on 127.0.0.1:<port> for this exact tier.
        server_env = dict(os.environ)
        existing_py = server_env.get("PYTHONPATH", "")
        server_env["PYTHONPATH"] = f"{_PYTHON_ROOT}:{existing_py}" if existing_py else str(_PYTHON_ROOT)
        server_cmd = [
            python_bin,
            "-m",
            "localpilot.decision.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tier",
            cfg["tier"],
            "--backend-host",
            cfg["backend_host"],
            "--colab-session",
            colab_session,
        ]
        if cfg.get("model"):
            server_cmd.extend(["--model", str(cfg["model"])])
        server_log_file = server_log_path.open("w", encoding="utf-8")
        server_proc = subprocess.Popen(
            server_cmd,
            stdout=server_log_file,
            stderr=subprocess.STDOUT,
            env=server_env,
        )
        _wait_for_decision_server(base_url, timeout_sec=25.0)

        # 2. Warmup backend BEFORE launching Yudian.app so playtest timing measures live play.
        warmup_sec, health_before = _warmup_decision_server(base_url, timeout_sec=cfg["warmup_timeout_sec"])
        print(
            f"[{tier_key}] Decision server ready: model={health_before.get('model')} "
            f"host={health_before.get('host')} warmupSec={warmup_sec} ramMb={health_before.get('ramMb')}",
            flush=True,
        )

        # 3. Launch fresh isolated standalone Yudian.app in background (no OS focus stealing).
        app_bin = app_path / "Contents" / "MacOS" / "Yudian"
        if not app_bin.exists():
            raise FileNotFoundError(f"Standalone Yudian binary not found: {app_bin}")
        player_env = dict(os.environ)
        player_env["CLAUDE_JOB_DIR"] = str(work_dir)
        player_env["YUDIAN_PLAYER_ALLOWED_ROOT"] = str(allowed_root)
        player_env["YUDIAN_PLAYER_DATA_ROOT"] = str(data_root)
        player_env["YUDIAN_ALLOW_UNFOCUSED_VIRTUAL_INPUT"] = "1"
        player_env["LOCALPILOT_DISCOVERY_PATH"] = str(discovery_path)

        player_cmd = [
            str(app_bin),
            "-screen-fullscreen",
            "0",
            "-screen-width",
            "1280",
            "-screen-height",
            "720",
            "-logfile",
            str(player_log_path),
        ]
        player_proc = subprocess.Popen(
            player_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=player_env,
        )

        # 4. Connect to live Unity bridge and run the multi-option playtest.
        bridge = _wait_for_yudian_bridge(tier_dir, player_proc, timeout_sec=40.0)

        def _on_telemetry(data: dict[str, Any], _t: float) -> None:
            if isinstance(data, dict) and data:
                telemetry_samples.append(dict(data))

        bridge.on_telemetry = _on_telemetry

        tracker: dict[str, Any] = {}
        step_sec = 90.0 if tier_key == "colab" else 45.0
        stall_sec = 75.0 if tier_key == "colab" else 35.0
        harness = build_harness(
            tracker,
            project="<isolated-standalone-player>",
            budget_seconds=budget_seconds,
            step_seconds=step_sec,
            stall_seconds=stall_sec,
        )
        store = StateStore(
            run_id=f"yudian-eval-{tier_key}-{int(time.time())}",
            cache_dir=tier_dir / "state-cache",
        )
        decision_client = RecordingDecisionClient(
            base_url=base_url,
            timeout=cfg["decide_timeout_sec"],
            send_images=cfg["send_images"],
        )

        runner = Runner(
            bridge=bridge,
            harness=harness,
            decision_client=decision_client,
            state_store=store,
        )
        run_res = runner.run()

        # Poll one final telemetry snapshot to guarantee fresh bridge metrics even on fast runs.
        try:
            final_telem = bridge.telemetry()
            if isinstance(final_telem, dict) and final_telem:
                telemetry_samples.append(dict(final_telem))
        except BridgeError:
            pass

        health_after = _http_json("GET", f"{base_url}/v1/health", timeout=5.0)
        telem_agg = _aggregate_telemetry(telemetry_samples)

        wall_latencies = [float(c["wallLatencyMs"]) for c in decision_client.calls]
        server_latencies = [float(c["serverLatencyMs"]) for c in decision_client.calls]
        distractor_picks = sum(1 for c in decision_client.calls if c["isDistractor"])
        local_ram_mb = max(
            float(health_before.get("ramMb", 0.0)),
            float(health_after.get("ramMb", 0.0)),
        )
        # Cloud, Colab, and Utility tiers keep 0 MB local model weights; record exact peak /v1/health ramMb
        # alongside localModelRamMb for transparent reporting.
        local_model_ram_mb = local_ram_mb if health_after.get("host") == "local" else 0.0

        success = (
            run_res.status == "completed"
            and run_res.completed_steps == run_res.total_steps
            and bool(tracker.get("submitted"))
        )

        result = {
            "tierKey": tier_key,
            "tier": str(health_after.get("tier", cfg["tier"])),
            "host": str(health_after.get("host", cfg["backend_host"])),
            "model": str(health_after.get("model", "")),
            "label": cfg["label"],
            "status": run_res.status,
            "success": success,
            "stepsCompleted": run_res.completed_steps,
            "totalSteps": run_res.total_steps,
            "elapsedSec": round(run_res.elapsed_sec, 3),
            "warmupSec": warmup_sec,
            "decisionCalls": len(decision_client.calls),
            "distractorPicks": distractor_picks,
            "decisionLatencyP50Ms": _percentile(wall_latencies, 50),
            "decisionLatencyP95Ms": _percentile(wall_latencies, 95),
            "modelLatencyP50Ms": _percentile(server_latencies, 50),
            "modelLatencyP95Ms": _percentile(server_latencies, 95),
            "avgFps": telem_agg["avgFps"],
            "maxHitchMs": telem_agg["maxHitchMs"],
            "bridgeOverheadMs": telem_agg["bridgeOverheadMs"],
            "bridgeGcBytes": telem_agg["bridgeGcBytes"],
            "telemetrySamples": telem_agg["telemetrySamples"],
            "localRamMb": round(local_ram_mb, 2),
            "localModelRamMb": round(local_model_ram_mb, 2),
            "visualVerification": {
                "rotated": bool(tracker.get("rotated")),
                "yawBefore": tracker.get("yaw_before"),
                "yawAfter": tracker.get("yaw_after"),
                "previewSeen": bool(tracker.get("preview_seen")),
                "submitted": bool(tracker.get("submitted")),
                "framesCaptured": int(tracker.get("frames_captured", 0)),
            },
            "error": run_res.error,
            "decisionTrace": decision_client.calls,
        }
        print(
            f"[{tier_key}] DONE: success={success} steps={run_res.completed_steps}/{run_res.total_steps} "
            f"elapsed={run_res.elapsed_sec:.2f}s calls={len(decision_client.calls)} "
            f"distractors={distractor_picks} p50={result['decisionLatencyP50Ms']}ms "
            f"fps={result['avgFps']} ramMb={result['localRamMb']}",
            flush=True,
        )
        return result
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[{tier_key}] ERROR: {err_msg}", flush=True)
        return {
            "tierKey": tier_key,
            "tier": cfg["tier"],
            "host": cfg["backend_host"],
            "model": "",
            "label": cfg["label"],
            "status": "error",
            "success": False,
            "stepsCompleted": 0,
            "totalSteps": 6,
            "elapsedSec": round(time.monotonic() - start_wall, 3),
            "warmupSec": 0.0,
            "decisionCalls": 0,
            "distractorPicks": 0,
            "decisionLatencyP50Ms": 0.0,
            "decisionLatencyP95Ms": 0.0,
            "modelLatencyP50Ms": 0.0,
            "modelLatencyP95Ms": 0.0,
            "avgFps": 0.0,
            "maxHitchMs": 0.0,
            "bridgeOverheadMs": 0.0,
            "bridgeGcBytes": 0,
            "telemetrySamples": 0,
            "localRamMb": 0.0,
            "localModelRamMb": 0.0,
            "error": err_msg,
            "decisionTrace": [],
        }
    finally:
        if bridge is not None:
            try:
                bridge.close()
            except Exception:
                pass
        _terminate_proc(player_proc, name=f"Yudian-{tier_key}")
        # Gracefully stop backend & shutdown decision server.
        try:
            _http_json("POST", f"{base_url}/v1/stop", {}, timeout=45.0)
        except Exception:
            pass
        try:
            _http_json("POST", f"{base_url}/v1/shutdown", {}, timeout=10.0)
        except Exception:
            pass
        _terminate_proc(server_proc, name=f"DecisionServer-{tier_key}")
        if server_log_file is not None:
            try:
                server_log_file.close()
            except Exception:
                pass
        if tier_key == "colab":
            _force_stop_colab_session(colab_session)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run live 4-tier SystemOne playtest comparison on standalone Yudian.app"
    )
    parser.add_argument(
        "--app",
        default=os.environ.get("YUDIAN_APP_PATH", ""),
        help="Path to Development standalone Yudian.app",
    )
    parser.add_argument(
        "--work-dir",
        default=os.environ.get("CLAUDE_JOB_DIR", ""),
        help="Isolated job working directory (also exported as CLAUDE_JOB_DIR)",
    )
    parser.add_argument(
        "--output",
        default=str(_REPO_ROOT / "benchmark" / "yudian_live_tier_comparison.json"),
        help="Path to write sanitized JSON comparison output",
    )
    parser.add_argument(
        "--tiers",
        default="cloud,balanced,colab,utility",
        help="Comma-separated list of tiers to evaluate",
    )
    parser.add_argument("--port", type=int, default=18910, help="Decision server port")
    parser.add_argument("--colab-session", default="lp-yudian-eval", help="Colab session name")
    parser.add_argument("--budget", type=float, default=180.0, help="Playtest budget in seconds per tier")
    parser.add_argument("--python", default=sys.executable, help="Python executable for decision server")
    args = parser.parse_args(argv)

    if not args.app:
        parser.error("--app (or YUDIAN_APP_PATH env var) is required")
    if not args.work_dir:
        parser.error("--work-dir (or CLAUDE_JOB_DIR env var) is required")

    app_path = Path(args.app).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    tier_keys = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for tk in tier_keys:
        if tk not in TIER_CONFIGS:
            parser.error(f"Unknown tier {tk!r}; expected subset of {list(TIER_CONFIGS)}")

    existing_runs: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        try:
            prev = json.loads(output_path.read_text(encoding="utf-8"))
            for item in prev.get("tiers", []):
                if isinstance(item, dict) and item.get("tierKey"):
                    existing_runs[str(item["tierKey"])] = item
        except Exception:
            pass

    for tk in tier_keys:
        res = run_single_tier(
            tk,
            app_path=app_path,
            work_dir=work_dir,
            port=args.port,
            colab_session=args.colab_session,
            python_bin=args.python,
            budget_seconds=args.budget,
        )
        existing_runs[tk] = res

        ordered_tiers = [existing_runs[k] for k in ("cloud", "balanced", "colab", "utility") if k in existing_runs]
        payload = {
            "benchmark": "Yudian-Live-4Tier-MultiOption-Shootout",
            "timestampUtc": datetime.now(timezone.utc).isoformat(),
            "gameBuild": {
                "product": "Yudian",
                "commit": "e14d9b9",
                "unityVersion": "6000.6.6f1",
                "scene": "Assets/Yudian/Scenes/Player.unity",
                "mode": "standalone-development-unfocused-virtual-input",
                "resolution": "1280x720",
            },
            "harness": {
                "path": "examples/yudian_multi_tier_eval.py",
                "steps": 6,
                "optionsPerStep": 4,
                "preferUtility": False,
                "hardcodedOptionUtilities": False,
                "decisionEndpoint": f"http://127.0.0.1:{args.port}/v1/decide",
            },
            "tiers": ordered_tiers,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
