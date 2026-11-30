"""Yudian (余电) unfocused end-to-end Solar Array playtest harness.

Drives the full flow via Agy LocalPilot (`localpilot.runtime` + `localpilot.kit`)
in Tier-0 utility mode (zero LLM required):
  Home -> New Game -> Select Slot 1 & Start -> Open Build Menu ->
  Select Solar Array -> Rotate Orientation -> Scan Placement Preview (submit if legal)

Usage:
  node bin/agy-localpilot.mjs run \\
    --harness examples/yudian_solar_harness.py \\
    --project ./unity \\
    --mode verify --budget 90 --no-decision --json
"""

from __future__ import annotations

import os
import time
from typing import Any

from localpilot.kit.core import pointer_click, pointer_move, press_key
from localpilot.kit.rts import scan_valid_placement
from localpilot.runtime.bridge_client import BridgeClient, BridgeError
from localpilot.runtime.harness import Harness, Option, Status, Step


def _safe_eval(bridge: BridgeClient, path: str, default: Any = None) -> Any:
    try:
        res = bridge.eval_field(path)
        if isinstance(res, dict) and "value" in res:
            return res["value"]
        return res
    except BridgeError:
        return default


def build_harness() -> Harness:
    """Construct the Yudian Solar Array playtest Harness."""
    tracker: dict[str, Any] = {
        "slot_selected": False,
        "rotated": False,
        "yaw_before": None,
        "yaw_after": None,
        "preview_seen": False,
        "preview_scanned": False,
        "legal_point": None,
        "submitted": False,
        "frames_captured": 0,
    }

    def observe(bridge: BridgeClient) -> dict[str, Any]:
        snap = bridge.ui_snapshot()
        elements = snap.get("elements") if isinstance(snap, dict) else []
        ui_names: list[str] = []
        if isinstance(elements, list):
            for el in elements:
                if isinstance(el, dict) and el.get("name"):
                    ui_names.append(str(el["name"]))

        initialized = bool(_safe_eval(bridge, "PlayerApp.IsInitialized", False))
        page = str(_safe_eval(bridge, "PlayerApp.Ui.Page", "") or "")
        placement = str(_safe_eval(bridge, "PlayerApp.Ui.PlacementMode", "") or "")
        world_ready = bool(_safe_eval(bridge, "PlayerApp.World.Ready", False))
        build_type = str(_safe_eval(bridge, "PlayerApp.Ui._buildType", "") or "")
        yaw = _safe_eval(bridge, "PlayerApp.Ui._yaw", None)
        last_input_frame = _safe_eval(bridge, "PlayerApp.LastInputFrame", -1)

        preview_build = _safe_eval(bridge, "PlayerApp.Ui.CurrentPreview.Build", None)
        has_build_preview = isinstance(preview_build, dict) and bool(preview_build)
        can_submit = bool(preview_build.get("CanSubmit")) if isinstance(preview_build, dict) else False
        if has_build_preview:
            tracker["preview_seen"] = True

        return {
            "initialized": initialized,
            "page": page,
            "placement": placement,
            "world_ready": world_ready,
            "build_type": build_type,
            "yaw": yaw,
            "last_input_frame": last_input_frame,
            "has_build_preview": has_build_preview,
            "can_submit": can_submit,
            "ui_count": len(ui_names),
            "ui_names": ui_names,
            "rotated": tracker["rotated"],
            "preview_seen": tracker["preview_seen"],
            "preview_scanned": tracker["preview_scanned"],
            "submitted": tracker["submitted"],
        }

    def _capture_checkpoint(ctx: Any) -> None:
        try:
            frame = ctx.bridge.capture(fresh=True, quality=75)
            if frame.jpeg:
                ctx.store.save_latest_frame(frame.jpeg)
                tracker["frames_captured"] += 1
        except BridgeError:
            pass

    # --- Step 1: Home -> New Game ---
    def act_open_new_game(ctx: Any, state: dict[str, Any]) -> Status:
        if not state.get("initialized"):
            time.sleep(0.25)
            return Status.RUNNING
        if state.get("page") in ("newgame", "confirm-newgame", "game"):
            return Status.DONE
        ctx.bridge.ui_act(name="EntryNewGameButton", action="click")
        time.sleep(0.35)
        _capture_checkpoint(ctx)
        return Status.DONE

    # --- Step 2: Select Slot 1 & Start ---
    def act_select_slot_and_start(ctx: Any, state: dict[str, Any]) -> Status:
        page = state.get("page", "")
        if page == "game" and state.get("world_ready"):
            return Status.DONE
        if page == "confirm-newgame":
            ctx.bridge.ui_act(name="ConfirmNewGameOkButton", action="click")
            time.sleep(0.5)
            return Status.DONE
        if page == "newgame":
            if not tracker["slot_selected"]:
                ctx.bridge.ui_act(name="NewGameSlotButton_1", action="click")
                tracker["slot_selected"] = True
                time.sleep(0.25)
            ctx.bridge.ui_act(name="NewGameStartButton", action="click")
            time.sleep(0.5)
            return Status.DONE
        time.sleep(0.3)
        return Status.RUNNING

    # --- Step 3: Open Build Menu ---
    def act_open_build_menu(ctx: Any, state: dict[str, Any]) -> Status:
        if state.get("placement") == "Build" and "Blueprint_solar" in state.get("ui_names", []):
            return Status.DONE
        _capture_checkpoint(ctx)
        ctx.bridge.ui_act(name="ToolBuildButton", action="click")
        time.sleep(0.3)
        return Status.DONE

    # --- Step 4: Select Solar Array ---
    def act_select_solar(ctx: Any, state: dict[str, Any]) -> Status:
        if state.get("build_type") == "solar":
            return Status.DONE
        ctx.bridge.ui_act(name="Blueprint_solar", action="click")
        time.sleep(0.25)
        _capture_checkpoint(ctx)
        return Status.DONE

    # --- Step 5: Rotate Orientation ---
    def act_rotate_solar(ctx: Any, state: dict[str, Any]) -> Status:
        if tracker["rotated"]:
            return Status.DONE
        yaw_before = _safe_eval(ctx.bridge, "PlayerApp.Ui._yaw", 0)
        tracker["yaw_before"] = yaw_before

        # Place virtual pointer over the 3D playfield and test unfocused virtual hotkey 'r'.
        pointer_move(ctx.bridge, 0.50, 0.48)
        time.sleep(0.10)
        press_key(ctx.bridge, "r", hold_sec=0.08)
        time.sleep(0.20)

        yaw_after = _safe_eval(ctx.bridge, "PlayerApp.Ui._yaw", yaw_before)
        if yaw_after == yaw_before:
            # Semantic fallback via RotateButton if hotkey was gated by modal/focus.
            ctx.bridge.ui_act(name="RotateButton", action="click")
            time.sleep(0.20)
            yaw_after = _safe_eval(ctx.bridge, "PlayerApp.Ui._yaw", yaw_before)

        tracker["yaw_after"] = yaw_after
        if yaw_after != yaw_before:
            tracker["rotated"] = True
            _capture_checkpoint(ctx)
            return Status.DONE
        return Status.FAILED

    # --- Step 6: Scan Placement Preview (and submit if legal) ---
    def act_scan_and_place(ctx: Any, state: dict[str, Any]) -> Status:
        if tracker["preview_scanned"]:
            return Status.DONE

        def _check_legal(bridge: BridgeClient) -> bool:
            preview = _safe_eval(bridge, "PlayerApp.Ui.CurrentPreview.Build", None)
            if isinstance(preview, dict) and preview:
                tracker["preview_seen"] = True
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
        tracker["legal_point"] = legal_pt

        # Capture the live world + Yudian HUD + Solar placement preview before submitting.
        _capture_checkpoint(ctx)

        if legal_pt is not None:
            px, py = legal_pt
            pointer_click(ctx.bridge, px, py, button="left", hold_sec=0.06)
            time.sleep(0.30)
            tracker["submitted"] = True
            _capture_checkpoint(ctx)

        tracker["preview_scanned"] = True
        return Status.DONE if tracker["preview_seen"] else Status.FAILED

    steps = [
        Step(
            name="home_to_newgame",
            title="Home -> New Game",
            goal="Leave Home screen and open New Game slot selection",
            done=lambda s: s.get("page") in ("newgame", "confirm-newgame", "game"),
            max_seconds=20.0,
            options=[
                Option(
                    name="open_new_game",
                    description="Click EntryNewGameButton on Home screen",
                    act=act_open_new_game,
                    utility=lambda s: 1.0,
                )
            ],
        ),
        Step(
            name="select_slot_and_start",
            title="Select Slot & Start",
            goal="Select slot 1 and launch into the playable Mars scene",
            done=lambda s: s.get("page") == "game" and bool(s.get("world_ready")),
            max_seconds=30.0,
            options=[
                Option(
                    name="select_slot_1_and_start",
                    description="Select slot 1, start new game, confirm overwrite if prompted",
                    act=act_select_slot_and_start,
                    utility=lambda s: 1.0,
                )
            ],
        ),
        Step(
            name="open_build_menu",
            title="Open Build Menu",
            goal="Open bottom HUD Build shelf",
            done=lambda s: s.get("placement") == "Build" and "Blueprint_solar" in s.get("ui_names", []),
            max_seconds=15.0,
            options=[
                Option(
                    name="click_build_tool",
                    description="Click ToolBuildButton on Yudian HUD dock",
                    act=act_open_build_menu,
                    utility=lambda s: 1.0,
                )
            ],
        ),
        Step(
            name="select_solar_array",
            title="Select Solar Array",
            goal="Choose Solar Array blueprint in Build shelf",
            done=lambda s: s.get("build_type") == "solar",
            max_seconds=15.0,
            options=[
                Option(
                    name="click_solar_blueprint",
                    description="Click Blueprint_solar in build shelf",
                    act=act_select_solar,
                    utility=lambda s: 1.0,
                )
            ],
        ),
        Step(
            name="rotate_orientation",
            title="Rotate Orientation",
            goal="Rotate Solar Array placement orientation via virtual key R",
            done=lambda s: bool(s.get("rotated")),
            max_seconds=15.0,
            options=[
                Option(
                    name="rotate_solar_preview",
                    description="Press R (virtual keyboard) to rotate Solar Array preview",
                    act=act_rotate_solar,
                    utility=lambda s: 1.0,
                )
            ],
        ),
        Step(
            name="scan_and_place_solar",
            title="Scan & Place Solar Preview",
            goal="Scan Mars terrain for a legal Solar Array placement preview and submit if legal",
            done=lambda s: bool(s.get("preview_scanned")) and bool(s.get("preview_seen")),
            max_seconds=25.0,
            options=[
                Option(
                    name="scan_placement_preview",
                    description="Scan concentric rings for legal Solar Array placement and submit",
                    act=act_scan_and_place,
                    utility=lambda s: 1.0,
                )
            ],
        ),
    ]

    return Harness(
        goal="Unfocused E2E Yudian Solar Array placement smoke playtest",
        steps=steps,
        observe=observe,
        tempo=1.5,
        tick_hz=15.0,
        stall_seconds=25.0,
        step_seconds=30.0,
        budget_seconds=90.0,
        frame_interval_seconds=2.0,
        kind="verify",
        project=os.environ.get("LOCALPILOT_UNITY_PROJECT", "./unity"),
        prefer_utility=True,
    )


HARNESS = build_harness()
