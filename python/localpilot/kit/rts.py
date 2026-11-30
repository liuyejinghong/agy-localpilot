"""RTS & city-builder controller helpers (pure stdlib)."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

from ..runtime.bridge_client import BridgeClient, BridgeError
from .core import pointer_drag, pointer_move, wait_until


def frame_world_point(
    bridge: BridgeClient,
    target_x: float,
    target_z: float,
    *,
    read_camera_pos: Callable[[BridgeClient], tuple[float, float]],
    pan_keys: tuple[str, str, str, str] = ("w", "a", "s", "d"),
    tolerance: float = 2.0,
    timeout: float = 5.0,
    tick_hz: float = 15.0,
) -> bool:
    """Pan an RTS camera via directional keys until `(cam_x, cam_z)` is within `tolerance`."""
    key_up, key_left, key_down, key_right = pan_keys
    deadline = time.monotonic() + max(0.05, float(timeout))
    dt = 1.0 / max(1.0, float(tick_hz))
    held: set[str] = set()

    def _sync_keys(desired: set[str]) -> None:
        for k in list(held - desired):
            bridge.input(action="key_up", key=k)
            held.discard(k)
        for k in list(desired - held):
            bridge.input(action="key_down", key=k)
            held.add(k)

    try:
        while True:
            cx, cz = read_camera_pos(bridge)
            dx = target_x - cx
            dz = target_z - cz
            if math.hypot(dx, dz) <= tolerance:
                return True
            if time.monotonic() >= deadline:
                return False

            desired: set[str] = set()
            if dx > tolerance * 0.4:
                desired.add(key_right)
            elif dx < -tolerance * 0.4:
                desired.add(key_left)
            if dz > tolerance * 0.4:
                desired.add(key_up)
            elif dz < -tolerance * 0.4:
                desired.add(key_down)

            _sync_keys(desired)
            time.sleep(min(dt, max(0.0, deadline - time.monotonic())))
    finally:
        for k in list(held):
            try:
                bridge.input(action="key_up", key=k)
            except BridgeError:
                pass


def scan_valid_placement(
    bridge: BridgeClient,
    check_valid: Callable[[BridgeClient], bool],
    *,
    origin: tuple[float, float] = (0.5, 0.5),
    radius: float = 0.35,
    rings: int = 4,
    points_per_ring: int = 8,
    settle_sec: float = 0.03,
) -> tuple[float, float] | None:
    """Scan concentric rings in normalized screen space to find a valid building placement."""
    ox, oy = origin
    candidates: list[tuple[float, float]] = [(ox, oy)]
    n_rings = max(1, int(rings))
    n_pts = max(4, int(points_per_ring))

    for r_idx in range(1, n_rings + 1):
        r = radius * (r_idx / n_rings)
        for p_idx in range(n_pts):
            angle = (2.0 * math.pi * p_idx) / n_pts
            px = min(0.95, max(0.05, ox + r * math.cos(angle)))
            py = min(0.95, max(0.05, oy + r * math.sin(angle)))
            candidates.append((px, py))

    for px, py in candidates:
        pointer_move(bridge, px, py)
        if settle_sec > 0:
            time.sleep(settle_sec)
        if check_valid(bridge):
            return (px, py)
    return None


def drag_box(
    bridge: BridgeClient,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    steps: int = 10,
    duration_sec: float = 0.25,
    button: str = "left",
) -> dict[str, Any]:
    """Perform an RTS marquee box selection drag in normalized screen coordinates."""
    return pointer_drag(
        bridge,
        x0,
        y0,
        x1,
        y1,
        steps=steps,
        duration_sec=duration_sec,
        button=button,
    )


def wait_stage_advance(
    bridge: BridgeClient,
    read_stage: Callable[[BridgeClient], Any],
    *,
    from_stage: Any = None,
    target_stage: Any = None,
    timeout: float = 30.0,
    poll_hz: float = 10.0,
) -> Any:
    """Wait until game/construction stage advances past `from_stage` or reaches `target_stage`."""
    initial = read_stage(bridge) if from_stage is None and target_stage is None else from_stage

    def _check() -> Any:
        cur = read_stage(bridge)
        if target_stage is not None:
            return cur if cur == target_stage else None
        if cur != initial:
            return cur
        return None

    return wait_until(_check, timeout=timeout, poll_hz=poll_hz)
