"""3D/2D character controller helpers (pure stdlib)."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

from ..runtime.bridge_client import BridgeClient, BridgeError
from .core import press_key


def _unpack_pose(pose: Sequence[float]) -> tuple[float, float, float]:
    """Normalize `(x, z, yaw_deg)` or `(x, y, z, yaw_deg)` into `(x, z, yaw_deg)`."""
    if len(pose) == 3:
        return float(pose[0]), float(pose[1]), float(pose[2])
    if len(pose) >= 4:
        return float(pose[0]), float(pose[2]), float(pose[3])
    raise ValueError(f"Expected pose of length 3 or 4, got {len(pose)}")


def _unpack_target(target: Sequence[float]) -> tuple[float, float]:
    if len(target) == 2:
        return float(target[0]), float(target[1])
    if len(target) >= 3:
        return float(target[0]), float(target[2])
    raise ValueError(f"Expected target of length 2 or 3, got {len(target)}")


def _angle_diff_deg(target_deg: float, current_deg: float) -> float:
    diff = (target_deg - current_deg + 180.0) % 360.0 - 180.0
    return diff


def look_at(
    bridge: BridgeClient,
    target: Sequence[float],
    *,
    read_pose: Callable[[BridgeClient], Sequence[float]],
    tolerance_deg: float = 5.0,
    sensitivity: float = 0.004,
    timeout: float = 3.0,
    tick_hz: float = 15.0,
) -> bool:
    """Rotate character/camera yaw via relative pointer deltas until facing `target`."""
    tx, tz = _unpack_target(target)
    deadline = time.monotonic() + max(0.05, float(timeout))
    dt = 1.0 / max(1.0, float(tick_hz))

    while True:
        cx, cz, yaw_deg = _unpack_pose(read_pose(bridge))
        desired_yaw = math.degrees(math.atan2(tx - cx, tz - cz))
        err = _angle_diff_deg(desired_yaw, yaw_deg)
        if abs(err) <= tolerance_deg:
            return True
        if time.monotonic() >= deadline:
            return False

        step_dx = max(-0.15, min(0.15, err * sensitivity))
        bridge.pointer(action="delta", dx=step_dx, dy=0.0)
        time.sleep(min(dt, max(0.0, deadline - time.monotonic())))


def walk_to(
    bridge: BridgeClient,
    target: Sequence[float],
    *,
    read_pose: Callable[[BridgeClient], Sequence[float]],
    tolerance: float = 1.0,
    timeout: float = 10.0,
    sprint: bool = False,
    sprint_key: str = "leftShift",
    tick_hz: float = 15.0,
) -> bool:
    """Move a character toward `target` using WASD relative to character yaw."""
    tx, tz = _unpack_target(target)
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
            cx, cz, yaw_deg = _unpack_pose(read_pose(bridge))
            dx = tx - cx
            dz = tz - cz
            dist = math.hypot(dx, dz)
            if dist <= tolerance:
                return True
            if time.monotonic() >= deadline:
                return False

            # Transform world delta into character-local forward/right components.
            yaw_rad = math.radians(yaw_deg)
            fwd = dx * math.sin(yaw_rad) + dz * math.cos(yaw_rad)
            right = dx * math.cos(yaw_rad) - dz * math.sin(yaw_rad)

            desired: set[str] = set()
            if fwd > 0.2 * dist:
                desired.add("w")
            elif fwd < -0.2 * dist:
                desired.add("s")
            if right > 0.2 * dist:
                desired.add("d")
            elif right < -0.2 * dist:
                desired.add("a")
            if sprint and desired:
                desired.add(sprint_key)

            _sync_keys(desired)
            time.sleep(min(dt, max(0.0, deadline - time.monotonic())))
    finally:
        for k in list(held):
            try:
                bridge.input(action="key_up", key=k)
            except BridgeError:
                pass


def go_and_press(
    bridge: BridgeClient,
    target: Sequence[float],
    *,
    read_pose: Callable[[BridgeClient], Sequence[float]],
    interact_key: str = "e",
    tolerance: float = 1.5,
    timeout: float = 12.0,
    face_target: bool = False,
    hold_sec: float = 0.08,
    sprint: bool = False,
) -> bool:
    """Walk to `target`, optionally look at it, and press `interact_key`."""
    t0 = time.monotonic()
    arrived = walk_to(
        bridge,
        target,
        read_pose=read_pose,
        tolerance=tolerance,
        timeout=timeout,
        sprint=sprint,
    )
    if not arrived:
        return False
    if face_target:
        rem = max(0.2, timeout - (time.monotonic() - t0))
        look_at(bridge, target, read_pose=read_pose, timeout=min(2.5, rem))
    press_key(bridge, interact_key, hold_sec=hold_sec)
    return True
