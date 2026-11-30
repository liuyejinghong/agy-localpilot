"""Core controller primitives over BridgeClient (pure stdlib)."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from ..runtime.bridge_client import BridgeClient, BridgeError


def wait_until(
    predicate: Callable[[], Any],
    *,
    timeout: float = 10.0,
    poll_hz: float = 15.0,
) -> Any:
    """Poll `predicate()` until it returns a truthy value or `timeout` expires."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    interval = 1.0 / max(1.0, float(poll_hz))
    while True:
        val = predicate()
        if val:
            return val
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(interval, remaining))


def find_ui(
    snapshot: dict[str, Any],
    *,
    text: str | None = None,
    path: str | None = None,
    role: str | None = None,
    exact: bool = False,
) -> dict[str, Any] | None:
    """Locate the first matching element in a `ui_snapshot()` response."""
    elements = snapshot.get("elements") if isinstance(snapshot, dict) else None
    if not isinstance(elements, list):
        return None
    text_q = text.lower() if text is not None else None
    path_q = path.lower() if path is not None else None
    role_q = role.lower() if role is not None else None

    for el in elements:
        if not isinstance(el, dict):
            continue
        if role_q is not None and str(el.get("role", "")).lower() != role_q:
            continue
        if path_q is not None:
            el_path = str(el.get("path", "")).lower()
            if (el_path != path_q) if exact else (path_q not in el_path):
                continue
        if text_q is not None:
            el_text = str(el.get("text", el.get("label", ""))).lower()
            if (el_text != text_q) if exact else (text_q not in el_text):
                continue
        return el
    return None


def pointer_move(bridge: BridgeClient, x: float, y: float) -> dict[str, Any]:
    return bridge.pointer(action="move", x=float(x), y=float(y))


def pointer_click(
    bridge: BridgeClient,
    x: float,
    y: float,
    *,
    button: str = "left",
    hold_sec: float = 0.03,
) -> dict[str, Any]:
    """Click at normalized screen coordinates `(x, y)` in `[0, 1]`."""
    bridge.pointer(action="move", x=float(x), y=float(y))
    bridge.pointer(action="down", x=float(x), y=float(y), button=button)
    try:
        if hold_sec > 0:
            time.sleep(hold_sec)
    finally:
        res = bridge.pointer(action="up", x=float(x), y=float(y), button=button)
    return res


def pointer_drag(
    bridge: BridgeClient,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    steps: int = 8,
    duration_sec: float = 0.25,
    button: str = "left",
) -> dict[str, Any]:
    """Smoothly drag the pointer from `(x0, y0)` to `(x1, y1)` in normalized screen space."""
    n = max(1, int(steps))
    step_dt = max(0.0, float(duration_sec)) / n
    bridge.pointer(action="move", x=float(x0), y=float(y0))
    bridge.pointer(action="down", x=float(x0), y=float(y0), button=button)
    try:
        for i in range(1, n + 1):
            frac = i / n
            cx = x0 + (x1 - x0) * frac
            cy = y0 + (y1 - y0) * frac
            bridge.pointer(action="move", x=float(cx), y=float(cy))
            if step_dt > 0:
                time.sleep(step_dt)
    finally:
        res = bridge.pointer(action="up", x=float(x1), y=float(y1), button=button)
    return res


def scroll(bridge: BridgeClient, delta_y: float, *, x: float = 0.5, y: float = 0.5) -> dict[str, Any]:
    return bridge.pointer(action="scroll", x=float(x), y=float(y), deltaY=float(delta_y))


def press_key(bridge: BridgeClient, key: str, *, hold_sec: float = 0.05) -> dict[str, Any]:
    """Press and release a single key cleanly."""
    bridge.input(action="key_down", key=key)
    try:
        if hold_sec > 0:
            time.sleep(hold_sec)
    finally:
        res = bridge.input(action="key_up", key=key)
    return res


def hold_keys(
    bridge: BridgeClient,
    keys: Sequence[str],
    *,
    duration_sec: float = 0.2,
) -> None:
    """Hold one or more keys for `duration_sec`, always releasing them in `finally`."""
    pressed: list[str] = []
    try:
        for key in keys:
            bridge.input(action="key_down", key=key)
            pressed.append(key)
        if duration_sec > 0:
            time.sleep(duration_sec)
    finally:
        for key in reversed(pressed):
            try:
                bridge.input(action="key_up", key=key)
            except BridgeError:
                pass


def click_ui(
    bridge: BridgeClient,
    *,
    text: str | None = None,
    path: str | None = None,
    role: str | None = None,
    exact: bool = False,
    prefer_semantic: bool = True,
) -> bool:
    """Click a UI element via `ui_act`, falling back to normalized `pointer_click`."""
    if prefer_semantic:
        try:
            args: dict[str, Any] = {"action": "click"}
            if path is not None:
                args["path"] = path
            if text is not None:
                args["text"] = text
            if role is not None:
                args["role"] = role
            bridge.ui_act(**args)
            return True
        except BridgeError:
            pass

    snap = bridge.ui_snapshot()
    el = find_ui(snap, text=text, path=path, role=role, exact=exact)
    if el is None:
        return False
    cx = el.get("cx", el.get("x"))
    cy = el.get("cy", el.get("y"))
    if cx is None or cy is None:
        return False
    pointer_click(bridge, float(cx), float(cy))
    return True
