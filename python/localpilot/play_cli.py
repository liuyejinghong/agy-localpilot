"""Computer-Use-style blind playtester CLI (`agy-localpilot play ...`) over com.localpilot.bridge.

Strictly exposes ONLY player-observable actions (look/click/hover/drag/scroll/key/type/wait)
with zero internal memory/reflection peeking (`eval_field` / `ui_snapshot` are never exposed
to the playtester). An explicit `audit` subcommand is provided separately for post-run
coordinator hygiene verification.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from .runtime.bridge_client import BridgeClient, BridgeError
from .runtime.hygiene import compute_frame_diff_pct, draw_coord_grid, run_hygiene_audit


def _normalize_coord(val: float) -> float:
    """Accept either 0..1000 grid coordinates or 0.0..1.0 normalized coordinates."""
    v = float(val)
    if v > 1.0:
        v = v / 1000.0
    return max(0.0, min(1.0, v))


def _next_step_prefix(out_dir: Path, action: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    counter_file = out_dir / ".step_counter"
    n = 0
    if counter_file.exists():
        try:
            n = int(counter_file.read_text(encoding="utf-8").strip())
        except ValueError:
            n = 0
    n += 1
    counter_file.write_text(str(n), encoding="utf-8")
    return f"step_{n:03d}_{action}"


def _connect_bridge(args: argparse.Namespace) -> BridgeClient:
    timeout = float(getattr(args, "timeout", 15.0))
    if getattr(args, "socket", None) or getattr(args, "tcp_port", None):
        return BridgeClient(
            socket_path=getattr(args, "socket", None),
            tcp_port=getattr(args, "tcp_port", None),
            timeout=timeout,
        )
    bridge_json = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
    if bridge_json:
        return BridgeClient.from_discovery_file(bridge_json, timeout=timeout)
    if getattr(args, "project", None):
        return BridgeClient.from_project(args.project, timeout=timeout)
    raise BridgeError("Specify --bridge-json <path>, --project <unity_dir>, --socket <uds>, or --tcp-port <port>")


def _capture_and_save(
    bridge: BridgeClient,
    out_dir: Path,
    prefix: str,
    *,
    full_res: bool,
    max_width: int,
    max_height: int,
    quality: int,
    grid: bool,
) -> dict[str, Any]:
    cap = bridge.capture(
        fresh=True,
        quality=quality,
        full_res=full_res,
        max_width=0 if full_res else max_width,
        max_height=0 if full_res else max_height,
    )
    clean_path = out_dir / f"{prefix}.jpg"
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_path.write_bytes(cap.jpeg)

    grid_path_str = ""
    if grid:
        grid_path = out_dir / f"{prefix}_grid.jpg"
        if draw_coord_grid(cap.jpeg, grid_path):
            grid_path_str = str(grid_path)

    return {
        "bytes": cap.jpeg,
        "cleanFrame": str(clean_path),
        "gridFrame": grid_path_str,
        "width": cap.width,
        "height": cap.height,
        "t": round(cap.t, 3),
        "frame": cap.frame,
    }


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        frame = payload.get("gridFrame") or payload.get("cleanFrame") or payload.get("framePath") or ""
        diff = payload.get("changedPct")
        diff_str = f" diff={diff}%" if diff is not None else ""
        print(f"[play:{payload.get('action', 'op')}] ok={payload.get('ok')} {payload.get('width', '')}x{payload.get('height', '')}{diff_str} {frame}".strip())


def run_play_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="agy-localpilot play",
        description="Background Computer-Use-style player actions over com.localpilot.bridge (zero internal peeking)",
    )
    sub = parser.add_subparsers(dest="play_cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--bridge-json", default=None, help="Path to standalone/editor bridge.json")
        p.add_argument("--project", default="", help="Unity project path containing Library/LocalPilot/bridge.json")
        p.add_argument("--socket", default=None, help="Explicit UDS path")
        p.add_argument("--tcp-port", type=int, default=None, help="Explicit TCP fallback port")
        p.add_argument("--timeout", type=float, default=15.0, help="RPC timeout seconds")
        p.add_argument("--out", default="/tmp/agy-localpilot-play", help="Directory to save captured frames")
        p.add_argument("--grid", action="store_true", help="Also emit a 0..1000 coordinate grid overlay image")
        p.add_argument("--full-res", action="store_true", help="Capture native full screen resolution")
        p.add_argument("--max-width", type=int, default=1920, help="Max HD capture width (default 1920)")
        p.add_argument("--max-height", type=int, default=1080, help="Max HD capture height (default 1080)")
        p.add_argument("--quality", type=int, default=88, help="JPEG quality (default 88)")
        p.add_argument("--json", action="store_true", help="Emit JSON output")

    p_look = sub.add_parser("look", help="Capture current HD game screen")
    _add_common(p_look)

    p_click = sub.add_parser("click", help="Click at (x, y) in 0..1000 grid coords or 0..1 normalized coords")
    p_click.add_argument("x", type=float)
    p_click.add_argument("y", type=float)
    p_click.add_argument("--button", default="left", choices=["left", "right", "middle"])
    p_click.add_argument("--double", action="store_true", help="Double click")
    p_click.add_argument("--hold", type=float, default=0.06, help="Button hold seconds")
    p_click.add_argument("--wait", type=float, default=0.45, help="Wait seconds after click before screenshot")
    _add_common(p_click)

    p_hover = sub.add_parser("hover", help="Move pointer to (x, y) without clicking")
    p_hover.add_argument("x", type=float)
    p_hover.add_argument("y", type=float)
    p_hover.add_argument("--wait", type=float, default=0.25)
    _add_common(p_hover)

    p_drag = sub.add_parser("drag", help="Drag pointer from (x1, y1) to (x2, y2)")
    p_drag.add_argument("x1", type=float)
    p_drag.add_argument("y1", type=float)
    p_drag.add_argument("x2", type=float)
    p_drag.add_argument("y2", type=float)
    p_drag.add_argument("--button", default="left", choices=["left", "right", "middle"])
    p_drag.add_argument("--duration", type=float, default=0.35)
    p_drag.add_argument("--wait", type=float, default=0.30)
    _add_common(p_drag)

    p_scroll = sub.add_parser("scroll", help="Scroll mouse wheel at (x, y) by delta")
    p_scroll.add_argument("x", type=float)
    p_scroll.add_argument("y", type=float)
    p_scroll.add_argument("delta", type=float)
    p_scroll.add_argument("--wait", type=float, default=0.35)
    _add_common(p_scroll)

    p_key = sub.add_parser("key", help="Press one or more keys (e.g. space, escape, w, 1)")
    p_key.add_argument("keys", nargs="+")
    p_key.add_argument("--hold", type=float, default=0.12)
    p_key.add_argument("--wait", type=float, default=0.35)
    _add_common(p_key)

    p_type = sub.add_parser("type", help="Type text into focused input")
    p_type.add_argument("text")
    p_type.add_argument("--wait", type=float, default=0.25)
    _add_common(p_type)

    p_wait = sub.add_parser("wait", help="Wait N seconds and capture current screen")
    p_wait.add_argument("seconds", type=float)
    _add_common(p_wait)

    p_audit = sub.add_parser("audit", help="Run deterministic UI/pixel/telemetry/clearance hygiene audit")
    p_audit.add_argument("--phase", default="day", choices=["day", "night", "storm"])
    p_audit.add_argument("--clearance", nargs="*", default=None, help="Optional 3D object name substrings")
    p_audit.add_argument("--min-fps", type=float, default=30.0)
    p_audit.add_argument("--max-hitch-ms", type=float, default=120.0)
    _add_common(p_audit)

    args = parser.parse_args(list(argv))
    out_dir = Path(args.out).expanduser()

    try:
        bridge = _connect_bridge(args)
    except BridgeError as exc:
        err = {"ok": False, "action": args.play_cmd, "error": str(exc)}
        _emit(err, args.json)
        return 2

    with bridge:
        if args.play_cmd == "audit":
            prefix = _next_step_prefix(out_dir, f"audit_{args.phase}")
            res = run_hygiene_audit(
                bridge,
                phase=args.phase,
                max_width=args.max_width,
                max_height=args.max_height,
                full_res=args.full_res,
                save_frame_path=out_dir / f"{prefix}.jpg",
                clearance_names=args.clearance,
                min_fps=args.min_fps,
                max_hitch_ms=args.max_hitch_ms,
            )
            payload = {"ok": res["passed"], "action": "audit", **res}
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(
                    f"[play:audit] passed={res['passed']} blockers={res['blockerCount']} "
                    f"warnings={res['warningCount']} frame={res['framePath']}"
                )
            return 0 if res["passed"] else 1

        prefix = _next_step_prefix(out_dir, args.play_cmd)
        if args.play_cmd == "look":
            cap = _capture_and_save(
                bridge, out_dir, prefix,
                full_res=args.full_res, max_width=args.max_width, max_height=args.max_height,
                quality=args.quality, grid=args.grid,
            )
            cap.pop("bytes", None)
            payload = {"ok": True, "action": "look", **cap}
            _emit(payload, args.json)
            return 0

        # Capture a lightweight pre-action frame for objective changedPct calculation
        before_bytes = b""
        try:
            before_bytes = bridge.capture(fresh=True, quality=60).jpeg
        except BridgeError:
            pass

        meta: dict[str, Any] = {}
        if args.play_cmd == "click":
            nx, ny = _normalize_coord(args.x), _normalize_coord(args.y)
            bridge.pointer(
                action="double_click" if args.double else "click",
                nx=nx, ny=ny, button=args.button, duration=args.hold,
            )
            meta = {"nx": round(nx, 4), "ny": round(ny, 4), "gridX": round(nx * 1000), "gridY": round(ny * 1000), "button": args.button}
            time.sleep(max(0.10, args.wait))
        elif args.play_cmd == "hover":
            nx, ny = _normalize_coord(args.x), _normalize_coord(args.y)
            bridge.pointer(action="move", nx=nx, ny=ny)
            meta = {"nx": round(nx, 4), "ny": round(ny, 4), "gridX": round(nx * 1000), "gridY": round(ny * 1000)}
            time.sleep(max(0.05, args.wait))
        elif args.play_cmd == "drag":
            nx1, ny1 = _normalize_coord(args.x1), _normalize_coord(args.y1)
            nx2, ny2 = _normalize_coord(args.x2), _normalize_coord(args.y2)
            bridge.pointer(
                action="drag", fromNx=nx1, fromNy=ny1, toNx=nx2, toNy=ny2,
                button=args.button, duration=args.duration,
            )
            meta = {"from": [round(nx1 * 1000), round(ny1 * 1000)], "to": [round(nx2 * 1000), round(ny2 * 1000)]}
            time.sleep(max(0.05, args.duration + args.wait))
        elif args.play_cmd == "scroll":
            nx, ny = _normalize_coord(args.x), _normalize_coord(args.y)
            bridge.pointer(action="scroll", nx=nx, ny=ny, delta=args.delta)
            meta = {"gridX": round(nx * 1000), "gridY": round(ny * 1000), "delta": args.delta}
            time.sleep(max(0.05, args.wait))
        elif args.play_cmd == "key":
            bridge.input(action="tap", keys=list(args.keys), duration=args.hold)
            meta = {"keys": list(args.keys), "hold": args.hold}
            time.sleep(max(0.05, args.hold + args.wait))
        elif args.play_cmd == "type":
            bridge.input(action="text", text=args.text)
            meta = {"length": len(args.text)}
            time.sleep(max(0.05, args.wait))
        elif args.play_cmd == "wait":
            secs = max(0.0, float(args.seconds))
            time.sleep(secs)
            meta = {"seconds": secs}

        cap = _capture_and_save(
            bridge, out_dir, prefix,
            full_res=args.full_res, max_width=args.max_width, max_height=args.max_height,
            quality=args.quality, grid=args.grid,
        )
        after_bytes = cap.pop("bytes", b"")
        changed_pct = compute_frame_diff_pct(before_bytes, after_bytes)
        payload = {"ok": True, "action": args.play_cmd, **meta, "changedPct": changed_pct, **cap}
        _emit(payload, args.json)
        return 0
