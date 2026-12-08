"""Computer-Use-style blind playtester CLI (`agy-localpilot play ...`) over com.localpilot.bridge.

Offline analysis subcommands live in `play_offline.py`; this module handles CLI parsing
and live Unity bridge interactions (look/click/hover/drag/scroll/key/type/wait/sweep/audit).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from .play_offline import (
    emit_payload as _emit,
    memory_paths as _memory_paths,
    record_play_memory as _record_play_memory,
    run_aesthetic_pack_command as _run_aesthetic_pack_command,
    run_critique_command as _run_critique_command,
    run_decision_gate_command as _run_decision_gate_command,
    run_flip_gate_command as _run_flip_gate_command,
    run_memory_command as _run_memory_command,
    run_profile_hitches_command as _run_profile_hitches_command,
    run_reflect_command as _run_reflect_command,
)
from .runtime.bridge_client import BridgeClient, BridgeError
from .runtime.hygiene import (
    build_contact_sheet,
    compute_frame_diff_pct,
    discover_frames_csv,
    draw_coord_grid,
    run_hygiene_audit,
)
from .runtime.lifecycle import DEFAULT_FORBIDDEN_SAVE_TEXTS, run_restart_check
from .runtime.memory import SashMemory
from .runtime.profiler_sql import discover_hitch_profile_report
from .runtime.rules import resolve_rules_for_play
from .runtime.temporal import capture_action_clip


def _normalize_coord(val: float) -> float:
    """Accept either 0..1000 grid coordinates (> 1.0) or 0.0..1.0 normalized coordinates."""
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


def _build_play_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agy-localpilot play",
        description="PilotForge (领航工坊) — Blind Computer-Use playtester CLI over com.localpilot.bridge",
    )

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--bridge-json", default=None, help="Path to discovery bridge.json")
        p.add_argument("--project", default=None, help="Unity project dir containing Library/LocalPilot/bridge.json")
        p.add_argument("--socket", default=None, help="Explicit Unix domain socket path")
        p.add_argument("--tcp-port", type=int, default=None, help="Explicit localhost TCP port")
        p.add_argument("--timeout", type=float, default=15.0, help="RPC timeout seconds")
        p.add_argument("--out", default="/tmp/agy-localpilot-play", help="Directory for captured step frames")
        p.add_argument("--grid", action="store_true", help="Also emit a 0..1000 coordinate grid overlay frame")
        p.add_argument("--full-res", action="store_true", help="Capture at native window resolution (HD)")
        p.add_argument("--max-width", type=int, default=1920, help="Max capture width (default 1920)")
        p.add_argument("--max-height", type=int, default=1080, help="Max capture height (default 1080)")
        p.add_argument("--quality", type=int, default=88, help="JPEG quality 1..100")
        p.add_argument("--json", action="store_true", help="Emit JSON output")

    sub = parser.add_subparsers(dest="play_cmd", required=True)

    p_look = sub.add_parser("look", help="Capture current game screen (optionally with 0..1000 grid)")
    _add_common(p_look)

    p_click = sub.add_parser("click", help="Click at (x, y) in 0..1000 grid or 0..1 normalized coords")
    p_click.add_argument("x", type=float)
    p_click.add_argument("y", type=float)
    p_click.add_argument("--button", default="left", choices=["left", "right", "middle"])
    p_click.add_argument("--double", action="store_true")
    p_click.add_argument("--hold", type=float, default=0.06)
    p_click.add_argument("--wait", type=float, default=0.45, help="Seconds to wait before capturing post-click frame")
    p_click.add_argument("--expect", default="", help="Expected player-visible outcome before acting (logged to SASH)")
    p_click.add_argument("--watch-feedback", action="store_true", help="Run Before/After Decision 1 feedback gate")
    _add_common(p_click)

    p_hover = sub.add_parser("hover", help="Move cursor to (x, y) without clicking")
    p_hover.add_argument("x", type=float)
    p_hover.add_argument("y", type=float)
    p_hover.add_argument("--wait", type=float, default=0.25)
    _add_common(p_hover)

    p_drag = sub.add_parser("drag", help="Drag from (x1, y1) to (x2, y2)")
    p_drag.add_argument("x1", type=float)
    p_drag.add_argument("y1", type=float)
    p_drag.add_argument("x2", type=float)
    p_drag.add_argument("y2", type=float)
    p_drag.add_argument("--button", default="left", choices=["left", "right", "middle"])
    p_drag.add_argument("--duration", type=float, default=0.35)
    p_drag.add_argument("--wait", type=float, default=0.35)
    p_drag.add_argument("--expect", default="", help="Expected player-visible outcome before dragging")
    p_drag.add_argument("--watch-feedback", action="store_true", help="Run Before/After Decision 1 feedback gate")
    _add_common(p_drag)

    p_scroll = sub.add_parser("scroll", help="Scroll wheel at (x, y) by delta")
    p_scroll.add_argument("x", type=float)
    p_scroll.add_argument("y", type=float)
    p_scroll.add_argument("delta", type=float)
    p_scroll.add_argument("--wait", type=float, default=0.35)
    _add_common(p_scroll)

    p_key = sub.add_parser("key", help="Press one or more keys (e.g. space, escape, w, 1)")
    p_key.add_argument("keys", nargs="+")
    p_key.add_argument("--hold", type=float, default=0.12)
    p_key.add_argument("--wait", type=float, default=0.35)
    p_key.add_argument("--expect", default="", help="Expected player-visible outcome before pressing key")
    p_key.add_argument("--watch-feedback", action="store_true", help="Run Before/After Decision 1 feedback gate")
    _add_common(p_key)

    p_type = sub.add_parser("type", help="Type text into focused input")
    p_type.add_argument("text")
    p_type.add_argument("--wait", type=float, default=0.25)
    _add_common(p_type)

    p_wait = sub.add_parser("wait", help="Wait N seconds and capture current screen")
    p_wait.add_argument("seconds", type=float)
    p_wait.add_argument("--expect", default="", help="Expected progress during wait window")
    _add_common(p_wait)

    p_sweep = sub.add_parser(
        "sweep",
        help="Capture multi-angle camera pan/orbit frames + labeled contact sheet (exposes seams & Z-fighting)",
    )
    p_sweep.add_argument("--pattern", default="full", choices=["orbit", "pan", "full"])
    p_sweep.add_argument("--drag-button", default="right", choices=["right", "middle"])
    p_sweep.add_argument("--step-wait", type=float, default=0.35)
    p_sweep.add_argument("--no-sheet", action="store_true", help="Skip stitched contact sheet generation")
    p_sweep.add_argument("--strict", action="store_true", help="Exit 1 when camera sweep hits unresponsive steps")
    _add_common(p_sweep)

    p_input_smoke = sub.add_parser(
        "input-smoke",
        help="Smoke-test pan keys, rotate keys, pointer drag, and critical hotkeys for responsiveness",
    )
    p_input_smoke.add_argument("--pan-keys", default=None, help="Comma-separated pan keys (default w,a,s,d)")
    p_input_smoke.add_argument("--rotate-keys", default=None, help="Comma-separated rotate keys (default q,e)")
    p_input_smoke.add_argument("--hotkeys", default=None, help="Comma-separated UI/action hotkeys to test (e.g. b)")
    p_input_smoke.add_argument("--test-drag", default="right", choices=["left", "right", "none"])
    p_input_smoke.add_argument("--step-wait", type=float, default=0.25)
    p_input_smoke.add_argument("--rules", default=None, help="Optional path to .localpilot/rules.json")
    p_input_smoke.add_argument("--strict", action="store_true", help="Exit 1 if any check is unresponsive")
    _add_common(p_input_smoke)

    p_restart = sub.add_parser(
        "restart-check",
        help="Stop active Unity app, cold-relaunch with the same save root, and verify save discovery & loading",
    )
    p_restart.add_argument("--save-dir", required=True, help="Directory holding saved slot JSON files")
    p_restart.add_argument("--save-glob", default="*.json", help="Glob matching save files (default *.json)")
    p_restart.add_argument("--app", default=None, help="Path to standalone Yudian.app to relaunch")
    p_restart.add_argument("--relaunch-cmd", default=None, help="Explicit command string to cold-relaunch Unity")
    p_restart.add_argument("--data-root", default=None, help="Isolated YUDIAN_PLAYER_DATA_ROOT for relaunch")
    p_restart.add_argument("--allowed-root", default=None, help="Isolated YUDIAN_PLAYER_ALLOWED_ROOT for relaunch")
    p_restart.add_argument("--bridge-port", type=int, default=None, help="Optional AI bridge port to isolate & verify")
    p_restart.add_argument("--pid", type=int, default=None, help="Override running Unity PID to stop")
    p_restart.add_argument("--continue-text", default=None, help="Substring of title-screen Continue button to verify & click")
    p_restart.add_argument("--continue-name", default=None, help="Object name of title-screen Continue button")
    p_restart.add_argument("--forbidden-text", action="append", default=[], help="Extra forbidden load-error substrings")
    p_restart.add_argument("--wait-ready", type=float, default=20.0)
    p_restart.add_argument("--rules", default=None, help="Optional path to .localpilot/rules.json")
    _add_common(p_restart)

    p_clip = sub.add_parser(
        "clip",
        help="Capture continuous temporal action clip + full/ROI dual filmstrips + optional MP4",
    )
    p_clip.add_argument("--label", default="action", help="Short slug label for the clip")
    p_clip.add_argument("--duration", type=float, default=20.0, help="Capture duration in seconds (2..90)")
    p_clip.add_argument("--fps", type=float, default=1.5, help="Target sampling rate Hz (0.4..4.0)")
    p_clip.add_argument("--source", default="hd", choices=["hd", "ring"], help="Capture source mode (hd 1080p polling or 960x540 ring)")
    p_clip.add_argument("--tiles", type=int, default=12, choices=[9, 12], help="Storyboard tile count (9 or 12)")
    p_clip.add_argument("--focus-xy", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Explicit ROI center in 0..1000 or 0..1 coords")
    p_clip.add_argument("--click", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Optional trigger click right after t=0 pre-roll")
    p_clip.add_argument("--button", default="left", choices=["left", "right", "middle"], help="Mouse button for --click trigger")
    p_clip.add_argument("--key", nargs="+", default=None, help="Optional trigger key(s) right after t=0 pre-roll")
    p_clip.add_argument("--roi-scale", type=float, default=0.32, help="Normalized ROI width fraction (0.15..0.75)")
    p_clip.add_argument("--no-mp4", action="store_true", help="Skip ffmpeg MP4 encoding")
    _add_common(p_clip)

    p_audit = sub.add_parser("audit", help="Run deterministic UI/pixel/telemetry/clearance hygiene audit")
    p_audit.add_argument("--phase", default="day", choices=["day", "morning", "dusk", "night", "storm"])
    p_audit.add_argument("--clearance", nargs="*", default=None, help="Optional 3D object name substrings")
    p_audit.add_argument("--min-fps", type=float, default=30.0)
    p_audit.add_argument("--max-hitch-ms", type=float, default=120.0)
    p_audit.add_argument("--frames-csv", default=None, help="Optional frames.csv path for hitch auto-attribution")
    p_audit.add_argument("--perf-dir", default=None, help="Optional performance root directory containing */frames.csv")
    p_audit.add_argument("--hitch-report", default=None, help="Optional hitch-profile-report.json for all-thread attribution")
    p_audit.add_argument("--rules", default=None, help="Optional path to .localpilot/rules.json")
    p_audit.add_argument("--stall-threshold-sec", type=float, default=30.0)
    _add_common(p_audit)

    p_aesthetic = sub.add_parser("aesthetic-pack", help="Bundle 3-layer clean screenshot pack + manifest + rubric (offline)")
    p_aesthetic.add_argument("--out", default="/tmp/agy-localpilot-play")
    p_aesthetic.add_argument("--dest", default=None)
    p_aesthetic.add_argument("--style-bible", default=None)
    p_aesthetic.add_argument("--stage", default="p0", choices=["p0", "p1", "p2", "release"])
    p_aesthetic.add_argument("--assets", nargs="*", default=None)
    p_aesthetic.add_argument("--frames", nargs="*", default=None)
    p_aesthetic.add_argument("--max-frames", type=int, default=10)
    p_aesthetic.add_argument("--max-width", type=int, default=1600)
    p_aesthetic.add_argument("--quality", type=int, default=88)
    p_aesthetic.add_argument("--classifier", default="auto", choices=["auto", "decision1", "heuristic"])
    p_aesthetic.add_argument("--classifier-resolution", default="low", choices=["low", "medium", "high"])
    p_aesthetic.add_argument("--triage", default="auto", choices=["auto", "off"], help="Include suspicion/low-conf frames in Layer T")
    p_aesthetic.add_argument("--gate-report", default=None, help="Optional decision_gate_report.json for Layer T triage")
    p_aesthetic.add_argument("--json", action="store_true")

    p_reflect = sub.add_parser("reflect", help="Fold recent SASH sliding window into an episodic memory entry (offline)")
    p_reflect.add_argument("--out", default="/tmp/agy-localpilot-play")
    p_reflect.add_argument("--summary", required=True)
    p_reflect.add_argument("--phase", default="")
    p_reflect.add_argument("--next-goal", default="")
    p_reflect.add_argument("--blocker", default=None)
    p_reflect.add_argument("--clear-blocker", action="store_true")
    p_reflect.add_argument("--dead-end", action="append", default=[])
    p_reflect.add_argument("--bug", action="append", default=[])
    p_reflect.add_argument("--contradiction", action="append", default=[], help="Observed expectation-vs-outcome contradiction")
    p_reflect.add_argument("--idle-wait-sec", type=float, default=0.0, help="Passive dead wait duration in this window")
    p_reflect.add_argument("--boredom-note", default="", help="Core-driver / flow drop observation")
    p_reflect.add_argument("--keep-recent", type=int, default=1)
    p_reflect.add_argument("--json", action="store_true")

    p_memory = sub.add_parser("memory", help="Inspect or reset SASH dual-timescale memory ledger (offline)")
    p_memory.add_argument("--out", default="/tmp/agy-localpilot-play")
    p_memory.add_argument("--reset", action="store_true")
    p_memory.add_argument("--json", action="store_true")

    p_critique = sub.add_parser("critique", help="Run offline Tier-2 blind multimodal critique via agy-pi")
    p_critique.add_argument("frames", nargs="+")
    p_critique.add_argument(
        "--preset",
        default="full-director",
        choices=["full-director", "hud-slop", "terrain-3d", "diegetic-plausibility"],
    )
    p_critique.add_argument("--model", default=None)
    p_critique.add_argument("--thinking", default=None)
    p_critique.add_argument("--timeout-sec", type=int, default=180)
    p_critique.add_argument("--agy-pi", default=None)
    p_critique.add_argument("--blind-names", dest="blind_names", action="store_true", default=None, help="Scrub filenames to neutral evidence_NN before sending")
    p_critique.add_argument("--no-blind-names", dest="blind_names", action="store_false", help="Pass original file paths directly")
    p_critique.add_argument("--dry-run", action="store_true")
    p_critique.add_argument("--json", action="store_true")

    p_prof = sub.add_parser("profile-hitches", help="Analyze Unity Profiler .raw / report / Perfetto trace across ALL threads (offline)")
    p_prof.add_argument("--raw", default=None)
    p_prof.add_argument("--project", default=None)
    p_prof.add_argument("--analyzer-method", default=None, help="Optional C# static analyzer method override")
    p_prof.add_argument("--report", default=None)
    p_prof.add_argument("--trace", default=None)
    p_prof.add_argument("--out", default="/tmp/agy-localpilot-hitches")
    p_prof.add_argument("--threshold-ms", type=float, default=100.0)
    p_prof.add_argument("--json", action="store_true")

    p_flip = sub.add_parser("flip-gate", help="Run zero-token NVlabs/flip perceptual diff gate against golden frames (offline)")
    p_flip.add_argument("--ref", required=True)
    p_flip.add_argument("--test", required=True)
    p_flip.add_argument("--out", default="/tmp/agy-localpilot-flip")
    p_flip.add_argument("--skip-threshold", type=float, default=0.05)
    p_flip.add_argument("--fail-threshold", type=float, default=0.18)
    p_flip.add_argument("--ppd", type=float, default=67.0)
    p_flip.add_argument("--fail-on-regression", action="store_true")
    p_flip.add_argument("--json", action="store_true")

    p_gate = sub.add_parser("gate", help="Run fast Tier-0.5 Gemini Decision 1 video/visual pre-gate (offline)")
    p_gate.add_argument("targets", nargs="+", help="MP4 video, clip_*_meta.json, BEFORE+AFTER images, screenshot(s), or aesthetic_pack dir")
    p_gate.add_argument(
        "--preset",
        default="auto",
        choices=["auto", "clip-plausibility", "visual-redlines", "action-feedback", "pacing-flow"],
    )
    p_gate.add_argument("--resolution", default=None, choices=["low", "medium", "high", "ultra_high"])
    p_gate.add_argument("--reference", action="append", default=None, help="Optional golden/design reference image(s) for visual-redlines")
    p_gate.add_argument("--action-desc", default="", help="Short player action label for action-feedback preset")
    p_gate.add_argument("--timeline", default=None, help="Optional timeline/journal file for pacing-flow preset")
    p_gate.add_argument("--defect-threshold", type=float, default=0.65)
    p_gate.add_argument("--min-confidence", type=float, default=0.70)
    p_gate.add_argument("--max-workers", type=int, default=4)
    p_gate.add_argument("--out", default=None, help="Optional directory to save decision_gate_report.json")
    p_gate.add_argument("--fail-on-defect", action="store_true", help="Exit 1 when escalate_defect_detected")
    p_gate.add_argument("--dry-run", action="store_true")
    p_gate.add_argument("--json", action="store_true")

    return parser


def _handle_audit(bridge: BridgeClient, args: argparse.Namespace, out_dir: Path) -> int:
    prefix = _next_step_prefix(out_dir, f"audit_{args.phase}")
    frames_csv: Path | None = None
    bj_path_raw = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
    if getattr(args, "frames_csv", None):
        frames_csv = Path(args.frames_csv).expanduser()
    elif getattr(args, "perf_dir", None):
        pdir = Path(args.perf_dir).expanduser()
        cands = sorted((p for p in pdir.rglob("frames.csv") if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            frames_csv = cands[0]
    else:
        frames_csv = discover_frames_csv(bj_path_raw)

    bridge_started_at: float | None = None
    if bj_path_raw:
        try:
            bj_data = json.loads(Path(bj_path_raw).expanduser().read_text(encoding="utf-8"))
            if isinstance(bj_data, dict) and isinstance(bj_data.get("startedAt"), (int, float)):
                bridge_started_at = float(bj_data["startedAt"])
        except (OSError, json.JSONDecodeError):
            bridge_started_at = None

    hitch_report_path = (
        Path(args.hitch_report).expanduser()
        if getattr(args, "hitch_report", None)
        else discover_hitch_profile_report(bj_path_raw)
    )

    mem_path, journal_path = _memory_paths(out_dir)
    rules = resolve_rules_for_play(
        rules_path=getattr(args, "rules", None),
        project_path=getattr(args, "project", None),
        bridge_json_path=bj_path_raw,
        out_dir=out_dir,
    )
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
        frames_csv_path=frames_csv,
        journal_path=journal_path if journal_path.is_file() else None,
        bridge_started_at=bridge_started_at,
        hitch_profile_report_path=hitch_report_path,
        rules=rules if rules.get("rulesPath") else None,
        stall_threshold_sec=float(getattr(args, "stall_threshold_sec", 30.0) or 30.0),
    )
    payload = {"ok": res["passed"], "action": "audit", **res}
    if mem_path.exists():
        mem = SashMemory.load(mem_path)
        payload["playtesterMemory"] = {
            "episodeCount": len(mem.episodes),
            "totalSteps": mem.total_steps,
            "openBlocker": mem.open_blocker,
            "deadEnds": list(mem.dead_ends),
            "reportedBugs": list(mem.bugs),
            "contradictions": list(mem.contradictions),
            "totalIdleWaitSec": round(mem.total_idle_wait_sec, 1),
        }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:audit] passed={res['passed']} blockers={res['blockerCount']} "
            f"warnings={res['warningCount']} frame={res['framePath']}"
        )
    return 0 if res["passed"] else 1


def _handle_sweep(bridge: BridgeClient, args: argparse.Namespace, out_dir: Path) -> int:
    prefix = _next_step_prefix(out_dir, f"sweep_{args.pattern}")
    wait_s = max(0.05, float(args.step_wait))
    steps_plan: list[tuple[str, Any]] = [("0_base", None)]
    if args.pattern in ("pan", "full"):
        steps_plan.extend(
            [
                ("1_pan_w", lambda: bridge.input(action="tap", keys=["w"], duration=0.35)),
                ("2_pan_d", lambda: bridge.input(action="tap", keys=["d"], duration=0.35)),
                ("3_pan_s", lambda: bridge.input(action="tap", keys=["s"], duration=0.35)),
                ("4_pan_a", lambda: bridge.input(action="tap", keys=["a"], duration=0.35)),
            ]
        )
    if args.pattern in ("orbit", "full"):
        btn = args.drag_button
        steps_plan.extend(
            [
                ("5_orbit_l", lambda b=btn: bridge.pointer(action="drag", fromNx=0.50, fromNy=0.50, toNx=0.34, toNy=0.48, button=b, duration=0.35)),
                ("6_orbit_r", lambda b=btn: bridge.pointer(action="drag", fromNx=0.50, fromNy=0.50, toNx=0.66, toNy=0.48, button=b, duration=0.35)),
                ("7_zoom_out", lambda: bridge.pointer(action="scroll", nx=0.50, ny=0.50, delta=-2.5)),
            ]
        )

    raw_frames: list[bytes] = []
    labels: list[str] = []
    frame_records: list[dict[str, Any]] = []
    zero_change_steps: list[str] = []
    prev_bytes = b""
    last_t = 0.0

    for label, action_fn in steps_plan:
        if action_fn is not None:
            action_fn()
            time.sleep(wait_s)
        cap = _capture_and_save(
            bridge,
            out_dir,
            f"{prefix}_{label}",
            full_res=args.full_res,
            max_width=args.max_width,
            max_height=args.max_height,
            quality=args.quality,
            grid=args.grid,
        )
        last_t = float(cap.get("t", last_t))
        cur_bytes = cap.pop("bytes", b"")
        diff_pct = compute_frame_diff_pct(prev_bytes, cur_bytes) if prev_bytes else None
        if diff_pct is not None and diff_pct < 0.5:
            zero_change_steps.append(label)
        prev_bytes = cur_bytes
        raw_frames.append(cur_bytes)
        labels.append(f"{label} ({diff_pct}%)" if diff_pct is not None else label)
        frame_records.append(
            {"label": label, "path": cap["cleanFrame"], "gridPath": cap["gridFrame"], "changedPctFromPrev": diff_pct}
        )

    sheet_path_str = ""
    if not args.no_sheet and raw_frames:
        sheet_dest = out_dir / f"{prefix}_sheet.jpg"
        cols = 3 if len(raw_frames) >= 5 else 2
        if build_contact_sheet(raw_frames, labels, sheet_dest, cols=cols):
            sheet_path_str = str(sheet_dest)

    warnings: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    pan_steps = {"1_pan_w", "2_pan_d", "3_pan_s", "4_pan_a"}
    pan_dead = args.pattern in ("pan", "full") and pan_steps.issubset(set(zero_change_steps))
    if pan_dead or len(zero_change_steps) >= 3:
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": "sweep:camera_unresponsive",
                "summary": f"Camera sweep unresponsive ({len(zero_change_steps)} zero-change steps: {', '.join(zero_change_steps)})",
            }
        )
    elif len(zero_change_steps) >= 2:
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": "sweep:camera_unresponsive",
                "summary": f"Camera sweep had {len(zero_change_steps)} near-zero change steps: {', '.join(zero_change_steps)}",
            }
        )
    _, journal_path = _memory_paths(out_dir)
    SashMemory.append_journal(
        journal_path,
        {
            "kind": "sweep",
            "ts": round(time.time(), 3),
            "pattern": args.pattern,
            "zeroChangeSteps": zero_change_steps,
            "blockers": blockers,
            "warnings": warnings,
        },
    )
    mem_fields = _record_play_memory(
        out_dir,
        action="sweep",
        detail=f"pattern={args.pattern}, zeroChange={len(zero_change_steps)}",
        t=last_t,
        progressed=len(zero_change_steps) < max(1, len(frame_records) - 1),
        frame_path=sheet_path_str,
    )
    strict_fail = bool(getattr(args, "strict", False)) and bool(blockers)
    payload = {
        "ok": not strict_fail,
        "action": "sweep",
        "pattern": args.pattern,
        "frames": frame_records,
        "contactSheet": sheet_path_str,
        "zeroChangeSteps": zero_change_steps,
        "blockers": blockers,
        "warnings": warnings,
        **mem_fields,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:sweep] ok={payload['ok']} pattern={args.pattern} frames={len(frame_records)} "
            f"zeroChange={len(zero_change_steps)} blockers={len(blockers)} sheet={sheet_path_str}"
        )
    return 1 if strict_fail else 0


def _split_csv_arg(raw: str | None, fallback: Sequence[str]) -> list[str]:
    if raw is None:
        return [str(x).strip() for x in fallback if str(x).strip()]
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _handle_input_smoke(bridge: BridgeClient, args: argparse.Namespace, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    bj_raw = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
    rules = resolve_rules_for_play(
        rules_path=getattr(args, "rules", None),
        project_path=getattr(args, "project", None),
        bridge_json_path=bj_raw,
        out_dir=out_dir,
    )
    in_cfg = rules.get("inputSmoke") if isinstance(rules.get("inputSmoke"), dict) else {}
    pan_keys = _split_csv_arg(args.pan_keys, in_cfg.get("panKeys") or ("w", "a", "s", "d"))
    rotate_keys = _split_csv_arg(args.rotate_keys, in_cfg.get("rotateKeys") or ("q", "e"))
    hotkeys = _split_csv_arg(args.hotkeys, in_cfg.get("hotkeys") or ())
    wait_s = max(0.05, float(args.step_wait))

    def _snapshot_sig() -> tuple[bytes, int, list[str]]:
        jpg = b""
        try:
            jpg = bridge.capture(fresh=True, quality=65, max_width=960, max_height=540).jpeg
        except BridgeError:
            jpg = b""
        ui_texts: list[str] = []
        el_cnt = 0
        try:
            snap = bridge.ui_snapshot()
            els = snap.get("elements") if isinstance(snap, dict) else []
            if isinstance(els, list):
                el_cnt = len(els)
                ui_texts = sorted(
                    f"{el.get('name', '')}:{el.get('text', '')}"
                    for el in els
                    if isinstance(el, dict) and el.get("visible", True) and el.get("active", True)
                )[:64]
        except BridgeError:
            pass
        return jpg, el_cnt, ui_texts

    checks: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def _probe_action(name: str, category: str, fn: Any) -> dict[str, Any]:
        b_jpg, b_cnt, b_txt = _snapshot_sig()
        fn()
        time.sleep(wait_s)
        a_jpg, a_cnt, a_txt = _snapshot_sig()
        diff = compute_frame_diff_pct(b_jpg, a_jpg) if (b_jpg and a_jpg) else None
        ui_changed = (a_cnt != b_cnt) or (a_txt != b_txt)
        pixel_changed = (diff is not None and diff >= 0.4)
        responsive = bool(ui_changed or pixel_changed)
        rec = {
            "name": name,
            "category": category,
            "responsive": responsive,
            "changedPct": diff,
            "uiChanged": ui_changed,
        }
        checks.append(rec)
        return rec

    pan_results = [_probe_action(f"key:{k}", "pan", lambda k=k: bridge.input(action="tap", keys=[k], duration=0.25)) for k in pan_keys]
    if pan_results and not any(r["responsive"] for r in pan_results):
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": "input_smoke:camera_pan_dead",
                "summary": f"All pan keys ({','.join(pan_keys)}) produced zero screen/UI response",
            }
        )

    rot_results = [_probe_action(f"key:{k}", "rotate", lambda k=k: bridge.input(action="tap", keys=[k], duration=0.25)) for k in rotate_keys]
    if rot_results and not any(r["responsive"] for r in rot_results):
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": "input_smoke:camera_rotate_dead",
                "summary": f"Rotate keys ({','.join(rotate_keys)}) produced zero screen/UI response",
            }
        )

    if args.test_drag != "none":
        drag_res = _probe_action(
            f"drag:{args.test_drag}",
            "drag",
            lambda: bridge.pointer(
                action="drag", fromNx=0.50, fromNy=0.50, toNx=0.35, toNy=0.45, button=args.test_drag, duration=0.25
            ),
        )
        if not drag_res["responsive"]:
            warnings.append(
                {
                    "category": "visual_ui",
                    "severity": "warning",
                    "signature": f"input_smoke:drag_dead:{args.test_drag}",
                    "summary": f"{args.test_drag} pointer drag produced zero screen/UI response",
                }
            )

    for hk in hotkeys:
        hk_res = _probe_action(f"hotkey:{hk}", "hotkey", lambda hk=hk: bridge.input(action="tap", keys=[hk], duration=0.10))
        if not hk_res["responsive"]:
            blockers.append(
                {
                    "category": "visual_ui",
                    "severity": "blocker",
                    "signature": f"input_smoke:hotkey_unresponsive:{hk}",
                    "summary": f"Configured hotkey '{hk}' produced zero visual/UI change",
                }
            )

    _, journal_path = _memory_paths(out_dir)
    SashMemory.append_journal(
        journal_path,
        {
            "kind": "input_smoke",
            "ts": round(time.time(), 3),
            "checks": checks,
            "blockers": blockers,
            "warnings": warnings,
        },
    )
    passed = len(blockers) == 0
    payload = {
        "ok": passed,
        "passed": passed,
        "action": "input-smoke",
        "checks": checks,
        "blockerCount": len(blockers),
        "warningCount": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[play:input-smoke] passed={passed} checks={len(checks)} blockers={len(blockers)} warnings={len(warnings)}")
    if (not passed) or (getattr(args, "strict", False) and warnings):
        return 1
    return 0


def _handle_restart_check(args: argparse.Namespace, out_dir: Path) -> int:
    bj_raw = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
    if not bj_raw and getattr(args, "project", None):
        bj_raw = str(Path(args.project).expanduser().resolve() / "Library" / "LocalPilot" / "bridge.json")
    if not bj_raw:
        _emit({"ok": False, "action": "restart-check", "error": "Specify --bridge-json or --project"}, args.json)
        return 2

    rules = resolve_rules_for_play(
        rules_path=getattr(args, "rules", None),
        project_path=getattr(args, "project", None),
        bridge_json_path=bj_raw,
        out_dir=out_dir,
    )
    r_cfg = rules.get("restartCheck") if isinstance(rules.get("restartCheck"), dict) else {}
    forbidden = list(DEFAULT_FORBIDDEN_SAVE_TEXTS)
    for tok in [*(r_cfg.get("forbiddenTexts") or ()), *(args.forbidden_text or ())]:
        s = str(tok or "").strip()
        if s and s not in forbidden:
            forbidden.append(s)

    res = run_restart_check(
        bridge_json_path=bj_raw,
        save_dir=args.save_dir,
        save_glob=args.save_glob,
        relaunch_cmd=args.relaunch_cmd,
        app_path=args.app,
        data_root=args.data_root,
        allowed_root=args.allowed_root,
        bridge_port=args.bridge_port,
        pid=args.pid,
        forbidden_texts=forbidden,
        continue_text=args.continue_text or r_cfg.get("continueText"),
        continue_name=args.continue_name or r_cfg.get("continueName"),
        wait_ready_sec=float(args.wait_ready),
    )
    _, journal_path = _memory_paths(out_dir)
    SashMemory.append_journal(
        journal_path,
        {
            "kind": "restart_check",
            "ts": round(time.time(), 3),
            "passed": res["passed"],
            "oldPid": res.get("oldPid"),
            "newPid": res.get("newPid"),
            "blockers": res.get("blockers") or [],
            "warnings": res.get("warnings") or [],
        },
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:restart-check] passed={res['passed']} oldPid={res['oldPid']} newPid={res['newPid']} "
            f"saves={len(res['saveFiles'])} blockers={res['blockerCount']}"
        )
    return 0 if res["passed"] else 1


def _handle_clip(bridge: BridgeClient, args: argparse.Namespace, out_dir: Path) -> int:
    prefix = _next_step_prefix(out_dir, "clip")
    focus_xy = (
        (_normalize_coord(args.focus_xy[0]), _normalize_coord(args.focus_xy[1]))
        if getattr(args, "focus_xy", None)
        else None
    )
    click_xy = (
        (_normalize_coord(args.click[0]), _normalize_coord(args.click[1]))
        if getattr(args, "click", None)
        else None
    )
    res = capture_action_clip(
        bridge,
        out_dir,
        prefix,
        label=args.label,
        source=args.source,
        duration=args.duration,
        fps=args.fps,
        tiles=args.tiles,
        focus_xy=focus_xy,
        click_xy=click_xy,
        click_button=args.button,
        keys=args.key,
        roi_scale=args.roi_scale,
        full_res=args.full_res,
        max_width=args.max_width,
        max_height=args.max_height,
        quality=args.quality,
        no_mp4=args.no_mp4,
    )
    last_t = float(res.pop("lastGameT", 0.0))
    detail_str = (
        f"label={res['label']} src={res['sourceMode']} "
        f"duration={res['actualDurationSec']:.1f}s fps={res['actualFps']:.2f}"
    )
    mem_fields = _record_play_memory(
        out_dir,
        action="clip",
        detail=detail_str,
        t=last_t,
        progressed=res.get("frameCount", 0) >= 2,
        frame_path=str(res.get("filmstripPath", "")),
    )
    payload = {**res, **mem_fields}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:clip] ok=True label={res['label']} src={res['sourceMode']} "
            f"frames={res['frameCount']} actualFps={res['actualFps']} "
            f"filmstrip={res['filmstripPath']} roi={res['roiFilmstripPath']}"
        )
    return 0


def run_play_command(argv: Sequence[str]) -> int:
    parser = _build_play_parser()
    args = parser.parse_args(list(argv))

    offline_dispatch = {
        "critique": _run_critique_command,
        "gate": _run_decision_gate_command,
        "profile-hitches": _run_profile_hitches_command,
        "flip-gate": _run_flip_gate_command,
        "reflect": _run_reflect_command,
        "memory": _run_memory_command,
        "aesthetic-pack": _run_aesthetic_pack_command,
    }
    if args.play_cmd in offline_dispatch:
        return offline_dispatch[args.play_cmd](args)

    out_dir = Path(args.out).expanduser()

    if args.play_cmd == "restart-check":
        return _handle_restart_check(args, out_dir)

    try:
        bridge = _connect_bridge(args)
        with bridge:
            if args.play_cmd == "audit":
                return _handle_audit(bridge, args, out_dir)
            if args.play_cmd == "sweep":
                return _handle_sweep(bridge, args, out_dir)
            if args.play_cmd == "input-smoke":
                return _handle_input_smoke(bridge, args, out_dir)
            if args.play_cmd == "clip":
                return _handle_clip(bridge, args, out_dir)

            prefix = _next_step_prefix(out_dir, args.play_cmd)
            if args.play_cmd == "look":
                cap = _capture_and_save(
                    bridge, out_dir, prefix,
                    full_res=args.full_res, max_width=args.max_width, max_height=args.max_height,
                    quality=args.quality, grid=args.grid,
                )
                cap.pop("bytes", None)
                mem_fields = _record_play_memory(
                    out_dir, action="look", detail="", t=float(cap.get("t", 0.0)),
                    frame_path=str(cap.get("cleanFrame", "")),
                )
                _emit({"ok": True, "action": "look", **cap, **mem_fields}, args.json)
                return 0

            before_bytes = b""
            try:
                before_bytes = bridge.capture(fresh=True, quality=60).jpeg
            except BridgeError:
                pass

            meta: dict[str, Any] = {}
            detail_str = ""
            grid_xy: tuple[int, int] | None = None
            if args.play_cmd == "click":
                nx, ny = _normalize_coord(args.x), _normalize_coord(args.y)
                bridge.pointer(action="double_click" if args.double else "click", nx=nx, ny=ny, button=args.button, duration=args.hold)
                gx, gy = round(nx * 1000), round(ny * 1000)
                meta = {"nx": round(nx, 4), "ny": round(ny, 4), "gridX": gx, "gridY": gy, "button": args.button}
                detail_str = f"@{gx},{gy}({args.button})"
                grid_xy = (gx, gy)
                time.sleep(max(0.10, args.wait))
            elif args.play_cmd == "hover":
                nx, ny = _normalize_coord(args.x), _normalize_coord(args.y)
                bridge.pointer(action="move", nx=nx, ny=ny)
                gx, gy = round(nx * 1000), round(ny * 1000)
                meta = {"nx": round(nx, 4), "ny": round(ny, 4), "gridX": gx, "gridY": gy}
                detail_str = f"@{gx},{gy}"
                grid_xy = (gx, gy)
                time.sleep(max(0.05, args.wait))
            elif args.play_cmd == "drag":
                nx1, ny1 = _normalize_coord(args.x1), _normalize_coord(args.y1)
                nx2, ny2 = _normalize_coord(args.x2), _normalize_coord(args.y2)
                bridge.pointer(action="drag", fromNx=nx1, fromNy=ny1, toNx=nx2, toNy=ny2, button=args.button, duration=args.duration)
                p1, p2 = [round(nx1 * 1000), round(ny1 * 1000)], [round(nx2 * 1000), round(ny2 * 1000)]
                meta = {"from": p1, "to": p2}
                detail_str = f"{p1[0]},{p1[1]}->{p2[0]},{p2[1]}({args.button})"
                time.sleep(max(0.05, args.duration + args.wait))
            elif args.play_cmd == "scroll":
                nx, ny = _normalize_coord(args.x), _normalize_coord(args.y)
                bridge.pointer(action="scroll", nx=nx, ny=ny, delta=args.delta)
                gx, gy = round(nx * 1000), round(ny * 1000)
                meta = {"gridX": gx, "gridY": gy, "delta": args.delta}
                detail_str = f"@{gx},{gy}(delta={args.delta})"
                grid_xy = (gx, gy)
                time.sleep(max(0.05, args.wait))
            elif args.play_cmd == "key":
                bridge.input(action="tap", keys=list(args.keys), duration=args.hold)
                meta = {"keys": list(args.keys), "hold": args.hold}
                detail_str = f"keys={','.join(args.keys)}"
                time.sleep(max(0.05, args.hold + args.wait))
            elif args.play_cmd == "type":
                bridge.input(action="text", text=args.text)
                meta = {"length": len(args.text)}
                detail_str = f"len={len(args.text)}"
                time.sleep(max(0.05, args.wait))
            elif args.play_cmd == "wait":
                secs = max(0.0, float(args.seconds))
                time.sleep(secs)
                meta = {"seconds": secs}
                detail_str = f"{secs:.1f}s"

            cap = _capture_and_save(
                bridge, out_dir, prefix,
                full_res=args.full_res, max_width=args.max_width, max_height=args.max_height,
                quality=args.quality, grid=args.grid,
            )
            after_bytes = cap.pop("bytes", b"")
            changed_pct = compute_frame_diff_pct(before_bytes, after_bytes)

            expectation_txt = str(getattr(args, "expect", "") or "").strip()
            watch_fb = bool(getattr(args, "watch_feedback", False)) and args.play_cmd in ("click", "key", "drag")
            fb_payload: dict[str, Any] | None = None
            contradiction_txt = ""
            if watch_fb and before_bytes and cap.get("cleanFrame"):
                before_p = out_dir / f"{prefix}_before.jpg"
                before_p.write_bytes(before_bytes)
                act_desc = expectation_txt or f"Player ran {args.play_cmd} {detail_str}".strip()
                try:
                    from .runtime.decision_gate import run_action_feedback_gate

                    fb_payload = run_action_feedback_gate(
                        before_p,
                        cap["cleanFrame"],
                        action_desc=act_desc,
                        resolution="high",
                    )
                    if fb_payload.get("contradictionSummary"):
                        contradiction_txt = str(fb_payload["contradictionSummary"])
                    fb_blockers = []
                    fb_warnings = []
                    if fb_payload.get("decision") == "escalate_defect_detected":
                        for d in fb_payload.get("flaggedDefects") or ():
                            fb_blockers.append(
                                {
                                    "category": "visual_ui",
                                    "severity": "blocker",
                                    "signature": f"action_feedback:{d.get('check')}",
                                    "summary": f"{act_desc} -> {d.get('check')} (p={d.get('probability')})",
                                }
                            )
                    elif fb_payload.get("decision") == "escalate_low_confidence":
                        fb_warnings.append(
                            {
                                "category": "visual_ui",
                                "severity": "warning",
                                "signature": f"action_feedback:low_confidence:{prefix}",
                                "summary": str(fb_payload.get("reason") or "Low confidence action feedback"),
                            }
                        )
                    if fb_blockers or fb_warnings:
                        _, jp = _memory_paths(out_dir)
                        SashMemory.append_journal(
                            jp,
                            {
                                "kind": "action_feedback",
                                "ts": round(time.time(), 3),
                                "stepPrefix": prefix,
                                "blockers": fb_blockers,
                                "warnings": fb_warnings,
                            },
                        )
                except Exception as exc:
                    fb_payload = {"ok": False, "skippedReason": str(exc)}

            idle_wait_s = float(args.seconds) if args.play_cmd == "wait" and float(args.seconds) >= 10.0 else 0.0
            mem_fields = _record_play_memory(
                out_dir, action=args.play_cmd, detail=detail_str, t=float(cap.get("t", 0.0)),
                changed_pct=changed_pct, grid_xy=grid_xy, frame_path=str(cap.get("cleanFrame", "")),
                expectation=expectation_txt, contradiction=contradiction_txt, idle_wait_sec=idle_wait_s,
            )
            out_payload = {"ok": True, "action": args.play_cmd, **meta, "changedPct": changed_pct, **cap, **mem_fields}
            if fb_payload is not None:
                out_payload["actionFeedback"] = fb_payload
            _emit(out_payload, args.json)
            return 0
    except BridgeError as exc:
        _emit({"ok": False, "action": args.play_cmd, "error": str(exc)}, args.json)
        return 2
