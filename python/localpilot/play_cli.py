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
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from .runtime.aesthetic import build_aesthetic_pack
from .runtime.bridge_client import BridgeClient, BridgeError
from .runtime.hygiene import (
    build_contact_sheet,
    compute_frame_diff_pct,
    discover_frames_csv,
    draw_coord_grid,
    run_hygiene_audit,
)
from .runtime.memory import SashMemory


def _memory_paths(out_dir: Path) -> tuple[Path, Path]:
    return out_dir / "memory.json", out_dir / "journal.jsonl"


def _record_play_memory(
    out_dir: Path,
    *,
    action: str,
    detail: str = "",
    t: float = 0.0,
    changed_pct: float | None = None,
    progressed: bool | None = None,
    outcome: str = "ok",
    grid_xy: tuple[int, int] | None = None,
    frame_path: str = "",
) -> dict[str, Any]:
    mem_path, journal_path = _memory_paths(out_dir)
    mem = SashMemory.load(mem_path)
    entry, status = mem.record_step(
        action,
        detail=detail,
        t=t,
        changed_pct=changed_pct,
        progressed=progressed,
        outcome=outcome,
        grid_xy=grid_xy,
        frame_path=frame_path,
    )
    mem.save(mem_path)
    SashMemory.append_journal(
        journal_path,
        {
            "kind": "step",
            "ts": round(time.time(), 3),
            **entry.to_dict(),
            "reflectionDue": status.due,
            "reflectionReasons": status.reasons,
        },
    )
    return {
        "reflectionDue": status.due,
        "reflectionReasons": status.reasons,
        "memoryBrief": mem.brief(),
    }


def _run_reflect_command(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_path, journal_path = _memory_paths(out_dir)
    mem = SashMemory.load(mem_path)
    pending_status = mem.check_reflection()
    blocker_val: str | None = "" if args.clear_blocker else args.blocker
    ep = mem.reflect(
        summary=args.summary,
        phase=args.phase or "",
        next_goal=args.next_goal or "",
        blocker=blocker_val,
        dead_ends=args.dead_end or (),
        bugs=args.bug or (),
        reasons=pending_status.reasons or ["manual"],
        keep_recent=args.keep_recent,
    )
    mem.save(mem_path)
    SashMemory.append_journal(
        journal_path,
        {
            "kind": "reflect",
            "ts": round(time.time(), 3),
            "episode": ep.to_dict(),
        },
    )
    payload = {
        "ok": True,
        "action": "reflect",
        "episode": ep.to_dict(),
        "memoryBrief": mem.brief(),
        "memoryPath": str(mem_path),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:reflect] episode=#{ep.episode_id} steps={ep.step_start}-{ep.step_end} "
            f"phase={ep.phase or '-'} nextGoal={ep.next_goal or '-'}"
        )
    return 0


def _run_memory_command(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser()
    mem_path, _ = _memory_paths(out_dir)
    if args.reset:
        mem = SashMemory()
        out_dir.mkdir(parents=True, exist_ok=True)
        mem.save(mem_path)
    else:
        mem = SashMemory.load(mem_path)
    status = mem.check_reflection()
    payload = {
        "ok": True,
        "action": "memory",
        "memoryPath": str(mem_path),
        "reflectionStatus": status.to_dict(),
        "memoryBrief": mem.brief(),
        "memory": mem.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:memory] steps={mem.total_steps} episodes={len(mem.episodes)} "
            f"sinceReflect={mem.steps_since_reflect} noProgress={mem.no_progress_streak} "
            f"phase={mem.current_phase or '-'} blocker={mem.open_blocker or '-'}"
        )
    return 0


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


def _build_critique_prompt(preset: str) -> str:
    if preset == "hud-slop":
        return (
            "Grade these unannotated game screenshots as a ruthless Steam player and Lead UI/UX Director "
            "(zero developer hints/excuses). Focus strictly on anti-AI-slop HUD & UX quality. "
            "Explicitly check and list P0/P1/P2 findings for: "
            "(1) Mixed icon styles (e.g. 2D wireframe mixed with 3D thumbnails), "
            "(2) SaaS/web dashboard chrome (pricing-card tiers, green online dots, huge bright yellow CTAs, terminal tickers), "
            "(3) Permanent HUD prose walls (multi-sentence paragraphs sitting on gameplay HUD instead of concise numbers/icons), "
            "(4) Progress-bar ticks or dividers slicing through text, "
            "(5) Duplicate disabled buttons repeating identical explanations, "
            "(6) Copy truncation, clipping, or overlapping labels. "
            "Cite concrete visible evidence from each screenshot; skip praise."
        )
    if preset == "terrain-3d":
        return (
            "Inspect these unannotated multi-angle game screenshots (including any camera-sweep contact sheet) "
            "as a ruthless Technical Artist and 3D Environment Lead (zero developer hints/excuses). "
            "List P0/P1/P2 findings for: "
            "(1) Terrain/collar seams, UV/normal breaks, or Z-fighting lines that shift between camera angles, "
            "(2) Floating or interpenetrating 3D props/vehicles/buildings, "
            "(3) Unexplained, D-clipped, or contradictory ground rings/overlays, "
            "(4) Day/night/storm lighting plausibility and contrast. "
            "Cite exact tiles/regions visible in the screenshots; skip praise."
        )
    return (
        "Grade these unannotated game screenshots as a ruthless Steam player and Game Director "
        "(zero developer hints/excuses). List P0/P1/P2 findings across 4 dimensions: "
        "(1) First-impression FTUE & visual symbol zero-guesswork (can a cold player understand every ground ring, icon, and button within 3 seconds?), "
        "(2) Anti-AI-slop HUD hierarchy (flag mixed 2D/3D icons, SaaS cards, permanent HUD prose walls, dividers slicing text, duplicate disabled buttons), "
        "(3) 3D readability, terrain seams / angle-shifting Z-fighting, lighting plausibility, and clipping, "
        "(4) Mechanic-vs-copy self-consistency across panels and ground visuals. "
        "Cite concrete visible evidence; skip praise."
    )


def _run_critique_command(args: argparse.Namespace) -> int:
    resolved_frames: list[str] = []
    for raw in args.frames:
        p = Path(raw).expanduser().resolve()
        if not p.exists() or not p.is_file():
            err = {"ok": False, "action": "critique", "error": f"Frame file not found: {p}"}
            _emit(err, args.json)
            return 2
        resolved_frames.append(str(p))

    agy_pi_bin = (
        Path(args.agy_pi).expanduser().resolve()
        if getattr(args, "agy_pi", None)
        else (Path.home() / ".gemini" / "config" / "plugins" / "agy-pi" / "bin" / "agy-pi.mjs")
    )
    prompt = _build_critique_prompt(args.preset)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".md", prefix="localpilot-critique-", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(prompt)
            tmp_path = Path(tf.name)

        cmd = [
            "node",
            str(agy_pi_bin),
            "review",
            "--no-context-files",
            "--allow-images",
            "--timeout-sec",
            str(args.timeout_sec),
            "--prompt-file",
            str(tmp_path),
            "--json",
        ]
        if args.model:
            cmd.extend(["--model", args.model])
        if args.thinking:
            cmd.extend(["--thinking", args.thinking])
        for frame_path in resolved_frames:
            cmd.extend(["--at", frame_path])

        if args.dry_run:
            payload = {
                "ok": True,
                "action": "critique",
                "dryRun": True,
                "preset": args.preset,
                "frames": resolved_frames,
                "command": cmd,
                "prompt": prompt,
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"[play:critique] dry-run preset={args.preset} frames={len(resolved_frames)}")
            return 0

        if not agy_pi_bin.exists():
            err = {"ok": False, "action": "critique", "error": f"agy-pi binary not found: {agy_pi_bin}"}
            _emit(err, args.json)
            return 2

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(30, int(args.timeout_sec) + 30),
        )
        parsed: Any = None
        stdout = (proc.stdout or "").strip()
        if stdout:
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                parsed = None
        ok = proc.returncode == 0
        payload = {
            "ok": ok,
            "action": "critique",
            "preset": args.preset,
            "frames": resolved_frames,
            "exitCode": proc.returncode,
            "result": parsed if parsed is not None else stdout,
            "stderr": (proc.stderr or "").strip(),
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"[play:critique] ok={ok} preset={args.preset} exitCode={proc.returncode}")
        return 0 if ok else 1
    except subprocess.TimeoutExpired as exc:
        err = {"ok": False, "action": "critique", "error": f"critique timed out after {exc.timeout}s"}
        _emit(err, args.json)
        return 1
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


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

    p_sweep = sub.add_parser(
        "sweep",
        help="Capture multi-angle camera pan/orbit frames + labeled contact sheet (exposes seams & Z-fighting)",
    )
    p_sweep.add_argument("--pattern", default="full", choices=["orbit", "pan", "full"])
    p_sweep.add_argument("--drag-button", default="right", choices=["right", "middle"])
    p_sweep.add_argument("--step-wait", type=float, default=0.35)
    p_sweep.add_argument("--no-sheet", action="store_true", help="Skip stitched contact sheet generation")
    _add_common(p_sweep)

    p_audit = sub.add_parser("audit", help="Run deterministic UI/pixel/telemetry/clearance hygiene audit")
    p_audit.add_argument("--phase", default="day", choices=["day", "night", "storm"])
    p_audit.add_argument("--clearance", nargs="*", default=None, help="Optional 3D object name substrings")
    p_audit.add_argument("--min-fps", type=float, default=30.0)
    p_audit.add_argument("--max-hitch-ms", type=float, default=120.0)
    p_audit.add_argument("--frames-csv", default=None, help="Optional frames.csv path for hitch auto-attribution")
    p_audit.add_argument("--perf-dir", default=None, help="Optional performance root directory containing */frames.csv")
    _add_common(p_audit)

    p_aesthetic = sub.add_parser(
        "aesthetic-pack",
        help="Bundle a 3-layer clean screenshot pack + manifest.json + rubric_prompt.md for blind aesthetic critique (offline)",
    )
    p_aesthetic.add_argument("--out", default="/tmp/agy-localpilot-play", help="Source play session directory")
    p_aesthetic.add_argument("--dest", default=None, help="Output directory (defaults to <out>/aesthetic_pack)")
    p_aesthetic.add_argument("--style-bible", default=None, help="Optional project style bible markdown path")
    p_aesthetic.add_argument("--stage", default="p0", choices=["p0", "p1", "p2", "release"])
    p_aesthetic.add_argument("--assets", nargs="*", default=None, help="Optional isolated 2x2 asset turntable image paths")
    p_aesthetic.add_argument("--frames", nargs="*", default=None, help="Optional explicit extra screenshot paths")
    p_aesthetic.add_argument("--max-frames", type=int, default=10, help="Max total packed frames (default 10)")
    p_aesthetic.add_argument("--max-width", type=int, default=1600, help="Max packed JPEG width (default 1600)")
    p_aesthetic.add_argument("--quality", type=int, default=88, help="Packed JPEG quality (default 88)")
    p_aesthetic.add_argument("--json", action="store_true", help="Emit JSON output")

    p_reflect = sub.add_parser(
        "reflect",
        help="Fold recent SASH sliding window into an episodic memory entry (offline, no Unity bridge required)",
    )
    p_reflect.add_argument("--out", default="/tmp/agy-localpilot-play", help="Play session directory containing memory.json")
    p_reflect.add_argument("--summary", required=True, help="Concise 1-2 sentence causal summary of recent steps")
    p_reflect.add_argument("--phase", default="", help="Current game phase label (e.g. title, build_solar, night_blackout)")
    p_reflect.add_argument("--next-goal", default="", help="Revised immediate goal after reflection")
    p_reflect.add_argument("--blocker", default=None, help="Current unresolved blocker (omit to keep existing)")
    p_reflect.add_argument("--clear-blocker", action="store_true", help="Explicitly clear openBlocker")
    p_reflect.add_argument("--dead-end", action="append", default=[], help="Action/location confirmed ineffective (repeatable)")
    p_reflect.add_argument("--bug", action="append", default=[], help="Observed bug/defect to log for audit merge (repeatable)")
    p_reflect.add_argument("--keep-recent", type=int, default=1, help="Number of trailing recent steps to keep as anchor (default 1)")
    p_reflect.add_argument("--json", action="store_true", help="Emit JSON output")

    p_memory = sub.add_parser(
        "memory",
        help="Inspect or reset SASH dual-timescale memory ledger (offline, no Unity bridge required)",
    )
    p_memory.add_argument("--out", default="/tmp/agy-localpilot-play", help="Play session directory containing memory.json")
    p_memory.add_argument("--reset", action="store_true", help="Reset memory.json to empty state")
    p_memory.add_argument("--json", action="store_true", help="Emit JSON output")

    p_critique = sub.add_parser(
        "critique",
        help="Run offline Tier-2 blind multimodal critique via agy-pi (resolves defaultReviewer unless --model set)",
    )
    p_critique.add_argument("frames", nargs="+", help="One or more screenshot or contact-sheet paths")
    p_critique.add_argument("--preset", default="full-director", choices=["full-director", "hud-slop", "terrain-3d"])
    p_critique.add_argument("--model", default=None, help="Optional external model override for agy-pi")
    p_critique.add_argument("--thinking", default=None, help="Optional thinking level for agy-pi")
    p_critique.add_argument("--timeout-sec", type=int, default=180)
    p_critique.add_argument("--agy-pi", default=None, help="Optional path to agy-pi.mjs")
    p_critique.add_argument("--dry-run", action="store_true", help="Print command & prompt without invoking agy-pi")
    p_critique.add_argument("--json", action="store_true", help="Emit JSON output")

    args = parser.parse_args(list(argv))
    if args.play_cmd == "critique":
        return _run_critique_command(args)
    if args.play_cmd == "reflect":
        return _run_reflect_command(args)
    if args.play_cmd == "memory":
        return _run_memory_command(args)
    if args.play_cmd == "aesthetic-pack":
        try:
            payload = build_aesthetic_pack(
                args.out,
                dest_dir=args.dest,
                style_bible_path=args.style_bible,
                stage=args.stage,
                asset_frames=args.assets,
                extra_frames=args.frames,
                max_frames=args.max_frames,
                max_width=args.max_width,
                quality=args.quality,
            )
        except Exception as exc:
            err = {"ok": False, "action": "aesthetic-pack", "error": str(exc)}
            _emit(err, args.json)
            return 2
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                f"[play:aesthetic-pack] ok=True stage={payload['stage']} "
                f"frames={payload['frameCount']} manifest={payload['manifestPath']}"
            )
        return 0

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
            frames_csv: Path | None = None
            if getattr(args, "frames_csv", None):
                frames_csv = Path(args.frames_csv).expanduser()
            elif getattr(args, "perf_dir", None):
                pdir = Path(args.perf_dir).expanduser()
                cands = sorted(
                    (p for p in pdir.rglob("frames.csv") if p.is_file()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if cands:
                    frames_csv = cands[0]
            else:
                bridge_json_arg = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
                frames_csv = discover_frames_csv(bridge_json_arg)

            bridge_started_at: float | None = None
            bj_path_raw = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
            if bj_path_raw:
                try:
                    bj_data = json.loads(Path(bj_path_raw).expanduser().read_text(encoding="utf-8"))
                    if isinstance(bj_data, dict) and isinstance(bj_data.get("startedAt"), (int, float)):
                        bridge_started_at = float(bj_data["startedAt"])
                except (OSError, json.JSONDecodeError):
                    bridge_started_at = None

            _, journal_path = _memory_paths(out_dir)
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
            )
            payload = {"ok": res["passed"], "action": "audit", **res}
            mem_path, _ = _memory_paths(out_dir)
            if mem_path.exists():
                mem = SashMemory.load(mem_path)
                payload["playtesterMemory"] = {
                    "episodeCount": len(mem.episodes),
                    "totalSteps": mem.total_steps,
                    "openBlocker": mem.open_blocker,
                    "deadEnds": list(mem.dead_ends),
                    "reportedBugs": list(mem.bugs),
                }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(
                    f"[play:audit] passed={res['passed']} blockers={res['blockerCount']} "
                    f"warnings={res['warningCount']} frame={res['framePath']}"
                )
            return 0 if res["passed"] else 1

        if args.play_cmd == "sweep":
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
                        (
                            "5_orbit_l",
                            lambda b=btn: bridge.pointer(
                                action="drag", fromNx=0.50, fromNy=0.50, toNx=0.34, toNy=0.48, button=b, duration=0.35
                            ),
                        ),
                        (
                            "6_orbit_r",
                            lambda b=btn: bridge.pointer(
                                action="drag", fromNx=0.50, fromNy=0.50, toNx=0.66, toNy=0.48, button=b, duration=0.35
                            ),
                        ),
                        ("7_zoom_out", lambda: bridge.pointer(action="scroll", nx=0.50, ny=0.50, delta=-2.5)),
                    ]
                )

            raw_frames: list[bytes] = []
            labels: list[str] = []
            frame_records: list[dict[str, Any]] = []
            zero_change_steps: list[str] = []
            prev_bytes = b""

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
                cur_bytes = cap.pop("bytes", b"")
                diff_pct = compute_frame_diff_pct(prev_bytes, cur_bytes) if prev_bytes else None
                if diff_pct is not None and diff_pct < 0.5:
                    zero_change_steps.append(label)
                prev_bytes = cur_bytes
                raw_frames.append(cur_bytes)
                labels.append(f"{label} ({diff_pct}%)" if diff_pct is not None else label)
                frame_records.append(
                    {
                        "label": label,
                        "path": cap["cleanFrame"],
                        "gridPath": cap["gridFrame"],
                        "changedPctFromPrev": diff_pct,
                    }
                )

            sheet_path_str = ""
            if not args.no_sheet and raw_frames:
                sheet_dest = out_dir / f"{prefix}_sheet.jpg"
                cols = 3 if len(raw_frames) >= 5 else 2
                if build_contact_sheet(raw_frames, labels, sheet_dest, cols=cols):
                    sheet_path_str = str(sheet_dest)

            warnings: list[dict[str, Any]] = []
            if len(zero_change_steps) >= 2:
                warnings.append(
                    {
                        "category": "visual_ui",
                        "severity": "warning",
                        "signature": "sweep:camera_unresponsive",
                        "summary": f"Camera sweep had {len(zero_change_steps)} near-zero change steps: {', '.join(zero_change_steps)}",
                    }
                )
            mem_fields = _record_play_memory(
                out_dir,
                action="sweep",
                detail=f"pattern={args.pattern}, zeroChange={len(zero_change_steps)}",
                t=0.0,
                progressed=len(zero_change_steps) < max(1, len(frame_records) - 1),
                frame_path=sheet_path_str,
            )
            payload = {
                "ok": True,
                "action": "sweep",
                "pattern": args.pattern,
                "frames": frame_records,
                "contactSheet": sheet_path_str,
                "zeroChangeSteps": zero_change_steps,
                "warnings": warnings,
                **mem_fields,
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(
                    f"[play:sweep] ok=True pattern={args.pattern} frames={len(frame_records)} "
                    f"zeroChange={len(zero_change_steps)} sheet={sheet_path_str}"
                )
            return 0

        prefix = _next_step_prefix(out_dir, args.play_cmd)
        if args.play_cmd == "look":
            cap = _capture_and_save(
                bridge, out_dir, prefix,
                full_res=args.full_res, max_width=args.max_width, max_height=args.max_height,
                quality=args.quality, grid=args.grid,
            )
            cap.pop("bytes", None)
            mem_fields = _record_play_memory(
                out_dir,
                action="look",
                detail="",
                t=float(cap.get("t", 0.0)),
                changed_pct=None,
                progressed=None,
                frame_path=str(cap.get("cleanFrame", "")),
            )
            payload = {"ok": True, "action": "look", **cap, **mem_fields}
            _emit(payload, args.json)
            return 0

        # Capture a lightweight pre-action frame for objective changedPct calculation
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
            bridge.pointer(
                action="double_click" if args.double else "click",
                nx=nx, ny=ny, button=args.button, duration=args.hold,
            )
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
            bridge.pointer(
                action="drag", fromNx=nx1, fromNy=ny1, toNx=nx2, toNy=ny2,
                button=args.button, duration=args.duration,
            )
            p1 = [round(nx1 * 1000), round(ny1 * 1000)]
            p2 = [round(nx2 * 1000), round(ny2 * 1000)]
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
        mem_fields = _record_play_memory(
            out_dir,
            action=args.play_cmd,
            detail=detail_str,
            t=float(cap.get("t", 0.0)),
            changed_pct=changed_pct,
            grid_xy=grid_xy,
            frame_path=str(cap.get("cleanFrame", "")),
        )
        payload = {"ok": True, "action": args.play_cmd, **meta, "changedPct": changed_pct, **cap, **mem_fields}
        _emit(payload, args.json)
        return 0
