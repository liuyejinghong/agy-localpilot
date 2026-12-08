"""Offline subcommands for `agy-localpilot play` (reflect, memory, aesthetic-pack, profile-hitches, flip-gate, critique)."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .runtime.aesthetic import build_aesthetic_pack
from .runtime.memory import SashMemory
from .runtime.profiler_sql import query_perfetto_hitches


def memory_paths(out_dir: Path) -> tuple[Path, Path]:
    return out_dir / "memory.json", out_dir / "journal.jsonl"


def record_play_memory(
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
    expectation: str = "",
    contradiction: str = "",
    idle_wait_sec: float = 0.0,
) -> dict[str, Any]:
    mem_path, journal_path = memory_paths(out_dir)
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
        expectation=expectation,
        contradiction=contradiction,
        idle_wait_sec=idle_wait_sec,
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


def emit_payload(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif not payload.get("ok") and payload.get("error"):
        print(f"[play:{payload.get('action', 'op')}] ERROR: {payload['error']}", file=sys.stderr)
    else:
        frame = payload.get("gridFrame") or payload.get("cleanFrame") or payload.get("framePath") or ""
        diff = payload.get("changedPct")
        diff_str = f" diff={diff}%" if diff is not None else ""
        print(
            f"[play:{payload.get('action', 'op')}] ok={payload.get('ok')} "
            f"{payload.get('width', '')}x{payload.get('height', '')}{diff_str} {frame}".strip()
        )


def run_reflect_command(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_path, journal_path = memory_paths(out_dir)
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
        contradictions=getattr(args, "contradiction", None) or (),
        idle_wait_sec=float(getattr(args, "idle_wait_sec", 0.0) or 0.0),
        boredom_note=getattr(args, "boredom_note", "") or "",
    )
    mem.save(mem_path)
    SashMemory.append_journal(
        journal_path,
        {"kind": "reflect", "ts": round(time.time(), 3), "episode": ep.to_dict()},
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


def run_memory_command(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser()
    mem_path, _ = memory_paths(out_dir)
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


def run_aesthetic_pack_command(args: argparse.Namespace) -> int:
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
            classifier=getattr(args, "classifier", "auto"),
            classifier_resolution=getattr(args, "classifier_resolution", "low"),
            triage=getattr(args, "triage", "auto"),
            gate_report_path=getattr(args, "gate_report", None),
        )
    except Exception as exc:
        emit_payload({"ok": False, "action": "aesthetic-pack", "error": str(exc)}, args.json)
        return 2
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:aesthetic-pack] ok=True stage={payload['stage']} "
            f"frames={payload['frameCount']} manifest={payload['manifestPath']}"
        )
    return 0


def _escape_csharp_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "\\r").replace("\n", "\\n")


def run_profile_hitches_command(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    threshold_ms = float(args.threshold_ms)
    if not math.isfinite(threshold_ms) or threshold_ms <= 0.0:
        emit_payload(
            {"ok": False, "action": "profile-hitches", "error": f"--threshold-ms must be finite > 0, got {threshold_ms!r}"},
            args.json,
        )
        return 2

    report_path: Path | None = Path(args.report).expanduser().resolve() if args.report else None
    trace_path: Path | None = Path(args.trace).expanduser().resolve() if args.trace else None
    unity_summary = ""

    if args.raw:
        raw_path = Path(args.raw).expanduser().resolve()
        if not raw_path.is_file():
            emit_payload({"ok": False, "action": "profile-hitches", "error": f"Profiler .raw file not found: {raw_path}"}, args.json)
            return 2
        if not args.project:
            emit_payload(
                {"ok": False, "action": "profile-hitches", "error": "Analyzing a .raw file requires --project <unity_dir>"},
                args.json,
            )
            return 2

        project_dir = Path(args.project).expanduser().resolve()
        analyzer_method = getattr(args, "analyzer_method", None) or "Yudian.Editor.Performance.HitchProfileAnalyzer.AnalyzeFile"
        cand_report = out_dir / "hitch-profile-report.json"
        cand_trace = out_dir / "perfetto-trace.json"
        # Remove stale reports so a failed uloop invocation cannot silently read an older run
        if report_path is None:
            cand_report.unlink(missing_ok=True)
        if trace_path is None:
            cand_trace.unlink(missing_ok=True)

        csharp_code = (
            f'return {analyzer_method}("{_escape_csharp_string(str(raw_path))}", '
            f'"{_escape_csharp_string(str(out_dir))}", {threshold_ms});'
        )
        env = dict(os.environ)
        local_bin = str(Path.home() / ".local" / "bin")
        if local_bin not in env.get("PATH", ""):
            env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"

        try:
            proc = subprocess.run(
                ["uloop", "execute-dynamic-code", "--code", csharp_code],
                cwd=str(project_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except FileNotFoundError:
            emit_payload(
                {"ok": False, "action": "profile-hitches", "error": "uloop CLI not found in PATH (~/.local/bin/uloop)"},
                args.json,
            )
            return 2
        except subprocess.TimeoutExpired as exc:
            emit_payload(
                {"ok": False, "action": "profile-hitches", "error": f"uloop execute-dynamic-code timed out after {exc.timeout}s"},
                args.json,
            )
            return 2

        unity_summary = (proc.stdout or "").strip()
        uloop_failed = proc.returncode != 0
        if not uloop_failed and unity_summary.startswith("{"):
            try:
                u_obj = json.loads(unity_summary)
                if isinstance(u_obj, dict) and u_obj.get("Success") is False:
                    uloop_failed = True
            except json.JSONDecodeError:
                pass
        if uloop_failed:
            emit_payload(
                {
                    "ok": False,
                    "action": "profile-hitches",
                    "error": f"uloop execute-dynamic-code failed (exit {proc.returncode})",
                    "stdout": unity_summary[-2000:],
                    "stderr": (proc.stderr or "")[-2000:],
                },
                args.json,
            )
            return 2

        if report_path is None and cand_report.is_file():
            report_path = cand_report
        if trace_path is None and cand_trace.is_file():
            trace_path = cand_trace

    if report_path is None and trace_path is None:
        emit_payload(
            {
                "ok": False,
                "action": "profile-hitches",
                "error": "Specify --raw <file.raw> --project <unity_dir>, --report <report.json>, or --trace <trace.json>",
            },
            args.json,
        )
        return 2

    res = query_perfetto_hitches(
        trace_json_path=trace_path,
        report_json_path=report_path,
        threshold_ms=threshold_ms,
    )
    payload = {"ok": bool(res.get("available")), "action": "profile-hitches", **res}
    if unity_summary:
        payload["unityAnalyzerOutput"] = unity_summary[:1000]

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:profile-hitches] ok={payload['ok']} engine={res.get('engine')} "
            f"hitches={res.get('hitchCount')} max={res.get('maxFrameMs')}ms | {res.get('diagnosisSummary')}"
        )
    return 0 if payload["ok"] else 1


def run_flip_gate_command(args: argparse.Namespace) -> int:
    # Lazy import keeps stdlib-only localpilot.cli entry points free of numpy/PIL dependencies
    from .runtime.flip_gate import run_flip_gate

    try:
        res = run_flip_gate(
            args.ref,
            args.test,
            out_dir=args.out,
            skip_threshold=args.skip_threshold,
            fail_threshold=args.fail_threshold,
            ppd=args.ppd,
        )
    except Exception as exc:
        emit_payload({"ok": False, "action": "flip-gate", "error": str(exc)}, args.json)
        return 2

    payload = {"action": "flip-gate", **res}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:flip-gate] decision={res['decision']} skipOpus={res['skipAestheticCritique']} "
            f"pairs={res['pairCount']} maxMeanFLIP={res['maxMeanFLIPError']:.4f} | {res['reason']}"
        )
    if args.fail_on_regression and res["decision"] == "visual_regression_alert":
        return 1
    return 0


def run_decision_gate_command(args: argparse.Namespace) -> int:
    # Lazy import keeps stdlib-only localpilot.cli entry points free of optional SDK dependencies
    from .runtime.decision_gate import run_decision_gate

    try:
        res = run_decision_gate(
            args.targets,
            preset=args.preset,
            resolution=args.resolution,
            defect_threshold=args.defect_threshold,
            min_confidence=args.min_confidence,
            max_workers=args.max_workers,
            out_dir=args.out,
            dry_run=args.dry_run,
            reference_paths=getattr(args, "reference", None),
            action_desc=getattr(args, "action_desc", "") or "",
            timeline_path=getattr(args, "timeline", None),
        )
    except Exception as exc:
        emit_payload({"ok": False, "action": "gate", "error": str(exc)}, args.json)
        return 2

    payload = {"action": "gate", **res}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[play:gate] preset={res.get('preset')} decision={res.get('decision')} "
            f"skipDeep={res.get('skipDeepCritique')} | {res.get('reason', '')}"
        )
    if args.fail_on_defect and res.get("decision") == "escalate_defect_detected":
        return 1
    return 0


def build_critique_prompt(preset: str) -> str:
    if preset == "diegetic-plausibility":
        return (
            "You are a ruthless hard-sci-fi simulation player and Technical Gameplay Director reviewing "
            "chronological gameplay storyboard sequence(s) (full-frame timeline and/or zoomed close-up ROI crops). "
            "You have ZERO developer context and MUST NOT invent excuses or assume off-screen explanations.\n\n"
            "Evaluate **Diegetic & Physical Plausibility (temporal cause-and-effect)** strictly from what is "
            "visibly shown across the stamped timestamps (`t=+Xs`) and sampling cadence (`maxGap` in the header):\n"
            "1. **Physical Causality & Conservation**: Whenever a structure, prop, resource, or state changes "
            "on screen, is there a visible physical actor/machine in proximity/contact and a coherent multi-stage "
            "process (delivery, site prep, progressive assembly, visible work), or does it appear/advance/complete "
            "with absent/distant workers or instantaneous pop-in between adjacent frames?\n"
            "2. **Mechanical & Spatial Grounding**: Do vehicles, workers, and equipment approach, turn, stop, "
            "and maintain ground contact plausibly without teleportation, hovering, sliding, or clipping?\n"
            "3. **HUD-to-World Sync**: Do visible progress bars, status labels, and telemetry readouts match "
            "what is physically occurring in the 3D scene at the exact same timestamp?\n"
            "4. **Genre Contract & Immersion**: Does the sequence feel grounded for a hard-sci-fi engineering "
            "simulation, or does any transition feel jarring, shortcut-like, or immersion-breaking?\n\n"
            "Calibrated 3-Outcome Classification (strictly avoid false positives AND avoid rationalizing breaks):\n"
            "- `VERIFIED_CAUSAL_BREAK` (P0 if core loop breaks immersion/causality egregiously; P1 if continuity/contact "
            "is visibly weak or inconsistent): Use ONLY when timestamps positively demonstrate broken physical causality "
            "across the frames.\n"
            "- `ACCEPTABLE_GENRE_ABSTRACTION` (P2 or non-blocking note): Deliberate tactical UI readability aids "
            "(selection rings, pre-placement previews, time-scale speed-up `3x/6x`).\n"
            "- `INSUFFICIENT_VISUAL_EVIDENCE`: Use explicitly when sampling gaps (`maxGap`), camera occlusion, or "
            "clip boundaries prevent confirming cause-and-effect. Never fabricate unseen defects.\n\n"
            "Required output format (concise, skip praise):\n"
            "### 1. Chronological Observation Log\n"
            "Bullet list of `[t=+Xs -> t=+Ys]` describing exactly what visibly happens in full frame and close-up ROI.\n"
            "### 2. Findings Table\n"
            "| # | Severity | Classification | Timestamp | Observable Evidence | Player Immersion Impact |\n"
            "### 3. Top Immersion-Breaking Moments (up to 3, or 'None — physical causality holds')\n"
            "### 4. Overall Verdict\n"
            "Grade (`A / B / C / D`) and final line: `EXIT_GATE: PASS`, `EXIT_GATE: FAIL`, or `EXIT_GATE: INSUFFICIENT_EVIDENCE`."
        )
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


def run_critique_command(args: argparse.Namespace) -> int:
    resolved_frames: list[str] = []
    for raw in args.frames:
        p = Path(raw).expanduser().resolve()
        if not p.exists() or not p.is_file():
            emit_payload({"ok": False, "action": "critique", "error": f"Frame file not found: {p}"}, args.json)
            return 2
        resolved_frames.append(str(p))

    agy_pi_bin = (
        Path(args.agy_pi).expanduser().resolve()
        if getattr(args, "agy_pi", None)
        else (Path.home() / ".gemini" / "config" / "plugins" / "agy-pi" / "bin" / "agy-pi.mjs")
    )
    prompt = build_critique_prompt(args.preset)

    blind_arg = getattr(args, "blind_names", None)
    use_blind_names = (args.preset == "diegetic-plausibility") if blind_arg is None else bool(blind_arg)

    tmp_path: Path | None = None
    blind_dir: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".md", prefix="localpilot-critique-", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(prompt)
            tmp_path = Path(tf.name)

        attached_frames = list(resolved_frames)
        if use_blind_names:
            blind_dir = Path(tempfile.mkdtemp(prefix="localpilot-blind-"))
            attached_frames = []
            for idx, src_str in enumerate(resolved_frames, start=1):
                src_p = Path(src_str)
                ext = src_p.suffix.lower() or ".jpg"
                dst_p = blind_dir / f"evidence_{idx:02d}{ext}"
                shutil.copy2(src_p, dst_p)
                attached_frames.append(str(dst_p))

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
        for frame_path in attached_frames:
            cmd.extend(["--at", frame_path])

        if args.dry_run:
            payload = {
                "ok": True,
                "action": "critique",
                "dryRun": True,
                "preset": args.preset,
                "blindNames": use_blind_names,
                "frames": resolved_frames,
                "attachedFrames": attached_frames,
                "command": cmd,
                "prompt": prompt,
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"[play:critique] dry-run preset={args.preset} frames={len(resolved_frames)} blind={use_blind_names}")
            return 0

        if not agy_pi_bin.exists():
            emit_payload({"ok": False, "action": "critique", "error": f"agy-pi binary not found: {agy_pi_bin}"}, args.json)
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
            "blindNames": use_blind_names,
            "frames": resolved_frames,
            "attachedFrames": attached_frames,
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
        emit_payload({"ok": False, "action": "critique", "error": f"critique timed out after {exc.timeout}s"}, args.json)
        return 1
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        if blind_dir is not None:
            shutil.rmtree(blind_dir, ignore_errors=True)
