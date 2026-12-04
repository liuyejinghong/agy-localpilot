"""CSV frame hitch discovery and journal.jsonl timeline correlation."""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from .media_utils import load_journal_steps

_ISO_FRAC_RE = re.compile(r"(\.\d{6})\d+")
_CLIP_DUR_RE = re.compile(r"duration=([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def _parse_iso_utc_ts(raw: str | None) -> float | None:
    """Parse ISO-8601 UTC timestamps including 7-digit .NET fractional seconds."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    s = _ISO_FRAC_RE.sub(r"\1", s)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    except ValueError:
        return None


def discover_frames_csv(bridge_json_path: Path | str | None) -> Path | None:
    """Auto-discover newest frames.csv from a standalone dev run directory containing bridge.json."""
    if not bridge_json_path:
        return None
    try:
        bp = Path(bridge_json_path).expanduser().resolve()
    except OSError:
        return None
    run_dir = bp.parent.parent if bp.parent.name == "evidence" else bp.parent
    candidates: list[Path] = []
    for pattern in (
        "allowed/run-data/performance/*/frames.csv",
        "allowed/run-data/performance/frames.csv",
        "performance/*/frames.csv",
        "performance/frames.csv",
    ):
        candidates.extend(p for p in run_dir.glob(pattern) if p.is_file())
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def attribute_frame_hitches(
    frames_csv_path: Path | str | None,
    journal_path: Path | str | None = None,
    *,
    run_json_path: Path | str | None = None,
    bridge_started_at: float | None = None,
    hitch_threshold_ms: float = 100.0,
    startup_max_frame: int = 15,
    startup_max_sec: float = 5.0,
    action_pre_window_sec: float = 3.0,
    action_post_window_sec: float = 1.0,
) -> dict[str, Any]:
    """Correlate frames.csv hitches (>threshold) against journal.jsonl actions & startup windows."""
    if not frames_csv_path:
        return {"available": False, "error": "no frames.csv path"}
    csv_path = Path(frames_csv_path).expanduser()
    if not csv_path.is_file():
        return {"available": False, "error": f"frames.csv not found: {csv_path}"}

    run_started_ts: float | None = None
    rj_path = Path(run_json_path).expanduser() if run_json_path else (csv_path.parent / "run.json")
    if rj_path.is_file():
        try:
            rj_data = json.loads(rj_path.read_text(encoding="utf-8"))
            if isinstance(rj_data, dict):
                run_started_ts = _parse_iso_utc_ts(rj_data.get("started_at_utc") or rj_data.get("startedAtUtc"))
        except (OSError, json.JSONDecodeError):
            run_started_ts = None

    j_path_str = str(Path(journal_path).expanduser()) if journal_path and Path(journal_path).expanduser().is_file() else ""
    steps = load_journal_steps(journal_path) if j_path_str else []
    has_wall_ts = any(isinstance(s.get("ts"), (int, float)) for s in steps)

    if run_started_ts is not None and steps and has_wall_ts:
        alignment_mode = "run_json_utc"
    elif bridge_started_at is not None and steps and has_wall_ts:
        alignment_mode = "bridge_started_at"
    elif steps and any(isinstance(s.get("t"), (int, float)) and float(s.get("t") or 0.0) > 0.0 for s in steps):
        alignment_mode = "game_time_t"
    else:
        alignment_mode = "no_journal"

    counts: dict[str, int] = {"startup": 0, "capture": 0, "action": 0, "steady_state": 0}
    hitches: list[dict[str, Any]] = []
    action_step_peaks: dict[int, dict[str, Any]] = {}
    total_frames = 0
    hitch_count = 0
    max_hitch_ms = 0.0
    steady_state_max_ms = 0.0

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                total_frames += 1
                raw_ms = row.get("frame_ms") or row.get("frameMs") or ""
                if not raw_ms or raw_ms == "null":
                    continue
                try:
                    frame_ms = float(raw_ms)
                except ValueError:
                    continue
                if frame_ms > max_hitch_ms:
                    max_hitch_ms = frame_ms
                if frame_ms <= hitch_threshold_ms:
                    continue

                hitch_count += 1
                raw_frame = row.get("frame") or row.get("Frame") or str(total_frames)
                try:
                    frame_num = int(float(raw_frame))
                except ValueError:
                    frame_num = total_frames
                raw_t = row.get("time_s") or row.get("elapsedSec") or row.get("t") or "0"
                try:
                    time_s = float(raw_t)
                except ValueError:
                    time_s = 0.0

                cause = "steady_state"
                matched_step: dict[str, Any] | None = None
                matched_delta: float | None = None

                if frame_num <= startup_max_frame or time_s <= startup_max_sec:
                    cause = "startup"
                elif alignment_mode != "no_journal":
                    if alignment_mode == "run_json_utc":
                        hitch_ref = float(run_started_ts) + time_s  # type: ignore[arg-type]
                        ref_key = "ts"
                    elif alignment_mode == "bridge_started_at":
                        hitch_ref = float(bridge_started_at) + time_s  # type: ignore[arg-type]
                        ref_key = "ts"
                    else:
                        hitch_ref = time_s
                        ref_key = "t"

                    best_abs = float("inf")
                    for st in steps:
                        ref_val = st.get(ref_key)
                        if not isinstance(ref_val, (int, float)):
                            continue
                        act = str(st.get("action") or "").lower()
                        delta = hitch_ref - float(ref_val)
                        if act == "sweep":
                            pre, post, cand_cause = 15.0, action_post_window_sec, "capture"
                        elif act == "clip":
                            m_dur = _CLIP_DUR_RE.search(str(st.get("detail") or ""))
                            clip_dur = float(m_dur.group(1)) if m_dur else 30.0
                            clip_dur = max(5.0, min(120.0, clip_dur))
                            pre, post, cand_cause = clip_dur + 2.0, 1.5, "capture"
                        elif act == "look":
                            pre, post, cand_cause = 2.0, 0.8, "capture"
                        elif act == "wait":
                            pre, post, cand_cause = 1.5, 0.5, "capture"
                        elif act in ("click", "hover", "drag", "scroll", "key", "type"):
                            pre, post, cand_cause = action_pre_window_sec, action_post_window_sec, "action"
                        else:
                            continue

                        if -pre <= delta <= post and abs(delta) < best_abs:
                            best_abs = abs(delta)
                            cause = cand_cause
                            matched_step = st
                            matched_delta = round(delta, 2)

                counts[cause] += 1
                if cause == "steady_state" and frame_ms > steady_state_max_ms:
                    steady_state_max_ms = frame_ms

                entry: dict[str, Any] = {
                    "frame": frame_num,
                    "timeSec": round(time_s, 3),
                    "frameMs": round(frame_ms, 2),
                    "cause": cause,
                }
                if matched_step is not None:
                    step_num = int(matched_step.get("step") or 0)
                    act_name = str(matched_step.get("action") or "")
                    detail = str(matched_step.get("detail") or "")
                    entry["step"] = step_num
                    entry["action"] = act_name
                    if detail:
                        entry["detail"] = detail
                    if matched_delta is not None:
                        entry["deltaSec"] = matched_delta
                    if cause == "action" and step_num > 0:
                        prev = action_step_peaks.get(step_num)
                        if prev is None or frame_ms > prev["maxMs"]:
                            action_step_peaks[step_num] = {
                                "step": step_num,
                                "action": act_name,
                                "detail": detail,
                                "maxMs": round(frame_ms, 1),
                                "count": (prev["count"] + 1) if prev else 1,
                            }
                        else:
                            prev["count"] += 1

                if len(hitches) < 50:
                    hitches.append(entry)
    except OSError as exc:
        return {"available": False, "error": f"failed to read frames.csv: {exc}"}

    action_steps_summary = [
        f"step {v['step']} {v['action']}{(' ' + v['detail']) if v['detail'] else ''} ({v['maxMs']:.0f}ms)"
        for _, v in sorted(action_step_peaks.items())
    ]
    action_clause = f" ({', '.join(action_steps_summary[:5])})" if action_steps_summary else ""
    summary = (
        f"{hitch_count} hitches >{hitch_threshold_ms:.0f}ms: "
        f"{counts['startup']} startup, {counts['capture']} capture, "
        f"{counts['action']} action{action_clause}, {counts['steady_state']} steady-state"
    )

    return {
        "available": True,
        "framesCsvPath": str(csv_path),
        "journalPath": j_path_str,
        "alignmentMode": alignment_mode,
        "totalFrames": total_frames,
        "thresholdMs": hitch_threshold_ms,
        "hitchCount": hitch_count,
        "maxHitchMs": round(max_hitch_ms, 2),
        "steadyStateMaxHitchMs": round(steady_state_max_ms, 2),
        "counts": counts,
        "actionSteps": action_steps_summary,
        "hitches": hitches,
        "summary": summary,
    }
