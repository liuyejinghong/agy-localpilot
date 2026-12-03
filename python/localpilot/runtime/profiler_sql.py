"""All-thread Unity hitch profiler aggregation using Perfetto TraceProcessor SQL (with SQLite fallback)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

_PERFETTO_TOP_SQL = """
SELECT
  COALESCE(thread.name, 'Thread_' || CAST(thread.tid AS TEXT)) AS thread_name,
  slice.name AS slice_name,
  COUNT(*) AS hit_count,
  ROUND(SUM(slice.dur) / 1e6, 2) AS total_ms,
  ROUND(MAX(slice.dur) / 1e6, 2) AS max_ms,
  ROUND(AVG(slice.dur) / 1e6, 2) AS avg_ms
FROM slice
JOIN thread_track ON slice.track_id = thread_track.id
JOIN thread ON thread_track.utid = thread.utid
WHERE slice.dur > 0
GROUP BY thread_name, slice.name
ORDER BY max_ms DESC, total_ms DESC
LIMIT 20;
"""


def _query_via_perfetto(trace_path: Path) -> list[dict[str, Any]]:
    from perfetto.trace_processor import TraceProcessor  # type: ignore[import-untyped]

    tp = TraceProcessor(trace=str(trace_path))
    try:
        rows = []
        for row in tp.query(_PERFETTO_TOP_SQL):
            rows.append(
                {
                    "thread": str(getattr(row, "thread_name", "") or ""),
                    "sample": str(getattr(row, "slice_name", "") or ""),
                    "count": int(getattr(row, "hit_count", 0) or 0),
                    "totalMs": float(getattr(row, "total_ms", 0.0) or 0.0),
                    "maxMs": float(getattr(row, "max_ms", 0.0) or 0.0),
                    "avgMs": float(getattr(row, "avg_ms", 0.0) or 0.0),
                }
            )
        return rows
    finally:
        tp.close()


def _query_via_sqlite_fallback(trace_path: Path) -> list[dict[str, Any]]:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    events = data.get("traceEvents") if isinstance(data, dict) else []
    if not isinstance(events, list):
        return []

    thread_names: dict[str, str] = {}
    for ev in events:
        if isinstance(ev, dict) and ev.get("ph") == "M" and ev.get("name") == "thread_name":
            tid = str(ev.get("tid", "0"))
            args = ev.get("args") or {}
            if isinstance(args, dict) and args.get("name"):
                thread_names[tid] = str(args["name"])

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE slices (thread_name TEXT, slice_name TEXT, dur_ms REAL)")
        inserts = []
        for ev in events:
            if not isinstance(ev, dict) or ev.get("ph") != "X":
                continue
            tid = str(ev.get("tid", "0"))
            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            tname = str(args.get("thread") or thread_names.get(tid) or f"Thread_{tid}")
            sname = str(ev.get("name") or "")
            dur_ms = float(ev.get("dur", 0.0) or 0.0) / 1000.0
            if dur_ms > 0.0 and sname:
                inserts.append((tname, sname, dur_ms))
        conn.executemany("INSERT INTO slices VALUES (?, ?, ?)", inserts)
        cur = conn.execute(
            """
            SELECT thread_name, slice_name, COUNT(*), ROUND(SUM(dur_ms), 2), ROUND(MAX(dur_ms), 2), ROUND(AVG(dur_ms), 2)
            FROM slices
            GROUP BY thread_name, slice_name
            ORDER BY MAX(dur_ms) DESC, SUM(dur_ms) DESC
            LIMIT 20
            """
        )
        return [
            {
                "thread": r[0],
                "sample": r[1],
                "count": int(r[2]),
                "totalMs": float(r[3]),
                "maxMs": float(r[4]),
                "avgMs": float(r[5]),
            }
            for r in cur.fetchall()
        ]
    finally:
        conn.close()


def _is_main_or_render_thread(thread_name: str) -> bool:
    tl = (thread_name or "").lower()
    return "main thread" in tl or "render thread" in tl


def _single_event_ms(item: dict[str, Any]) -> float:
    """Return single-invocation duration in ms (never cross-frame summed totalMs on SQL aggregate rows)."""
    if "maxMs" in item:
        return float(item.get("maxMs", 0.0) or 0.0)
    return max(float(item.get("selfMs", 0.0) or 0.0), float(item.get("totalMs", 0.0) or 0.0))


def _self_or_max_ms(item: dict[str, Any]) -> float:
    if "maxMs" in item:
        return float(item.get("maxMs", 0.0) or 0.0)
    return float(item.get("selfMs", 0.0) or 0.0)


def classify_all_thread_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Re-verify root cause across ALL threads so background GC is never misattributed to Main Thread RenderGraph."""
    gc_best: dict[str, Any] | None = None
    shader_best: dict[str, Any] | None = None
    ui_best: dict[str, Any] | None = None
    sim_best: dict[str, Any] | None = None
    gpu_best: dict[str, Any] | None = None
    top_overall: dict[str, Any] | None = None
    bg_gc = False

    for s in samples:
        if not isinstance(s, dict):
            continue
        name = str(s.get("sample") or s.get("name") or "")
        path = str(s.get("path") or "")
        thread = str(s.get("thread") or "")
        comb = f"{name} {path}".lower()
        dur = _single_event_ms(s)
        self_dur = _self_or_max_ms(s)

        if top_overall is None or dur > _single_event_ms(top_overall):
            top_overall = s

        if any(k in comb for k in ("gc.collect", "garbagecollect", "gc.mark")):
            if gc_best is None or dur > _single_event_ms(gc_best):
                gc_best = s
            if thread and "main" not in thread.lower() and dur >= 15.0:
                bg_gc = True
        if any(
            k in comb
            for k in (
                "shader.creategpuprogram",
                "shader.parse",
                "creategraphicspipeline",
                "createcachedpipeline",
                "pipelinestate",
                "pso",
            )
        ):
            if shader_best is None or dur > _single_event_ms(shader_best):
                shader_best = s
        if any(k in comb for k in ("canvas.buildbatch", "layoutrebuilder", "textmeshpro", "playeruicontroller")):
            if ui_best is None or dur > _single_event_ms(ui_best):
                ui_best = s
        if any(k in comb for k in ("worldhost", "boundedroute", "simulation")):
            if sim_best is None or dur > _single_event_ms(sim_best):
                sim_best = s
        if _is_main_or_render_thread(thread) and any(
            k in comb
            for k in (
                "waitforpresent",
                "waitforlastpresent",
                "presentdrawable",
                "gfx.waitfor",
                "semaphore.waitforsignal",
            )
        ):
            if gpu_best is None or self_dur > _self_or_max_ms(gpu_best):
                gpu_best = s

    def _pack(cat: str, item: dict[str, Any], use_self: bool = False) -> dict[str, Any]:
        ms = _self_or_max_ms(item) if use_self else _single_event_ms(item)
        return {
            "rootCauseCategory": cat,
            "culpritThread": str(item.get("thread") or ""),
            "culpritSample": str(item.get("sample") or item.get("name") or ""),
            "culpritMs": round(ms, 2),
            "backgroundGcDetected": bg_gc,
        }

    if gc_best is not None and _single_event_ms(gc_best) >= 15.0:
        return _pack("gc_stw", gc_best)
    if shader_best is not None and _single_event_ms(shader_best) >= 15.0:
        return _pack("shader_pso_compile", shader_best)
    if ui_best is not None and _single_event_ms(ui_best) >= 20.0:
        return _pack("ui_rebuild", ui_best)
    if sim_best is not None and _single_event_ms(sim_best) >= 20.0:
        return _pack("sim_or_pathing", sim_best)
    if gpu_best is not None and _self_or_max_ms(gpu_best) >= 20.0:
        return _pack("gpu_or_render_wait", gpu_best, use_self=True)
    if top_overall is not None:
        return _pack("other_cpu", top_overall)
    return {
        "rootCauseCategory": "unknown",
        "culpritThread": "",
        "culpritSample": "",
        "culpritMs": 0.0,
        "backgroundGcDetected": False,
    }


def discover_hitch_profile_report(bridge_json_path: Path | str | None) -> Path | None:
    if not bridge_json_path:
        return None
    try:
        bp = Path(bridge_json_path).expanduser().resolve()
    except OSError:
        return None
    run_dir = bp.parent.parent if bp.parent.name == "evidence" else bp.parent
    candidates: list[Path] = []
    for pattern in (
        "evidence/hitch-profile-report.json",
        "evidence/*/hitch-profile-report.json",
        "hitch-profile-report.json",
    ):
        candidates.extend(p for p in run_dir.glob(pattern) if p.is_file())
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def query_perfetto_hitches(
    trace_json_path: Path | str | None = None,
    report_json_path: Path | str | None = None,
    *,
    threshold_ms: float = 100.0,
) -> dict[str, Any]:
    """Run Perfetto SQL (with SQLite fallback) over exported hitch trace and merge Unity report."""
    report_data: dict[str, Any] = {}
    report_loaded_ok = False
    if report_json_path:
        rp = Path(report_json_path).expanduser()
        if rp.is_file():
            try:
                loaded = json.loads(rp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    report_data = loaded
                    if report_data.get("ok") is False:
                        return {
                            "available": False,
                            "error": "Unity HitchProfileAnalyzer reported ok=false (corrupt or unreadable .raw)",
                            "engine": "none",
                            "thresholdMs": threshold_ms,
                            "totalFrames": int(report_data.get("totalFrames", 0) or 0),
                            "hitchCount": 0,
                            "maxFrameMs": 0.0,
                            "categoryCounts": {},
                            "primaryCulprit": classify_all_thread_samples([]),
                            "topSlices": [],
                            "hitches": [],
                            "diagnosisSummary": "Profiler .raw 文件解析失败（ok=false）。",
                            "reportPath": str(report_json_path),
                            "tracePath": str(trace_json_path or ""),
                        }
                    report_loaded_ok = True
            except (OSError, json.JSONDecodeError):
                report_data = {}

    if not trace_json_path and report_data.get("tracePath"):
        trace_json_path = str(report_data["tracePath"])

    engine = "none"
    sql_error = ""
    top_slices: list[dict[str, Any]] = []
    trace_parsed = False
    if trace_json_path:
        tp = Path(trace_json_path).expanduser()
        if tp.is_file():
            try:
                top_slices = _query_via_perfetto(tp)
                engine = "perfetto_sql"
                trace_parsed = True
            except Exception as exc:
                sql_error = str(exc)
                try:
                    top_slices = _query_via_sqlite_fallback(tp)
                    engine = "sqlite_fallback"
                    trace_parsed = True
                except Exception as exc2:
                    sql_error = f"{sql_error}; fallback={exc2}"
                    engine = "error"

    hitches = list(report_data.get("hitches") or [])
    all_samples: list[dict[str, Any]] = []
    for h in hitches:
        if isinstance(h, dict):
            all_samples.extend(s for s in (h.get("topSamples") or []) if isinstance(s, dict))
    if not all_samples and top_slices:
        # On trace-only inputs, classify slices meeting threshold_ms so sub-threshold frames aren't flagged as hitches
        over_thresh = [s for s in top_slices if float(s.get("maxMs", 0.0) or 0.0) >= threshold_ms]
        all_samples = over_thresh

    primary = classify_all_thread_samples(all_samples)
    hitch_count = int(report_data.get("hitchCount", len(hitches)) or 0)
    if not report_loaded_ok and trace_parsed and not hitches:
        hitch_count = sum(1 for s in top_slices if float(s.get("maxMs", 0.0) or 0.0) >= threshold_ms)

    max_frame_ms = float(report_data.get("maxFrameMs", 0.0) or 0.0)
    if max_frame_ms <= 0.0 and top_slices:
        max_frame_ms = max(float(s.get("maxMs", 0.0) or 0.0) for s in top_slices)

    cat_labels = {
        "gc_stw": "GC 内存停顿",
        "shader_pso_compile": "Shader/PSO 现场编译",
        "ui_rebuild": "UI 布局/网格重建",
        "sim_or_pathing": "模拟/寻路计算",
        "gpu_or_render_wait": "GPU/渲染线程等待",
        "other_cpu": "CPU 热点函数",
        "unknown": "未检出超阈值长帧",
    }
    cat = primary["rootCauseCategory"]
    cat_zh = cat_labels.get(cat, cat)
    if primary["culpritSample"]:
        bg_note = "（检测到后台线程 GC 停顿，已排除主线程 RenderGraph 误判）" if primary["backgroundGcDetected"] else ""
        diagnosis = (
            f"主凶手类别：{cat_zh}｜线程 `{primary['culpritThread']}`｜"
            f"热点 `{primary['culpritSample']}`（{primary['culpritMs']:.1f}ms）{bg_note}"
        )
    else:
        diagnosis = f"未检出超过 {threshold_ms:.0f}ms 的长帧热点。"

    return {
        "available": bool(report_loaded_ok or trace_parsed),
        "engine": engine,
        "sqlFallbackNote": sql_error if engine != "perfetto_sql" else "",
        "thresholdMs": threshold_ms,
        "totalFrames": int(report_data.get("totalFrames", 0) or 0),
        "hitchCount": hitch_count,
        "maxFrameMs": round(max_frame_ms, 2),
        "categoryCounts": report_data.get("categoryCounts") or {},
        "primaryCulprit": primary,
        "topSlices": top_slices[:15],
        "hitches": hitches[:20],
        "diagnosisSummary": diagnosis,
        "reportPath": str(report_json_path or report_data.get("reportPath") or ""),
        "tracePath": str(trace_json_path or ""),
    }
