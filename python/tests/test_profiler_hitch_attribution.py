"""Real-contract tests for all-thread Unity hitch profiler attribution & Perfetto SQL aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from localpilot.runtime.hygiene import run_hygiene_audit
from localpilot.runtime.profiler_sql import (
    classify_all_thread_samples,
    discover_hitch_profile_report,
    query_perfetto_hitches,
)


def test_background_gc_beats_main_thread_render_graph() -> None:
    """Worker Stop-The-World GC must NOT be misattributed to Main Thread RenderGraph."""
    samples = [
        {
            "thread": "Main Thread",
            "name": "RenderPipelineManager.DoRenderLoop_Internal -> RenderGraph.Execute",
            "selfMs": 315.4,
            "totalMs": 315.4,
            "gcAllocBytes": 0,
        },
        {
            "thread": "Worker Thread 3",
            "name": "GC.Collect",
            "selfMs": 320.0,
            "totalMs": 320.0,
            "gcAllocBytes": 0,
        },
    ]
    result = classify_all_thread_samples(samples)
    assert result["rootCauseCategory"] == "gc_stw"
    assert result["culpritThread"] == "Worker Thread 3"
    assert "GC.Collect" in result["culpritSample"]
    assert result["backgroundGcDetected"] is True
    assert result["culpritMs"] >= 320.0


def test_cross_frame_summed_total_ms_does_not_override_real_main_thread_hitch() -> None:
    """Aggregate SQL rows with 20x 1ms Worker GC (totalMs=20, maxMs=1) must NOT beat a 200ms Main Thread spike."""
    sql_rows = [
        {"thread": "Main Thread", "sample": "WorldHost.Step", "count": 1, "totalMs": 200.0, "maxMs": 200.0, "avgMs": 200.0},
        {"thread": "Worker Thread 1", "sample": "GC.Mark", "count": 20, "totalMs": 20.0, "maxMs": 1.0, "avgMs": 1.0},
    ]
    result = classify_all_thread_samples(sql_rows)
    assert result["rootCauseCategory"] == "sim_or_pathing"
    assert result["culpritThread"] == "Main Thread"
    assert result["culpritSample"] == "WorldHost.Step"
    assert result["backgroundGcDetected"] is False


def test_metal_present_drawable_is_gpu_wait_not_shader_compile() -> None:
    """macOS Metal.PresentDrawable wait must classify as gpu_or_render_wait, not shader_pso_compile."""
    samples = [
        {"thread": "Render Thread", "name": "Metal.PresentDrawable", "selfMs": 120.0, "totalMs": 120.0},
    ]
    result = classify_all_thread_samples(samples)
    assert result["rootCauseCategory"] == "gpu_or_render_wait"
    assert result["culpritSample"] == "Metal.PresentDrawable"


def test_corrupt_unity_report_ok_false_returns_unavailable(tmp_path: Path) -> None:
    """A failed Unity HitchProfileAnalyzer report (ok=false) must NEVER report available=True."""
    bad_report = tmp_path / "hitch-profile-report.json"
    bad_report.write_text(json.dumps({"ok": False, "totalFrames": 0, "hitchCount": 0, "hitches": []}), encoding="utf-8")
    res = query_perfetto_hitches(report_json_path=bad_report)
    assert res["available"] is False
    assert "ok=false" in res.get("error", "")


def test_valid_zero_hitch_trace_returns_available_true(tmp_path: Path) -> None:
    """A valid Chrome Trace JSON with 0 events is a clean zero-hitch run (available=True, hitchCount=0)."""
    trace_path = tmp_path / "empty_trace.json"
    trace_path.write_text(json.dumps({"traceEvents": []}), encoding="utf-8")
    res = query_perfetto_hitches(trace_json_path=trace_path, threshold_ms=100.0)
    assert res["available"] is True
    assert res["hitchCount"] == 0


def test_query_perfetto_hitches_on_chrome_trace_json(tmp_path: Path) -> None:
    """Perfetto SQL (or SQLite fallback) aggregates slices across threads cleanly."""
    trace_path = tmp_path / "perfetto-trace.json"
    trace_payload = {
        "displayTimeUnit": "ms",
        "traceEvents": [
            {"ph": "M", "pid": 1, "tid": 100, "name": "thread_name", "args": {"name": "Main Thread"}},
            {"ph": "M", "pid": 1, "tid": 102, "name": "thread_name", "args": {"name": "Worker Thread 1"}},
            {
                "ph": "X",
                "pid": 1,
                "tid": 100,
                "ts": 1000000,
                "dur": 185000,
                "name": "Shader.CreateGPUProgram",
                "args": {"thread": "Main Thread", "gcAllocBytes": 0},
            },
            {
                "ph": "X",
                "pid": 1,
                "tid": 102,
                "ts": 1000500,
                "dur": 12000,
                "name": "JobWorker.Idle",
                "args": {"thread": "Worker Thread 1", "gcAllocBytes": 0},
            },
        ],
    }
    trace_path.write_text(json.dumps(trace_payload), encoding="utf-8")

    res = query_perfetto_hitches(trace_json_path=trace_path, threshold_ms=100.0)
    assert res["available"] is True
    assert res["engine"] in ("perfetto_sql", "sqlite_fallback")
    assert len(res["topSlices"]) >= 1
    assert res["topSlices"][0]["sample"] == "Shader.CreateGPUProgram"
    assert res["topSlices"][0]["maxMs"] >= 180.0
    assert res["primaryCulprit"]["rootCauseCategory"] == "shader_pso_compile"
    assert "Shader/PSO" in res["diagnosisSummary"]


class _FakeCapture:
    jpeg = b""
    width = 0
    height = 0
    t = 0.0
    frame = 0


class _FakeBridge:
    def __init__(self, telemetry_payload: dict[str, Any]) -> None:
        self._telemetry = telemetry_payload

    def ui_audit(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    def ui_snapshot(self) -> dict[str, Any]:
        return {"elements": []}

    def capture(self, **_kwargs: Any) -> _FakeCapture:
        return _FakeCapture()

    def telemetry(self, include_findings: bool = True) -> dict[str, Any]:
        return self._telemetry


def test_run_hygiene_audit_consumes_top_level_csharp_hitch_frames_and_report(tmp_path: Path) -> None:
    """run_hygiene_audit consumes REAL top-level C# hitchFrames schema + hitch-profile-report.json."""
    frames_csv = tmp_path / "frames.csv"
    frames_csv.write_text(
        "frame,time_s,frame_ms\n"
        "1,0.1,16.0\n"
        "50,15.0,16.0\n"
        "120,20.5,245.0\n"
        "150,25.0,260.0\n",
        encoding="utf-8",
    )

    report_path = tmp_path / "evidence" / "hitch-profile-report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_data = {
        "ok": True,
        "totalFrames": 400,
        "hitchCount": 2,
        "maxFrameMs": 260.0,
        "categoryCounts": {"gc_stw": 2},
        "hitches": [
            {
                "frameIndex": 120,
                "frameMs": 245.0,
                "rootCauseCategory": "gc_stw",
                "culpritThread": "Worker Thread 2",
                "culpritSample": "GC.Collect",
                "culpritMs": 240.0,
                "backgroundGcDetected": True,
                "topSamples": [
                    {
                        "name": "GC.Collect",
                        "path": "GC.Collect",
                        "thread": "Worker Thread 2",
                        "tid": 2,
                        "selfMs": 240.0,
                        "totalMs": 240.0,
                        "calls": 1,
                        "gcAllocBytes": 0,
                    }
                ],
            }
        ],
    }
    report_path.write_text(json.dumps(report_data), encoding="utf-8")

    bridge_json = tmp_path / "evidence" / "bridge.json"
    bridge_json.write_text("{}", encoding="utf-8")
    discovered = discover_hitch_profile_report(bridge_json)
    assert discovered == report_path.resolve()

    # Exact LocalPilotBridgeHost.cs top-level schema: {"telemetry": {...}, "findings": [...], "hitchFrames": [...]}
    bridge = _FakeBridge(
        {
            "telemetry": {"fps": 55.0, "maxHitchMs": 260.0},
            "findings": [],
            "hitchFrames": [
                {
                    "frame": 120,
                    "timeSec": 20.5,
                    "frameMs": 245.0,
                    "mainThreadMs": 242.1,
                    "renderThreadMs": 12.1,
                    "gcAllocBytes": 2097152,
                    "gcCollectDelta": 1,
                    "drawCalls": 184,
                    "setPassCalls": 42,
                    "monoUsedMb": 148.2,
                }
            ],
        }
    )

    audit = run_hygiene_audit(
        bridge,  # type: ignore[arg-type]
        frames_csv_path=frames_csv,
        hitch_profile_report_path=discovered,
    )
    prof = audit["profilerAttribution"]
    assert prof["available"] is True
    assert len(prof["hitchFrames"]) == 1
    assert prof["hitchFrames"][0]["frameMs"] == 245.0
    assert prof["primaryCulprit"]["rootCauseCategory"] == "gc_stw"
    assert prof["primaryCulprit"]["backgroundGcDetected"] is True

    steady_blockers = [b for b in audit["blockers"] if b.get("signature") == "perf_leak:steady_state_hitch"]
    assert len(steady_blockers) == 1
    assert "Worker Thread 2" in steady_blockers[0]["summary"]
    assert "GC.Collect" in steady_blockers[0]["summary"]
