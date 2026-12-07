"""Unit tests for generic 0-token full-frame Lookdev probes in pixel_ops.py and play_cli.py."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from localpilot.play_cli import _build_play_parser
from localpilot.runtime.pixel_ops import analyze_frame_pixels


def _make_png_from_array(arr: np.ndarray) -> bytes:
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_solid_png(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_luma_percentiles_and_hero_ground_contrast_delta() -> None:
    # Build a lossless 100x10 synthetic frame with exact known luma bands (R=G=B => luma=v):
    # cols 0..19   (20%): 20
    # cols 20..79  (60%): 80  -> p50 = 80.0
    # cols 80..91  (12%): 160 -> p90 = 160.0
    # cols 92..99  ( 8%): 220 -> p95 = 220.0
    arr = np.zeros((10, 100, 3), dtype=np.uint8)
    arr[:, 0:20, :] = 20
    arr[:, 20:80, :] = 80
    arr[:, 80:92, :] = 160
    arr[:, 92:100, :] = 220

    res = analyze_frame_pixels(_make_png_from_array(arr), phase="day")
    assert res["available"] is True
    assert res["violations"] == []
    assert res["lumaP10"] == pytest.approx(20.0, abs=0.05)
    assert res["lumaP50"] == pytest.approx(80.0, abs=0.05)
    assert res["lumaP90"] == pytest.approx(160.0, abs=0.05)
    assert res["lumaP95"] == pytest.approx(220.0, abs=0.05)
    assert res["heroGroundContrastDelta"] == pytest.approx(140.0, abs=0.05)


def test_bright_cyan_ratio_telemetry_only() -> None:
    # Pure #45C4E8 (69, 196, 232) -> brightCyanRatio == 1.0 and 0 violations (telemetry-only)
    pure_cyan = analyze_frame_pixels(_make_solid_png((69, 196, 232)), phase="day")
    assert pure_cyan["available"] is True
    assert pure_cyan["brightCyanRatio"] == pytest.approx(1.0, abs=1e-5)
    assert pure_cyan["violations"] == []

    # Half within ±25.5 tolerance (e.g. 69+20=89, 196-20=176, 232-10=222), half dark gray (40, 40, 40)
    arr = np.zeros((20, 20, 3), dtype=np.uint8)
    arr[:10, :, :] = (89, 176, 222)
    arr[10:, :, :] = (40, 40, 40)
    half_cyan = analyze_frame_pixels(_make_png_from_array(arr), phase="day")
    assert half_cyan["brightCyanRatio"] == pytest.approx(0.5, abs=1e-5)
    assert half_cyan["violations"] == []

    # Dark gray frame -> brightCyanRatio == 0.0
    dark_gray = analyze_frame_pixels(_make_solid_png((45, 45, 45)), phase="day")
    assert dark_gray["brightCyanRatio"] == 0.0
    assert dark_gray["violations"] == []


def test_morning_and_dusk_phase_thresholds() -> None:
    # Morning dark frame (< 25.0) triggers pixel:day_too_dark
    morning_dark = analyze_frame_pixels(_make_solid_png((20, 20, 20)), phase="morning")
    assert morning_dark["phase"] == "morning"
    assert any(v["signature"] == "pixel:day_too_dark" for v in morning_dark["violations"])

    # Morning normal frame (>= 25.0) passes
    morning_ok = analyze_frame_pixels(_make_solid_png((60, 50, 45)), phase="morning")
    assert morning_ok["violations"] == []

    # Dusk very dark frame (< 15.0) triggers pixel:dusk_too_dark
    dusk_dark = analyze_frame_pixels(_make_solid_png((12, 12, 12)), phase="dusk")
    assert dusk_dark["phase"] == "dusk"
    assert any(v["signature"] == "pixel:dusk_too_dark" for v in dusk_dark["violations"])

    # Dusk moderate frame (between 15.0 and 25.0) does NOT trigger dusk_too_dark or day_too_dark
    dusk_ok = analyze_frame_pixels(_make_solid_png((20, 20, 20)), phase="dusk")
    assert dusk_ok["violations"] == []


def test_play_cli_audit_phase_accepts_morning_and_dusk() -> None:
    parser = _build_play_parser()
    for phase in ("day", "morning", "dusk", "night", "storm"):
        ns = parser.parse_args(["audit", "--phase", phase])
        assert ns.play_cmd == "audit"
        assert ns.phase == phase
