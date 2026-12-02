"""Deterministic visual, UI, 3D-clearance, and performance hygiene audits + 0..1000 grid overlay."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Sequence

from .bridge_client import BridgeClient, BridgeError


def _try_import_pil_numpy() -> tuple[Any, Any, Any] | None:
    try:
        from PIL import Image, ImageDraw
        import numpy as np

        return Image, ImageDraw, np
    except Exception:
        return None


def analyze_frame_pixels(image_bytes: bytes, *, phase: str = "day") -> dict[str, Any]:
    """Compute deterministic luminance, overexposure (Bloom blowout), and magenta-shader metrics."""
    if not image_bytes:
        return {"available": False, "error": "empty image bytes", "violations": []}

    deps = _try_import_pil_numpy()
    if deps is None:
        return {"available": False, "error": "PIL/numpy not installed", "violations": []}

    Image, _, np = deps
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            arr = np.asarray(rgb, dtype=np.float32)
    except Exception as exc:
        return {"available": False, "error": f"image decode failed: {exc}", "violations": []}

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    mean_lum = float(lum.mean())
    dark_ratio = float((lum < 12.0).mean())
    white_ratio = float(((r > 250.0) & (g > 250.0) & (b > 250.0)).mean())
    magenta_ratio = float(((r > 220.0) & (g < 40.0) & (b > 220.0)).mean())

    phase_norm = (phase or "day").strip().lower()
    violations: list[dict[str, Any]] = []

    if phase_norm == "day" and mean_lum < 25.0:
        violations.append(
            {
                "severity": "blocker",
                "signature": "pixel:day_too_dark",
                "summary": f"Daytime frame too dark (meanLuminance={mean_lum:.1f} < 25.0)",
            }
        )
    elif phase_norm == "night" and mean_lum < 12.0:
        violations.append(
            {
                "severity": "blocker",
                "signature": "pixel:night_dead_black",
                "summary": f"Night frame dead-black (meanLuminance={mean_lum:.1f} < 12.0)",
            }
        )

    if white_ratio > 0.20:
        violations.append(
            {
                "severity": "blocker",
                "signature": "pixel:bloom_blowout",
                "summary": f"Overexposed white blowout ({white_ratio * 100:.1f}% pixels > 250 RGB)",
            }
        )

    if magenta_ratio > 0.002:
        violations.append(
            {
                "severity": "blocker",
                "signature": "pixel:missing_shader_magenta",
                "summary": f"Missing-shader magenta pixels detected ({magenta_ratio * 100:.2f}%)",
            }
        )

    return {
        "available": True,
        "phase": phase_norm,
        "width": w,
        "height": h,
        "meanLuminance": round(mean_lum, 2),
        "darkPixelRatio": round(dark_ratio, 4),
        "overexposedWhiteRatio": round(white_ratio, 4),
        "magentaRatio": round(magenta_ratio, 5),
        "violations": violations,
    }


def compute_frame_diff_pct(before_bytes: bytes, after_bytes: bytes) -> float | None:
    """Return percentage (0..100) of pixels with L1 RGB delta > 18 between before/after frames."""
    if not before_bytes or not after_bytes:
        return None
    deps = _try_import_pil_numpy()
    if deps is None:
        return None
    Image, _, np = deps
    try:
        with Image.open(io.BytesIO(before_bytes)) as im_a, Image.open(io.BytesIO(after_bytes)) as im_b:
            a = np.asarray(im_a.convert("RGB").resize((320, 180)), dtype=np.int16)
            b = np.asarray(im_b.convert("RGB").resize((320, 180)), dtype=np.int16)
        delta = np.abs(a - b).sum(axis=2)
        return round(float((delta > 18).mean() * 100.0), 2)
    except Exception:
        return None


def draw_coord_grid(image_bytes: bytes, out_path: Path | str) -> bool:
    """Draw a subtle 0..1000 normalized coordinate grid (major lines every 100) for LLM aiming."""
    if not image_bytes:
        return False
    deps = _try_import_pil_numpy()
    if deps is None:
        return False
    Image, ImageDraw, _ = deps
    try:
        with Image.open(io.BytesIO(image_bytes)) as base:
            rgba = base.convert("RGBA")
            w, h = rgba.size
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Minor 50-unit ticks (very faint) and major 100-unit lines
            for step in range(50, 1000, 50):
                is_major = (step % 100) == 0
                x = int(round(w * step / 1000.0))
                y = int(round(h * step / 1000.0))
                color = (0, 240, 255, 85) if is_major else (0, 240, 255, 32)
                draw.line([(x, 0), (x, h)], fill=color, width=1)
                draw.line([(0, y), (w, y)], fill=color, width=1)

                if is_major:
                    label = str(step)
                    # Top edge pill
                    draw.rectangle([(x - 16, 2), (x + 18, 18)], fill=(0, 0, 0, 175))
                    draw.text((x - 12, 4), label, fill=(0, 255, 255, 255))
                    # Left edge pill
                    draw.rectangle([(2, y - 8), (34, y + 8)], fill=(0, 0, 0, 175))
                    draw.text((5, y - 6), label, fill=(0, 255, 255, 255))

            merged = Image.alpha_composite(rgba, overlay).convert("RGB")
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fmt = "PNG" if dest.suffix.lower() == ".png" else "JPEG"
            if fmt == "JPEG":
                merged.save(dest, format="JPEG", quality=88)
            else:
                merged.save(dest, format="PNG")
            return True
    except Exception:
        return False


def run_hygiene_audit(
    bridge: BridgeClient,
    *,
    phase: str = "day",
    forbidden_tokens: Sequence[str] | None = None,
    max_width: int = 1920,
    max_height: int = 1080,
    full_res: bool = False,
    save_frame_path: Path | str | None = None,
    clearance_names: Sequence[str] | None = None,
    min_fps: float = 30.0,
    max_hitch_ms: float = 120.0,
) -> dict[str, Any]:
    """Run deterministic UI, pixel, telemetry/findings, and optional 3D clearance audit."""
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    ui_args: dict[str, Any] = {}
    if forbidden_tokens:
        ui_args["forbiddenTokens"] = list(forbidden_tokens)

    ui_audit: dict[str, Any] = {}
    try:
        ui_audit = bridge.ui_audit(**ui_args)
    except BridgeError as exc:
        warnings.append({"signature": "audit:ui_audit_unavailable", "summary": str(exc)})

    for item in ui_audit.get("outOfBounds") or []:
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": f"ui_oob:{item.get('name', 'unknown')}",
                "summary": f"UI element out of bounds: {item.get('name')} ({item.get('path')})",
            }
        )
    for item in ui_audit.get("textHygiene") or []:
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": f"ui_text_hygiene:{item.get('name', 'unknown')}:{item.get('token', '')}",
                "summary": f"Forbidden token '{item.get('token')}' visible in {item.get('name')}: {item.get('text')}",
            }
        )
    for item in ui_audit.get("truncatedText") or []:
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": f"ui_truncated:{item.get('name', 'unknown')}",
                "summary": f"Truncated TMP_Text in {item.get('name')}: {item.get('text')}",
            }
        )
    for item in ui_audit.get("overlaps") or []:
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": f"ui_overlap:{item.get('a', '')}:{item.get('b', '')}",
                "summary": f"UI overlap ({item.get('ratio')}) between {item.get('a')} and {item.get('b')}",
            }
        )

    # HD capture + pixel audit
    frame_path_str = ""
    pixel_audit: dict[str, Any] = {"available": False, "violations": []}
    try:
        cap = bridge.capture(
            fresh=True,
            quality=90,
            full_res=full_res,
            max_width=0 if full_res else max_width,
            max_height=0 if full_res else max_height,
        )
        if cap.jpeg:
            if save_frame_path is not None:
                p = Path(save_frame_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(cap.jpeg)
                frame_path_str = str(p)
            pixel_audit = analyze_frame_pixels(cap.jpeg, phase=phase)
            for v in pixel_audit.get("violations") or []:
                entry = {"category": "visual_ui", **v}
                if v.get("severity") == "blocker":
                    blockers.append(entry)
                else:
                    warnings.append(entry)
    except BridgeError as exc:
        warnings.append({"signature": "audit:capture_failed", "summary": str(exc)})

    # Optional 3D visual clearance audit
    bounds_audit: dict[str, Any] = {}
    if clearance_names:
        try:
            bounds_audit = bridge.bounds_audit(nameContains=list(clearance_names))
            for v in bounds_audit.get("violations") or []:
                warnings.append(
                    {
                        "category": "visual_ui",
                        "severity": "warning",
                        "signature": f"clearance:{v.get('a', '')}:{v.get('b', '')}",
                        "summary": f"3D clearance violation {v.get('a')} vs {v.get('b')} (dist={v.get('distM')}m < sumR={v.get('sumRadiusM')}m)",
                    }
                )
        except BridgeError as exc:
            warnings.append({"signature": "audit:bounds_audit_unavailable", "summary": str(exc)})

    # Telemetry + bridge anomaly findings
    telemetry_raw: dict[str, Any] = {}
    findings: list[dict[str, Any]] = []
    try:
        resp = bridge.telemetry(include_findings=True)
        if isinstance(resp, dict) and "telemetry" in resp:
            telemetry_raw = resp.get("telemetry") or {}
            findings = list(resp.get("findings") or [])
        elif isinstance(resp, dict):
            telemetry_raw = resp
    except BridgeError as exc:
        warnings.append({"signature": "audit:telemetry_failed", "summary": str(exc)})

    fps = telemetry_raw.get("fps")
    if isinstance(fps, (int, float)) and fps > 0 and fps < min_fps:
        blockers.append(
            {
                "category": "perf_leak",
                "severity": "blocker",
                "signature": "perf:low_fps",
                "summary": f"Sustained FPS {fps:.1f} below threshold {min_fps:.1f}",
            }
        )
    max_hitch = telemetry_raw.get("maxHitchMs")
    if isinstance(max_hitch, (int, float)) and max_hitch > max_hitch_ms:
        warnings.append(
            {
                "category": "perf_leak",
                "severity": "warning",
                "signature": "perf:hitch_gt_threshold",
                "summary": f"Max hitch {max_hitch:.1f}ms exceeded {max_hitch_ms:.1f}ms",
            }
        )

    for f in findings:
        cat = str(f.get("category", ""))
        sev = str(f.get("severity", "warning"))
        if cat == "script_error" and sev == "blocker":
            blockers.append(f)
        elif sev == "blocker":
            warnings.append(f)

    return {
        "passed": len(blockers) == 0,
        "blockerCount": len(blockers),
        "warningCount": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
        "uiAudit": ui_audit,
        "pixelAudit": pixel_audit,
        "boundsAudit": bounds_audit,
        "telemetry": telemetry_raw,
        "findings": findings,
        "framePath": frame_path_str,
    }
