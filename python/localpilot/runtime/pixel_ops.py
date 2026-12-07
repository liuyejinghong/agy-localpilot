"""Deterministic frame pixel analysis, diffing, coordinate grid overlay, and contact sheet builder."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Sequence

from .media_utils import try_import_pil_numpy


def analyze_frame_pixels(image_bytes: bytes, *, phase: str = "day") -> dict[str, Any]:
    """Compute deterministic luminance, overexposure (Bloom blowout), and magenta-shader metrics."""
    if not image_bytes:
        return {"available": False, "error": "empty image bytes", "violations": []}

    deps = try_import_pil_numpy()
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

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    mean_lum = float(lum.mean())
    p10, p50, p90, p95 = (float(x) for x in np.percentile(lum, [10, 50, 90, 95]))
    hero_ground_contrast_delta = round(p95 - p50, 2)
    dark_ratio = float((lum < 12.0).mean())
    white_ratio = float(((r > 250.0) & (g > 250.0) & (b > 250.0)).mean())
    magenta_ratio = float(((r > 220.0) & (g < 40.0) & (b > 220.0)).mean())
    bright_cyan_ratio = float(
        ((np.abs(r - 69.0) <= 25.5) & (np.abs(g - 196.0) <= 25.5) & (np.abs(b - 232.0) <= 25.5)).mean()
    )

    phase_norm = (phase or "day").strip().lower()
    violations: list[dict[str, Any]] = []

    if phase_norm in ("day", "morning") and mean_lum < 25.0:
        violations.append(
            {
                "severity": "blocker",
                "signature": "pixel:day_too_dark",
                "summary": f"Daytime frame too dark (phase={phase_norm}, meanLuminance={mean_lum:.1f} < 25.0)",
            }
        )
    elif phase_norm == "dusk" and mean_lum < 15.0:
        violations.append(
            {
                "severity": "blocker",
                "signature": "pixel:dusk_too_dark",
                "summary": f"Dusk frame too dark (meanLuminance={mean_lum:.1f} < 15.0)",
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
        "lumaP10": round(p10, 2),
        "lumaP50": round(p50, 2),
        "lumaP90": round(p90, 2),
        "lumaP95": round(p95, 2),
        "heroGroundContrastDelta": hero_ground_contrast_delta,
        "darkPixelRatio": round(dark_ratio, 4),
        "overexposedWhiteRatio": round(white_ratio, 4),
        "magentaRatio": round(magenta_ratio, 5),
        "brightCyanRatio": round(bright_cyan_ratio, 5),
        "violations": violations,
    }


def compute_frame_diff_pct(before_bytes: bytes, after_bytes: bytes) -> float | None:
    """Return percentage (0..100) of pixels with L1 RGB delta > 18 between before/after frames."""
    if not before_bytes or not after_bytes:
        return None
    deps = try_import_pil_numpy()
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
    deps = try_import_pil_numpy()
    if deps is None:
        return False
    Image, ImageDraw, _ = deps
    try:
        with Image.open(io.BytesIO(image_bytes)) as base:
            rgba = base.convert("RGBA")
            w, h = rgba.size
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            for step in range(50, 1000, 50):
                is_major = (step % 100) == 0
                x = int(round(w * step / 1000.0))
                y = int(round(h * step / 1000.0))
                color = (0, 240, 255, 85) if is_major else (0, 240, 255, 32)
                draw.line([(x, 0), (x, h)], fill=color, width=1)
                draw.line([(0, y), (w, y)], fill=color, width=1)

                if is_major:
                    label = str(step)
                    draw.rectangle([(x - 16, 2), (x + 18, 18)], fill=(0, 0, 0, 175))
                    draw.text((x - 12, 4), label, fill=(0, 255, 255, 255))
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


def build_contact_sheet(
    frames: Sequence[bytes],
    labels: Sequence[str],
    out_path: Path | str,
    *,
    cols: int = 2,
    tile_size: tuple[int, int] = (960, 540),
) -> bool:
    """Stitch multiple captured JPEG frames into one labeled comparison contact sheet."""
    valid = [(raw, labels[i] if i < len(labels) else f"frame_{i}") for i, raw in enumerate(frames) if raw]
    if not valid:
        return False
    deps = try_import_pil_numpy()
    if deps is None:
        return False
    Image, ImageDraw, _ = deps
    try:
        cols = max(1, int(cols))
        rows = math.ceil(len(valid) / cols)
        tw, th = int(tile_size[0]), int(tile_size[1])
        sheet = Image.new("RGB", (cols * tw, rows * th), (14, 16, 20))
        draw = ImageDraw.Draw(sheet)

        for idx, (raw, label) in enumerate(valid):
            r, c = idx // cols, idx % cols
            ox, oy = c * tw, r * th
            with Image.open(io.BytesIO(raw)) as im:
                tile = im.convert("RGB").resize((tw, th))
            sheet.paste(tile, (ox, oy))
            pill_w = min(tw - 16, max(120, len(label) * 9 + 20))
            draw.rectangle([(ox + 8, oy + 8), (ox + 8 + pill_w, oy + 32)], fill=(10, 14, 22))
            draw.text((ox + 16, oy + 14), label, fill=(0, 255, 255))

        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fmt = "PNG" if dest.suffix.lower() == ".png" else "JPEG"
        if fmt == "JPEG":
            sheet.save(dest, format="JPEG", quality=88)
        else:
            sheet.save(dest, format="PNG")
        return True
    except Exception:
        return False
