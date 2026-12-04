"""Temporal action-clip capture, ROI tracking, and dual storyboard rendering (`play clip`).

Supports explicit `hd` polling (native 1920x1080 capture for sharp ROI crops) and zero-GC
`ring` recording (960x540 60-frame MediaCapture ring dumped via /tmp).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from .bridge_client import BridgeClient
from .media_utils import slug as _slug, try_import_pil_numpy
from .pixel_ops import compute_frame_diff_pct

ACTION_CLIP_SCHEMA = "localpilot.action_clip.v1"


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _make_box_around(cx: float, cy: float, w_frac: float, h_frac: float) -> tuple[float, float, float, float]:
    wf = max(0.12, min(0.85, float(w_frac)))
    hf = max(0.15, min(0.85, float(h_frac)))
    half_w = wf * 0.5
    half_h = hf * 0.5
    cx_c = max(half_w, min(1.0 - half_w, _clamp01(cx)))
    cy_c = max(half_h, min(1.0 - half_h, _clamp01(cy)))
    return (
        round(cx_c - half_w, 4),
        round(cy_c - half_h, 4),
        round(cx_c + half_w, 4),
        round(cy_c + half_h, 4),
    )


def compute_roi_box(
    frames: Sequence[bytes],
    *,
    focus_xy: tuple[float, float] | None = None,
    roi_scale: float = 0.32,
) -> tuple[tuple[float, float, float, float], str]:
    """Compute normalized (x0, y0, x1, y1) ROI box and provenance label."""
    w_frac = max(0.15, min(0.75, float(roi_scale)))
    h_frac = max(0.18, min(0.80, w_frac * 1.25))

    if focus_xy is not None:
        return _make_box_around(focus_xy[0], focus_xy[1], w_frac, h_frac), "explicit"

    deps = try_import_pil_numpy()
    if deps is None or len(frames) < 2:
        return _make_box_around(0.5, 0.5, w_frac, h_frac), "auto_uncertain"

    Image, _, np = deps
    try:
        gw, gh = 160, 90
        arrays = []
        step = max(1, len(frames) // 16)
        for raw in frames[::step]:
            if not raw:
                continue
            with Image.open(io.BytesIO(raw)) as im:
                arrays.append(np.asarray(im.convert("RGB").resize((gw, gh)), dtype=np.int16))
        if len(arrays) < 2:
            return _make_box_around(0.5, 0.5, w_frac, h_frac), "auto_uncertain"

        acc = np.zeros((gh, gw), dtype=np.float32)
        for i in range(1, len(arrays)):
            delta = np.abs(arrays[i] - arrays[i - 1]).sum(axis=2)
            acc += (delta > 24).astype(np.float32)

        # Restrict auto-ROI search strictly to central playfield to avoid HUD edges
        x_lo, x_hi = int(gw * 0.12), int(gw * 0.88)
        y_lo, y_hi = int(gh * 0.12), int(gh * 0.82)
        masked = np.zeros_like(acc)
        masked[y_lo:y_hi, x_lo:x_hi] = acc[y_lo:y_hi, x_lo:x_hi]

        total = float(masked.sum())
        if total <= 1.0:
            return _make_box_around(0.5, 0.5, w_frac, h_frac), "auto_uncertain"

        ys, xs = np.indices(masked.shape)
        cx = float((xs * masked).sum() / total) / float(gw)
        cy = float((ys * masked).sum() / total) / float(gh)
        return _make_box_around(cx, cy, w_frac, h_frac), "auto_uncertain"
    except Exception:
        return _make_box_around(0.5, 0.5, w_frac, h_frac), "auto_uncertain"


def compute_roi_diff_pct(
    before_bytes: bytes,
    after_bytes: bytes,
    roi_box: tuple[float, float, float, float],
) -> float | None:
    """Compute percentage (0..100) of pixels with L1 RGB delta > 18 strictly inside roi_box."""
    if not before_bytes or not after_bytes:
        return None
    deps = try_import_pil_numpy()
    if deps is None:
        return None
    Image, _, np = deps
    try:
        x0, y0, x1, y1 = roi_box
        with Image.open(io.BytesIO(before_bytes)) as im_a, Image.open(io.BytesIO(after_bytes)) as im_b:
            wa, ha = im_a.size
            wb, hb = im_b.size
            crop_a = im_a.convert("RGB").crop(
                (int(wa * x0), int(ha * y0), max(int(wa * x0) + 1, int(wa * x1)), max(int(ha * y0) + 1, int(ha * y1)))
            ).resize((240, 180))
            crop_b = im_b.convert("RGB").crop(
                (int(wb * x0), int(hb * y0), max(int(wb * x0) + 1, int(wb * x1)), max(int(hb * y0) + 1, int(hb * y1)))
            ).resize((240, 180))
            a = np.asarray(crop_a, dtype=np.int16)
            b = np.asarray(crop_b, dtype=np.int16)
        delta = np.abs(a - b).sum(axis=2)
        return round(float((delta > 18).mean() * 100.0), 2)
    except Exception:
        return None


def select_temporal_keyframes(
    roi_deltas: Sequence[float | None],
    *,
    global_deltas: Sequence[float | None] | None = None,
    tiles: int = 12,
    has_trigger: bool = False,
) -> list[int]:
    """Hybrid anchored keyframe selection preserving pre/post peaks + chronological backbone.

    `roi_deltas` has length N where index 0 is None and index i (i >= 1) is the ROI delta
    between frame i-1 and frame i. When `global_deltas` is provided, localized ROI activity
    is scored via `roi_delta - 0.5 * global_delta` so global day/night lighting shifts do not
    steal peak slots from localized object/construction transitions.
    """
    n = len(roi_deltas)
    if n <= 0:
        return []
    target = max(2, min(int(tiles), n))
    if n <= target:
        return list(range(n))

    chosen: set[int] = {0, n - 1}
    if has_trigger and n >= 2:
        chosen.add(1)

    # Pick up to 2 localized ROI peak transitions spaced >= 2 frames apart, keeping pre/post pair (k-1, k)
    scored: list[tuple[float, int]] = []
    for idx, d in enumerate(roi_deltas):
        if idx < 1 or d is None or float(d) <= 0.5:
            continue
        gd = float(global_deltas[idx]) if (global_deltas and idx < len(global_deltas) and global_deltas[idx] is not None) else 0.0
        # Penalize global lighting/camera sweeps so localized ROI transitions win peak slots
        score = max(0.0, float(d) - 0.5 * gd) if gd > 15.0 else float(d)
        if score > 0.5:
            scored.append((score, idx))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    peak_indices: list[int] = []
    for _, idx in scored:
        if len(peak_indices) >= 2:
            break
        if any(abs(idx - p) < 2 for p in peak_indices):
            continue
        if len(chosen | {idx - 1, idx}) <= target:
            peak_indices.append(idx)
            chosen.add(idx - 1)
            chosen.add(idx)

    # Fill remaining slots evenly across [0..n-1] for steady chronological continuity
    if len(chosen) < target:
        # Generate evenly spaced candidate positions and pick closest unselected frames
        for slot in range(target):
            if len(chosen) >= target:
                break
            ideal = int(round(slot * (n - 1) / float(max(1, target - 1))))
            if ideal not in chosen:
                chosen.add(ideal)

    if len(chosen) < target:
        # Greedy max-gap insertion so remaining slots cover the widest chronological gaps
        while len(chosen) < target:
            ordered = sorted(chosen)
            best_gap = -1
            best_mid = -1
            for a, b in zip(ordered, ordered[1:]):
                if b - a > best_gap:
                    best_gap = b - a
                    best_mid = (a + b) // 2
            if best_mid < 0 or best_mid in chosen:
                break
            chosen.add(best_mid)

    return sorted(chosen)[:target]


def _render_storyboard(
    frames: Sequence[bytes],
    labels: Sequence[str],
    out_path: Path,
    *,
    header_text: str,
    cols: int,
    tile_size: tuple[int, int],
    roi_box: tuple[float, float, float, float] | None = None,
) -> bool:
    """Render a labeled chronological storyboard (full-frame or native-cropped ROI)."""
    if not frames:
        return False
    deps = try_import_pil_numpy()
    if deps is None:
        return False
    Image, ImageDraw, _ = deps
    try:
        cols = max(1, int(cols))
        rows = math.ceil(len(frames) / cols)
        tw, th = int(tile_size[0]), int(tile_size[1])
        header_h = 30
        sheet = Image.new("RGB", (cols * tw, header_h + rows * th), (14, 16, 20))
        draw = ImageDraw.Draw(sheet)

        draw.rectangle([(0, 0), (cols * tw, header_h)], fill=(18, 22, 30))
        draw.text((12, 8), header_text[:180], fill=(220, 232, 245))

        for idx, raw in enumerate(frames):
            if not raw:
                continue
            r, c = idx // cols, idx % cols
            ox, oy = c * tw, header_h + r * th
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                if roi_box is not None:
                    iw, ih = rgb.size
                    x0, y0, x1, y1 = roi_box
                    crop_rect = (
                        int(round(iw * x0)),
                        int(round(ih * y0)),
                        max(int(round(iw * x0)) + 1, int(round(iw * x1))),
                        max(int(round(ih * y0)) + 1, int(round(ih * y1))),
                    )
                    rgb = rgb.crop(crop_rect)
                tile = rgb.resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(tile, (ox, oy))
            label = labels[idx] if idx < len(labels) else f"#{idx + 1}"
            pill_w = min(tw - 12, max(120, len(label) * 7 + 18))
            draw.rectangle([(ox + 6, oy + 6), (ox + 6 + pill_w, oy + 26)], fill=(10, 14, 22))
            draw.text((ox + 12, oy + 10), label, fill=(0, 245, 255))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path, format="JPEG", quality=88)
        return True
    except Exception:
        return False


def _encode_mp4(frame_paths: Sequence[Path], mp4_path: Path, fps: float) -> str:
    """Encode sequential JPEG frames to H.264 MP4 via ffmpeg if installed."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or len(frame_paths) < 2:
        return ""
    list_file: Path | None = None
    try:
        rate = max(0.5, min(30.0, float(fps)))
        frame_dur = 1.0 / rate
        with tempfile.NamedTemporaryFile("w", suffix=".txt", prefix="lp-ffconcat-", delete=False, encoding="utf-8") as tf:
            for p in frame_paths:
                escaped = str(p.resolve()).replace("'", "'\\''")
                tf.write(f"file '{escaped}'\n")
                tf.write(f"duration {frame_dur:.4f}\n")
            # ffmpeg concat demuxer needs last file repeated to respect its duration
            escaped_last = str(frame_paths[-1].resolve()).replace("'", "'\\''")
            tf.write(f"file '{escaped_last}'\n")
            list_file = Path(tf.name)

        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-y",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0 and mp4_path.is_file() and mp4_path.stat().st_size > 0:
            return str(mp4_path)
        return ""
    except Exception:
        return ""
    finally:
        if list_file is not None:
            try:
                list_file.unlink(missing_ok=True)
            except OSError:
                pass


def capture_action_clip(
    bridge: BridgeClient,
    out_dir: Path | str,
    prefix: str,
    *,
    label: str = "action",
    source: str = "hd",
    duration: float = 20.0,
    fps: float = 1.5,
    tiles: int = 12,
    focus_xy: tuple[float, float] | None = None,
    click_xy: tuple[float, float] | None = None,
    click_button: str = "left",
    keys: Sequence[str] | None = None,
    roi_scale: float = 0.32,
    full_res: bool = False,
    max_width: int = 1920,
    max_height: int = 1080,
    quality: int = 88,
    no_mp4: bool = False,
) -> dict[str, Any]:
    """Capture a continuous temporal clip + dual filmstrips (full-frame + zoomed ROI) + optional MP4."""
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    safe_label = _slug(label, max_len=28)
    clip_stem = f"clip_{prefix}_{safe_label}"
    frames_dir = out_path / "clips" / f"{clip_stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    src_mode = "ring" if (source or "hd").strip().lower() == "ring" else "hd"
    dur_s = max(2.0, min(90.0, float(duration)))
    target_fps = max(0.4, min(4.0, float(fps)))
    interval_s = 1.0 / target_fps
    tile_count = 9 if int(tiles) <= 9 else 12

    effective_focus = focus_xy if focus_xy is not None else click_xy
    has_trigger = bool(click_xy is not None or keys)

    raw_frames: list[dict[str, Any]] = []
    trigger_rel_t: float | None = None
    t0_mono = time.monotonic()

    if src_mode == "ring":
        ring_dump_dir = Path("/tmp") / f"localpilot-ring-{os.getpid()}-{int(time.time() * 1000)}"
        try:
            bridge.record(action="start", fps=target_fps, quality=min(90, max(50, int(quality))))
            time.sleep(min(0.35, interval_s))
            if click_xy is not None:
                trigger_rel_t = round(time.monotonic() - t0_mono, 3)
                bridge.pointer(action="click", nx=click_xy[0], ny=click_xy[1], button=click_button, duration=0.06)
            elif keys:
                trigger_rel_t = round(time.monotonic() - t0_mono, 3)
                bridge.input(action="tap", keys=list(keys), duration=0.12)
            time.sleep(dur_s)
            bridge.record(action="stop")
            bridge.record(action="dump", dir=str(ring_dump_dir))

            dumped = sorted(ring_dump_dir.glob("frame_*.jpg"))
            n_dumped = len(dumped)
            for idx, fp in enumerate(dumped):
                raw_bytes = fp.read_bytes()
                est_rel = round((idx / float(max(1, n_dumped - 1))) * dur_s, 3) if n_dumped > 1 else 0.0
                dest_fp = frames_dir / f"frame_{idx:04d}.jpg"
                dest_fp.write_bytes(raw_bytes)
                w, h = 0, 0
                deps = try_import_pil_numpy()
                if deps is not None:
                    try:
                        with deps[0].open(io.BytesIO(raw_bytes)) as im:
                            w, h = im.size
                    except Exception:
                        pass
                raw_frames.append(
                    {
                        "index": idx,
                        "tRelSec": est_rel,
                        "gameT": 0.0,
                        "frameNum": idx,
                        "width": w,
                        "height": h,
                        "path": str(dest_fp),
                        "bytes": raw_bytes,
                    }
                )
        finally:
            shutil.rmtree(ring_dump_dir, ignore_errors=True)
    else:
        # HD polling mode: t=0 pre-roll -> optional trigger -> paced capture loop
        def _grab(idx: int) -> dict[str, Any]:
            cap = bridge.capture(
                fresh=True,
                quality=quality,
                full_res=full_res,
                max_width=0 if full_res else max_width,
                max_height=0 if full_res else max_height,
            )
            rel_t = round(time.monotonic() - t0_mono, 3)
            dest_fp = frames_dir / f"frame_{idx:04d}.jpg"
            dest_fp.write_bytes(cap.jpeg)
            return {
                "index": idx,
                "tRelSec": rel_t,
                "gameT": round(float(cap.t), 3),
                "frameNum": int(cap.frame),
                "width": int(cap.width),
                "height": int(cap.height),
                "path": str(dest_fp),
                "bytes": cap.jpeg,
            }

        raw_frames.append(_grab(0))
        if click_xy is not None:
            trigger_rel_t = round(time.monotonic() - t0_mono, 3)
            bridge.pointer(action="click", nx=click_xy[0], ny=click_xy[1], button=click_button, duration=0.06)
            time.sleep(min(0.25, interval_s * 0.5))
        elif keys:
            trigger_rel_t = round(time.monotonic() - t0_mono, 3)
            bridge.input(action="tap", keys=list(keys), duration=0.12)
            time.sleep(min(0.25, interval_s * 0.5))

        deadline = t0_mono + dur_s
        next_tick = time.monotonic()
        idx = 1
        while True:
            now = time.monotonic()
            if now >= deadline and idx >= 2:
                break
            if now < next_tick:
                sleep_for = min(next_tick - now, max(0.0, deadline - now))
                if sleep_for > 0:
                    time.sleep(sleep_for)
            raw_frames.append(_grab(idx))
            idx += 1
            next_tick = max(next_tick + interval_s, time.monotonic())
            if time.monotonic() >= deadline:
                break

    # Compute honest sampling metrics
    rel_times = [float(f["tRelSec"]) for f in raw_frames]
    gaps = [round(b - a, 3) for a, b in zip(rel_times, rel_times[1:]) if b >= a]
    actual_dur = round(rel_times[-1] - rel_times[0], 3) if len(rel_times) >= 2 else 0.0
    actual_fps = round((len(raw_frames) - 1) / actual_dur, 2) if actual_dur > 0.05 else 0.0
    mean_gap = round(statistics.mean(gaps), 3) if gaps else 0.0
    max_gap = round(max(gaps), 3) if gaps else 0.0
    src_w = int(raw_frames[0]["width"]) if raw_frames else 0
    src_h = int(raw_frames[0]["height"]) if raw_frames else 0

    bytes_seq = [f["bytes"] for f in raw_frames]
    roi_box, roi_source = compute_roi_box(bytes_seq, focus_xy=effective_focus, roi_scale=roi_scale)

    roi_deltas: list[float | None] = [None]
    global_deltas: list[float | None] = [None]
    for i in range(1, len(bytes_seq)):
        roi_deltas.append(compute_roi_diff_pct(bytes_seq[i - 1], bytes_seq[i], roi_box))
        global_deltas.append(compute_frame_diff_pct(bytes_seq[i - 1], bytes_seq[i]))

    valid_roi_deltas = [float(d) for d in roi_deltas if d is not None]
    median_roi_delta = round(statistics.median(valid_roi_deltas), 2) if valid_roi_deltas else 0.0
    max_roi_delta = round(max(valid_roi_deltas), 2) if valid_roi_deltas else 0.0
    abrupt_jumps: list[dict[str, Any]] = []
    for i in range(1, len(roi_deltas)):
        d = roi_deltas[i]
        if d is not None and d >= 10.0 and d >= max(10.0, median_roi_delta * 3.0):
            abrupt_jumps.append(
                {
                    "fromIndex": i - 1,
                    "toIndex": i,
                    "fromT": raw_frames[i - 1]["tRelSec"],
                    "toT": raw_frames[i]["tRelSec"],
                    "roiDeltaPct": d,
                    "globalDeltaPct": global_deltas[i],
                }
            )

    selected_indices = select_temporal_keyframes(
        roi_deltas, global_deltas=global_deltas, tiles=tile_count, has_trigger=has_trigger
    )
    selected_bytes = [bytes_seq[i] for i in selected_indices]
    selected_times = [float(raw_frames[i]["tRelSec"]) for i in selected_indices]
    shown_gaps = [round(b - a, 2) for a, b in zip(selected_times, selected_times[1:]) if b >= a]
    shown_max_gap = round(max(shown_gaps), 2) if shown_gaps else 0.0
    selected_labels = []
    for pos, i in enumerate(selected_indices, start=1):
        t_s = raw_frames[i]["tRelSec"]
        rd = roi_deltas[i]
        d_str = f" | dROI={rd:.1f}%" if rd is not None else " | pre"
        selected_labels.append(f"#{pos:02d} t=+{t_s:.1f}s{d_str}")

    cols = 4 if len(selected_bytes) >= 10 else 3
    header_base = (
        f"src={src_mode} {src_w}x{src_h} | {actual_fps:.2f}Hz | "
        f"rawMaxGap={max_gap:.2f}s shownMaxGap={shown_max_gap:.2f}s | roi={roi_source}"
    )

    filmstrip_path = out_path / f"{clip_stem}_filmstrip.jpg"
    roi_path = out_path / f"{clip_stem}_roi.jpg"

    filmstrip_ok = _render_storyboard(
        selected_bytes,
        selected_labels,
        filmstrip_path,
        header_text=f"FULL TIMELINE | {header_base}",
        cols=cols,
        tile_size=(640, 360),
        roi_box=None,
    )
    roi_ok = _render_storyboard(
        selected_bytes,
        selected_labels,
        roi_path,
        header_text=f"ROI CLOSE-UP {roi_box} | {header_base}",
        cols=cols,
        tile_size=(480, 360),
        roi_box=roi_box,
    )

    frame_paths = [Path(f["path"]) for f in raw_frames]
    mp4_dest = out_path / f"{clip_stem}.mp4"
    mp4_path = "" if no_mp4 else _encode_mp4(frame_paths, mp4_dest, fps=actual_fps or target_fps)

    # Strip raw bytes before serializing metadata
    frames_meta = []
    for i, f in enumerate(raw_frames):
        frames_meta.append(
            {
                "index": f["index"],
                "tRelSec": f["tRelSec"],
                "gameT": f["gameT"],
                "frameNum": f["frameNum"],
                "width": f["width"],
                "height": f["height"],
                "path": f["path"],
                "roiDeltaPct": roi_deltas[i],
                "globalDeltaPct": global_deltas[i],
                "selected": i in selected_indices,
            }
        )

    meta_payload = {
        "schema": ACTION_CLIP_SCHEMA,
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": safe_label,
        "sourceMode": src_mode,
        "sourceResolution": [src_w, src_h],
        "requestedDurationSec": dur_s,
        "actualDurationSec": actual_dur,
        "requestedFps": target_fps,
        "actualFps": actual_fps,
        "meanGapSec": mean_gap,
        "maxGapSec": max_gap,
        "shownMaxGapSec": shown_max_gap,
        "frameCount": len(raw_frames),
        "triggerRelSec": trigger_rel_t,
        "roiBoxNorm": list(roi_box),
        "roiSource": roi_source,
        "medianRoiStepDeltaPct": median_roi_delta,
        "maxRoiStepDeltaPct": max_roi_delta,
        "abruptJumpIntervals": abrupt_jumps,
        "selectedIndices": selected_indices,
        "filmstripPath": str(filmstrip_path) if filmstrip_ok else "",
        "roiFilmstripPath": str(roi_path) if roi_ok else "",
        "mp4Path": mp4_path,
        "framesDir": str(frames_dir),
        "frames": frames_meta,
    }
    meta_path = out_path / f"{clip_stem}_meta.json"
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "action": "clip",
        "label": safe_label,
        "sourceMode": src_mode,
        "sourceResolution": [src_w, src_h],
        "frameCount": len(raw_frames),
        "selectedCount": len(selected_indices),
        "actualDurationSec": actual_dur,
        "actualFps": actual_fps,
        "meanGapSec": mean_gap,
        "maxGapSec": max_gap,
        "shownMaxGapSec": shown_max_gap,
        "roiBoxNorm": list(roi_box),
        "roiSource": roi_source,
        "maxRoiStepDeltaPct": max_roi_delta,
        "abruptJumpCount": len(abrupt_jumps),
        "filmstripPath": str(filmstrip_path) if filmstrip_ok else "",
        "roiFilmstripPath": str(roi_path) if roi_ok else "",
        "mp4Path": mp4_path,
        "metaPath": str(meta_path),
        "lastGameT": float(raw_frames[-1]["gameT"]) if raw_frames else 0.0,
    }
