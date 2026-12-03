"""Stage 2.5 zero-token perceptual diff gate using NVlabs/flip (`flip-evaluator`, BSD-3-Clause).

All numpy/PIL/flip_evaluator imports are strictly lazy so stdlib-only CLI entry points remain clean.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .media_utils import is_clean_image, slug

FLIP_GATE_SCHEMA = "localpilot.flip_gate.v1"


def _validate_gate_params(ppd: float, skip_threshold: float, fail_threshold: float) -> None:
    if not math.isfinite(ppd) or ppd <= 0.0:
        raise ValueError(f"ppd must be a finite positive number, got {ppd!r}")
    if not (math.isfinite(skip_threshold) and math.isfinite(fail_threshold)):
        raise ValueError("skip_threshold and fail_threshold must be finite numbers.")
    if not (0.0 <= skip_threshold <= fail_threshold <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0.0 <= skip_threshold ({skip_threshold}) <= fail_threshold ({fail_threshold}) <= 1.0"
        )


def _save_magma_heatmap(err_map_2d: Any, dest: Path) -> str:
    """Save a high-contrast magma-like RGB heatmap PNG from a [0, 1] 2D FLIP error map."""
    import numpy as np
    from PIL import Image

    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0.001, 0.000, 0.014],
            [0.232, 0.059, 0.438],
            [0.716, 0.215, 0.475],
            [0.987, 0.553, 0.349],
            [0.987, 0.991, 0.750],
        ],
        dtype=np.float32,
    )
    vals = np.clip(err_map_2d.astype(np.float32), 0.0, 1.0)
    r = np.interp(vals, stops, colors[:, 0])
    g = np.interp(vals, stops, colors[:, 1])
    b = np.interp(vals, stops, colors[:, 2])
    rgb = np.stack([r, g, b], axis=-1)
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8, mode="RGB").save(dest, format="PNG")
    return str(dest)


def compare_frame_pair(
    reference_path: Path | str,
    test_path: Path | str,
    *,
    heatmap_out_path: Path | str | None = None,
    ppd: float = 67.0,
    skip_threshold: float = 0.05,
    fail_threshold: float = 0.18,
    label: str = "",
) -> dict[str, Any]:
    """Run NVlabs/flip LDR perceptual evaluation on one (reference, test) frame pair."""
    _validate_gate_params(ppd, skip_threshold, fail_threshold)

    import flip_evaluator  # type: ignore[import-untyped]
    import numpy as np
    from PIL import Image

    ref_p = Path(reference_path).expanduser().resolve()
    tst_p = Path(test_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_p}")
    if not tst_p.is_file():
        raise FileNotFoundError(f"Test image not found: {tst_p}")

    with Image.open(ref_p) as im_ref, Image.open(tst_p) as im_tst:
        ref_rgb = im_ref.convert("RGB")
        tst_rgb = im_tst.convert("RGB")
        resized = False
        if tst_rgb.size != ref_rgb.size:
            tst_rgb = tst_rgb.resize(ref_rgb.size, Image.Resampling.LANCZOS)
            resized = True
        w, h = ref_rgb.size
        ref_arr = np.asarray(ref_rgb, dtype=np.float32) / 255.0
        tst_arr = np.asarray(tst_rgb, dtype=np.float32) / 255.0

    err_map, mean_err, _params = flip_evaluator.evaluate(
        ref_arr,
        tst_arr,
        "LDR",
        inputsRGB=True,
        applyMagma=False,
        computeMeanError=True,
        parameters={"ppd": float(ppd)},
    )
    err_arr = np.asarray(err_map, dtype=np.float32)
    if err_arr.ndim == 3:
        err_arr = err_arr[:, :, 0]

    mean_val = float(mean_err)
    p95_val = float(np.percentile(err_arr, 95))
    max_val = float(np.max(err_arr))

    if mean_val < skip_threshold:
        status = "unchanged"
    elif mean_val < fail_threshold:
        status = "changed_review_needed"
    else:
        status = "regression_alert"

    heatmap_str = ""
    if heatmap_out_path is not None:
        heatmap_str = _save_magma_heatmap(err_arr, Path(heatmap_out_path).expanduser().resolve())

    return {
        "label": label or tst_p.name,
        "referencePath": str(ref_p),
        "testPath": str(tst_p),
        "width": w,
        "height": h,
        "resized": resized,
        "meanFLIPError": round(mean_val, 5),
        "p95FLIPError": round(p95_val, 5),
        "maxFLIPError": round(max_val, 5),
        "status": status,
        "heatmapPath": heatmap_str,
    }


def _load_aesthetic_pack_frames(dir_path: Path) -> dict[str, Path] | None:
    manifest_path = dir_path / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != "localpilot.aesthetic_pack.v1":
        return None
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        return None

    mapping: dict[str, Path] = {}
    for idx, entry in enumerate(frames):
        if not isinstance(entry, dict):
            continue
        raw_p = entry.get("packedPath") or entry.get("sourcePath") or ""
        if not raw_p:
            continue
        p = Path(str(raw_p)).expanduser()
        if not p.is_file():
            local = dir_path / p.name
            if local.is_file():
                p = local
            else:
                continue
        layer = str(entry.get("layer") or "frame").strip()
        # aesthetic.py emits "slot" (fallback to "label" or stem for custom manifests)
        lbl = str(entry.get("slot") or entry.get("label") or p.stem).strip()
        key = f"{layer}:{lbl}"
        if key in mapping:
            key = f"{key}_{idx}"
        mapping[key] = p.resolve()
    return mapping or None


def _collect_dir_images(dir_path: Path) -> dict[str, Path]:
    return {p.name: p.resolve() for p in sorted(dir_path.iterdir(), key=lambda x: x.name) if is_clean_image(p)}


def run_flip_gate(
    ref_target: Path | str,
    test_target: Path | str,
    *,
    out_dir: Path | str | None = None,
    skip_threshold: float = 0.05,
    fail_threshold: float = 0.18,
    ppd: float = 67.0,
) -> dict[str, Any]:
    """Evaluate a single frame pair or two screenshot directories / aesthetic_packs."""
    _validate_gate_params(ppd, skip_threshold, fail_threshold)

    ref_p = Path(ref_target).expanduser().resolve()
    tst_p = Path(test_target).expanduser().resolve()

    if not ref_p.exists():
        raise FileNotFoundError(f"Reference path not found: {ref_p}")
    if not tst_p.exists():
        raise FileNotFoundError(f"Test path not found: {tst_p}")

    out_root = Path(out_dir).expanduser().resolve() if out_dir is not None else None
    heatmap_dir = (out_root / "heatmaps") if out_root is not None else None

    pairs_to_run: list[tuple[str, Path, Path]] = []
    unmatched_test: list[str] = []
    missing_ref: list[str] = []
    mode = "single_pair"

    if ref_p.is_file() and tst_p.is_file():
        mode = "single_pair"
        pairs_to_run.append((tst_p.name, ref_p, tst_p))
    elif ref_p.is_dir() and tst_p.is_dir():
        ref_pack = _load_aesthetic_pack_frames(ref_p)
        tst_pack = _load_aesthetic_pack_frames(tst_p)
        if ref_pack is not None and tst_pack is not None:
            mode = "aesthetic_pack"
            ref_map, tst_map = ref_pack, tst_pack
        else:
            mode = "directory"
            ref_map = _collect_dir_images(ref_p)
            tst_map = _collect_dir_images(tst_p)

        used_refs: set[Path] = set()
        for key, t_file in sorted(tst_map.items()):
            if key in ref_map and ref_map[key] not in used_refs:
                pairs_to_run.append((key, ref_map[key], t_file))
                used_refs.add(ref_map[key])
            elif mode == "directory":
                t_stem = t_file.stem
                stem_match = next(
                    (rf for rf in ref_map.values() if rf not in used_refs and rf.stem == t_stem),
                    None,
                )
                if stem_match is not None:
                    pairs_to_run.append((key, stem_match, t_file))
                    used_refs.add(stem_match)
                else:
                    unmatched_test.append(key)
            else:
                unmatched_test.append(key)

        for key, r_file in sorted(ref_map.items()):
            if r_file not in used_refs:
                missing_ref.append(key)
    else:
        raise ValueError("Both --ref and --test must be files, or both must be directories.")

    pair_results: list[dict[str, Any]] = []
    for idx, (label, r_file, t_file) in enumerate(pairs_to_run):
        hm_path = (
            heatmap_dir / f"{idx + 1:02d}_{slug(label, max_len=48)}_flip_heatmap.png"
            if heatmap_dir is not None
            else None
        )
        pair_results.append(
            compare_frame_pair(
                r_file,
                t_file,
                heatmap_out_path=hm_path,
                ppd=ppd,
                skip_threshold=skip_threshold,
                fail_threshold=fail_threshold,
                label=label,
            )
        )

    pair_count = len(pair_results)
    max_mean = max((p["meanFLIPError"] for p in pair_results), default=0.0)
    avg_mean = (sum(p["meanFLIPError"] for p in pair_results) / pair_count) if pair_count > 0 else 0.0
    changed_count = sum(1 for p in pair_results if p["status"] == "changed_review_needed")
    regression_count = sum(1 for p in pair_results if p["status"] == "regression_alert")

    if pair_count == 0:
        skip_critique = False
        decision = "run_opus_critique"
        reason = "未找到可配对的参考基线帧，需进入 Opus 5.5 视觉盲审建立新基线。"
    elif regression_count > 0:
        skip_critique = False
        decision = "visual_regression_alert"
        reason = (
            f"检出 {regression_count}/{pair_count} 张关键帧存在明显视觉回归"
            f"（最大平均 FLIP={max_mean:.4f} >= {fail_threshold:.2f}），必须送审并附热力图排查。"
        )
    elif changed_count == 0 and not unmatched_test and not missing_ref:
        skip_critique = True
        decision = "skip_opus_critique"
        reason = (
            f"全部 {pair_count} 张关键帧 FLIP 感知误差均 < {skip_threshold:.2f}"
            f"（最大 {max_mean:.4f}），肉眼无可见变化，可跳过 Opus 5.5 审美盲审节省 token。"
        )
    else:
        skip_critique = False
        decision = "run_opus_critique"
        notes: list[str] = []
        if changed_count > 0:
            notes.append(f"{changed_count}/{pair_count} 张关键帧有肉眼可见变化")
        if unmatched_test:
            notes.append(f"新增未配对帧 {len(unmatched_test)} 张")
        if missing_ref:
            notes.append(f"缺失基线帧 {len(missing_ref)} 张")
        reason = f"检出{'、'.join(notes)}（最大平均 FLIP={max_mean:.4f}），需送入 Opus 5.5 审美盲审。"

    report: dict[str, Any] = {
        "schema": FLIP_GATE_SCHEMA,
        "ok": True,
        "mode": mode,
        "referenceTarget": str(ref_p),
        "testTarget": str(tst_p),
        "ppd": float(ppd),
        "skipThreshold": float(skip_threshold),
        "failThreshold": float(fail_threshold),
        "pairCount": pair_count,
        "changedCount": changed_count,
        "regressionCount": regression_count,
        "maxMeanFLIPError": round(max_mean, 5),
        "avgMeanFLIPError": round(avg_mean, 5),
        "skipAestheticCritique": skip_critique,
        "decision": decision,
        "reason": reason,
        "unmatchedTestFrames": unmatched_test,
        "missingRefFrames": missing_ref,
        "pairs": pair_results,
        "reportPath": "",
    }

    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)
        rp = out_root / "flip_gate_report.json"
        report["reportPath"] = str(rp)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report
