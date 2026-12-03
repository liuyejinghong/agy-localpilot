"""Shared media, image-hygiene, luma, slug, and journal utilities (strictly lazy PIL/numpy)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def try_import_pil_numpy() -> tuple[Any, Any, Any] | None:
    try:
        from PIL import Image, ImageDraw
        import numpy as np

        return Image, ImageDraw, np
    except Exception:
        return None


def is_clean_image(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
        return False
    stem_l = path.stem.lower()
    if stem_l.endswith("_grid") or "_grid_" in stem_l or stem_l.endswith("_flip_heatmap"):
        return False
    return True


def slug(text: str, *, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return cleaned[:max_len] or "frame"


def frame_mean_luma(path: Path) -> float | None:
    deps = try_import_pil_numpy()
    if deps is None:
        return None
    Image, _, np = deps
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize((160, 90)), dtype=np.float32)
        return float((0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).mean())
    except Exception:
        return None


def load_journal_steps(path_or_dir: Path | str | None) -> list[dict[str, Any]]:
    if not path_or_dir:
        return []
    p = Path(path_or_dir).expanduser()
    jp = (p / "journal.jsonl") if p.is_dir() else p
    if not jp.is_file():
        return []
    steps: list[dict[str, Any]] = []
    try:
        for line in jp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("kind") == "step":
                steps.append(rec)
    except OSError:
        return []
    return steps
