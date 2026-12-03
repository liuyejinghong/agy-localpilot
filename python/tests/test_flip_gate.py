"""Real-contract tests for Stage 2.5 NVlabs/flip perceptual diff gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from localpilot.runtime.aesthetic import build_aesthetic_pack
from localpilot.runtime.flip_gate import FLIP_GATE_SCHEMA, run_flip_gate


def _make_mars_frame(path: Path, *, shift_lsb: int = 0, add_magenta_box: bool = False) -> Path:
    rng = np.random.default_rng(42)
    h, w = 96, 160
    y_grad = np.linspace(40, 170, h, dtype=np.float32)[:, None]
    x_grad = np.linspace(0, 25, w, dtype=np.float32)[None, :]
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    img = np.zeros((h, w, 3), dtype=np.int16)
    img[:, :, 0] = np.clip(y_grad + x_grad + 20, 0, 255).astype(np.int16)
    img[:, :, 1] = np.clip(y_grad * 0.58 + 10, 0, 255).astype(np.int16)
    img[:, :, 2] = np.clip(y_grad * 0.36 + 8, 0, 255).astype(np.int16)
    img = np.clip(img + noise + shift_lsb, 0, 255).astype(np.uint8)
    if add_magenta_box:
        img[20:76, 40:120, :] = np.array([255, 0, 255], dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(path, format="PNG")
    return path


def test_flip_gate_identical_skips_opus(tmp_path: Path) -> None:
    ref = _make_mars_frame(tmp_path / "ref.png")
    tst = _make_mars_frame(tmp_path / "tst.png")
    res = run_flip_gate(ref, tst, out_dir=tmp_path / "out")
    assert res["schema"] == FLIP_GATE_SCHEMA
    assert res["pairCount"] == 1
    assert res["maxMeanFLIPError"] == 0.0
    assert res["skipAestheticCritique"] is True
    assert res["decision"] == "skip_opus_critique"
    assert Path(res["reportPath"]).is_file()


def test_flip_gate_micro_jitter_still_skips_opus(tmp_path: Path) -> None:
    ref = _make_mars_frame(tmp_path / "ref.png", shift_lsb=0)
    tst = _make_mars_frame(tmp_path / "tst.png", shift_lsb=1)
    res = run_flip_gate(ref, tst, out_dir=tmp_path / "out")
    assert res["maxMeanFLIPError"] < 0.05
    assert res["skipAestheticCritique"] is True
    assert res["decision"] == "skip_opus_critique"


def test_flip_gate_visible_regression_triggers_review_and_heatmap(tmp_path: Path) -> None:
    ref = _make_mars_frame(tmp_path / "ref.png", add_magenta_box=False)
    tst = _make_mars_frame(tmp_path / "tst.png", add_magenta_box=True)
    res = run_flip_gate(ref, tst, out_dir=tmp_path / "out")
    assert res["maxMeanFLIPError"] >= 0.18
    assert res["skipAestheticCritique"] is False
    assert res["decision"] == "visual_regression_alert"
    hm = Path(res["pairs"][0]["heatmapPath"])
    assert hm.is_file() and hm.stat().st_size > 100
    with Image.open(hm) as im:
        assert im.mode == "RGB"
        assert im.size == (160, 96)


def test_flip_gate_real_aesthetic_pack_slot_pairing_survives_index_shift(tmp_path: Path) -> None:
    """End-to-end test using real build_aesthetic_pack() where candidate adds an asset frame shifting indices."""
    play_ref = tmp_path / "play_ref"
    play_tst = tmp_path / "play_tst"
    _make_mars_frame(play_ref / "step_001_look.png")
    _make_mars_frame(play_tst / "step_001_look.png")
    extra_asset = _make_mars_frame(tmp_path / "rover_2x2.png")

    pack_ref = build_aesthetic_pack(play_ref, dest_dir=tmp_path / "pack_ref")
    pack_tst = build_aesthetic_pack(play_tst, dest_dir=tmp_path / "pack_tst", asset_frames=[str(extra_asset)])

    # In pack_ref, opening frame is 01_...; in pack_tst, asset_2x2 is 01_... and opening frame shifted to 02_...!
    res = run_flip_gate(pack_ref["destDir"], pack_tst["destDir"], out_dir=tmp_path / "out_pack")
    assert res["mode"] == "aesthetic_pack"
    assert res["pairCount"] == 1  # Paired cleanly by (layer, slot) despite filename index shift!
    assert len(res["unmatchedTestFrames"]) == 1  # The new asset_2x2 frame
    assert res["skipAestheticCritique"] is False
    assert res["decision"] == "run_opus_critique"


def test_flip_gate_missing_ref_frames_prevents_false_skip(tmp_path: Path) -> None:
    """If a crashed run produces only 1 of 2 baseline frames, missingRefFrames MUST block skipAestheticCritique."""
    ref_dir = tmp_path / "ref_dir"
    tst_dir = tmp_path / "tst_dir"
    _make_mars_frame(ref_dir / "01_noon.png")
    _make_mars_frame(ref_dir / "02_night.png")
    _make_mars_frame(tst_dir / "01_noon.png")

    res = run_flip_gate(ref_dir, tst_dir, out_dir=tmp_path / "out_missing")
    assert res["pairCount"] == 1
    assert res["missingRefFrames"] == ["02_night.png"]
    assert res["skipAestheticCritique"] is False
    assert res["decision"] == "run_opus_critique"


def test_flip_gate_invalid_parameters_raise_value_error(tmp_path: Path) -> None:
    ref = _make_mars_frame(tmp_path / "ref.png")
    tst = _make_mars_frame(tmp_path / "tst.png")
    with pytest.raises(ValueError):
        run_flip_gate(ref, tst, ppd=0.0)
    with pytest.raises(ValueError):
        run_flip_gate(ref, tst, skip_threshold=0.25, fail_threshold=0.10)
