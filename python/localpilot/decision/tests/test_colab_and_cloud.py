"""Unit tests for ColabTunnelManager (--auth=oauth2, L4->T4 fallback, deadman watchdog) and GeminiCloudDecisionEngine."""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from localpilot.decision.cloud_gemini import (
    DecisionSafetyBlockedError,
    GeminiCloudDecisionEngine,
    _build_gemini_input,
    estimate_decision_cost_usd,
)
from localpilot.decision.colab_tunnel import (
    COLAB_FALLBACK_MODEL_T4,
    REMOTE_INIT_SCRIPT_TEMPLATE,
    ColabQuotaError,
    ColabTunnelManager,
)


def test_colab_passes_auth_oauth2_before_subcommand_and_falls_back_l4_to_t4() -> None:
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], *, stdin_text: str | None = None, timeout: float = 60.0) -> tuple[int, str, str]:
        calls.append(cmd)
        # Verify `--auth=oauth2` is ALWAYS right after binary (before subcommand).
        assert cmd[1] == "--auth=oauth2", f"Missing --auth=oauth2 before subcommand: {cmd}"
        sub = cmd[2]
        if sub == "new":
            if "L4" in cmd:
                return 1, "", "HTTP 400: GPU quota exceeded for L4"
            if "T4" in cmd:
                return 0, "Session lp-test created on T4", ""
        if sub == "install":
            return 0, "installed", ""
        if sub == "exec":
            if "-f" in cmd:
                return 0, '__LP_INIT_OK__{"ok": true, "gpu": "Tesla T4", "vramTotalMb": 15360, "vramLoadedMb": 5200}\n', ""
            return 0, '__LP_RESP__{"model": "fastino/GLiDE-9B", "latency_ms": 42.5, "answers": {"pick": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}, "confidence": 0.8}}}\n', ""
        if sub == "stop":
            return 0, "stopped", ""
        return 0, "", ""

    mgr = ColabTunnelManager(
        model_id="perplexity-ai/pplx-decider-v1.3",
        session_name="lp-test",
        colab_bin=shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab"),
        runner=fake_runner,
    )
    with mgr:
        assert mgr.allocated_gpu == "T4"
        # 27B automatically falls back to 9B on 16GB T4
        assert mgr.model_id == COLAB_FALLBACK_MODEL_T4
        assert mgr.warmup_stage() == "ready"
        resp = mgr.decide({
            "session_id": "s1",
            "state": "test",
            "questions": {"pick": {"type": "choice", "instructions": "pick", "criteria": {"a": "A", "b": "B"}}},
        })
        assert resp["answers"]["pick"]["choice"] == "a"

    assert mgr.warmup_stage() == "idle"
    assert any(c[2] == "stop" and "lp-test" in c for c in calls)


def test_colab_raises_quota_error_when_both_l4_and_t4_fail() -> None:
    def failing_runner(cmd: list[str], *, stdin_text: str | None = None, timeout: float = 60.0) -> tuple[int, str, str]:
        assert cmd[1] == "--auth=oauth2"
        if cmd[2] == "new":
            return 1, "", "400 quota unavailable"
        return 0, "", ""

    mgr = ColabTunnelManager(
        session_name="lp-fail",
        colab_bin=shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab"),
        runner=failing_runner,
    )
    with pytest.raises(ColabQuotaError):
        mgr.start()
    assert mgr.warmup_stage() == "idle"


def test_colab_rejects_unsafe_session_name() -> None:
    with pytest.raises(ValueError):
        ColabTunnelManager(session_name="--evil-flag")
    with pytest.raises(ValueError):
        ColabTunnelManager(session_name="../escape")


def test_colab_remote_script_contains_15min_watchdog() -> None:
    rendered = REMOTE_INIT_SCRIPT_TEMPLATE.format(watchdog_sec=900, model_id="fastino/GLiDE-9B")
    assert "_LP_WATCHDOG_SEC = 900" in rendered
    assert "lp-deadman-15m" in rendered
    assert "self-shutting down" in rendered


def test_cloud_gemini_normalization_and_images() -> None:
    class _FakeResp:
        def model_dump(self) -> dict[str, Any]:
            return {
                "answers": {
                    "pick": {
                        "type": "choice",
                        "choice": "opt_a",
                        "probabilities": {"opt_a": 0.92, "opt_b": 0.08},
                        "confidence": 0.84,
                    },
                    "flag": {"type": "noul", "noul": 0.88, "confidence": 0.76},
                }
            }

    captured: dict[str, Any] = {}

    class _FakeDecisions:
        def create(self, **kwargs: Any) -> _FakeResp:
            captured.update(kwargs)
            return _FakeResp()

    class _FakeClient:
        decisions = _FakeDecisions()

    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    engine = GeminiCloudDecisionEngine(client=_FakeClient())
    resp = engine.decide({
        "session_id": "s1",
        "static_prefix": {"goal": "Win", "instructions": "Pick best"},
        "state": {"hp": 100},
        "images_b64": [png_b64],
        "questions": {
            "pick": {"type": "choice", "instructions": "Pick", "criteria": {"opt_a": "A", "opt_b": "B"}},
            "flag": {"type": "noul", "instructions": "Flag?"},
        },
    })
    assert captured["model"] == "gemini-decision-1"
    assert isinstance(captured["input"], list)
    assert captured["input"][1]["mime_type"] == "image/png"
    assert resp["tier"] == "cloud"
    assert resp["answers"]["pick"]["choice"] == "opt_a"
    assert resp["answers"]["flag"]["noul"] == 0.88


def test_cloud_gemini_multimodal_five_modalities_resolution_and_usage(tmp_path: Path) -> None:
    img_p = tmp_path / "frame.png"
    vid_p = tmp_path / "clip.mp4"
    aud_p = tmp_path / "voice.wav"
    pdf_p = tmp_path / "doc.pdf"
    img_p.write_bytes(b"\x89PNG\r\n\x1a\nfakeimg")
    vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42fakevid")
    aud_p.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    pdf_p.write_bytes(b"%PDF-1.4\n%%EOF\n")

    captured: dict[str, Any] = {}

    class _FakeResp:
        def model_dump(self) -> dict[str, Any]:
            return {
                "answers": {"ok": {"type": "noul", "noul": 0.95, "confidence": 0.95}},
                "usage": {"total_input_tokens": 20000, "total_output_tokens": 0},
            }

    class _FakeDecisions:
        def create(self, **kwargs: Any) -> _FakeResp:
            captured.update(kwargs)
            return _FakeResp()

    class _FakeClient:
        decisions = _FakeDecisions()

    engine = GeminiCloudDecisionEngine(client=_FakeClient())
    resp = engine.decide_multimodal(
        input_blocks=[
            {"type": "text", "text": "Inspect all modalities."},
            {"type": "image", "path": str(img_p), "resolution": "ultra_high"},
            {"type": "video", "path": str(vid_p), "resolution": "medium"},
            {"type": "audio", "path": str(aud_p), "resolution": "high"},
            {"type": "document", "path": str(pdf_p), "resolution": "high"},
        ],
        questions={"ok": {"type": "noul", "instructions": "All good?"}},
    )
    blocks = captured["input"]
    assert len(blocks) == 5
    assert blocks[1]["type"] == "image" and blocks[1]["mime_type"] == "image/png" and blocks[1]["resolution"] == "ultra_high"
    assert blocks[2]["type"] == "video" and blocks[2]["mime_type"] == "video/mp4" and blocks[2]["resolution"] == "medium"
    assert blocks[3]["type"] == "audio" and blocks[3]["mime_type"] == "audio/wav" and "resolution" not in blocks[3]
    assert blocks[4]["type"] == "document" and blocks[4]["mime_type"] == "application/pdf" and "resolution" not in blocks[4]
    assert resp["usage"]["total_input_tokens"] == 20000
    assert resp["estimated_cost_usd"] == pytest.approx(0.002)
    assert estimate_decision_cost_usd({"total_input_tokens": 1_000_000}) == pytest.approx(0.10)

    # ultra_high is rejected on video blocks
    with pytest.raises(ValueError, match="ultra_high"):
        engine.decide_multimodal(
            input_blocks=[{"type": "video", "path": str(vid_p), "resolution": "ultra_high"}],
            questions={"ok": {"type": "noul", "instructions": "Ok?"}},
        )


def test_cloud_gemini_files_api_upload_polling_cleanup_and_safety_error(tmp_path: Path) -> None:
    vid_p = tmp_path / "big.mp4"
    vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42fakevid")

    poll_calls = {"n": 0}
    deleted: list[str] = []
    captured: dict[str, Any] = {}

    class _FakeFile:
        def __init__(self, name: str, uri: str, state: str) -> None:
            self.name = name
            self.uri = uri
            self.state = state

    class _FakeFiles:
        def upload(self, *, file: str, config: dict[str, Any]) -> _FakeFile:
            assert config["mime_type"] == "video/mp4"
            return _FakeFile("files/tmp123", "https://generativelanguage.googleapis.com/v1beta/files/tmp123", "PROCESSING")

        def get(self, *, name: str) -> _FakeFile:
            poll_calls["n"] += 1
            return _FakeFile(name, "https://generativelanguage.googleapis.com/v1beta/files/tmp123", "ACTIVE")

        def delete(self, *, name: str) -> None:
            deleted.append(name)

    class _FakeResp:
        def model_dump(self) -> dict[str, Any]:
            return {"answers": {"ok": {"type": "noul", "noul": 0.9, "confidence": 0.9}}, "usage": {"total_input_tokens": 500}}

    class _FakeDecisions:
        def __init__(self, fail_safety: bool = False) -> None:
            self.fail_safety = fail_safety

        def create(self, **kwargs: Any) -> _FakeResp:
            captured.update(kwargs)
            if self.fail_safety:
                raise RuntimeError("400 Bad Request: image_safety content blocked")
            return _FakeResp()

    class _FakeClient:
        files = _FakeFiles()
        decisions = _FakeDecisions(fail_safety=False)

    engine = GeminiCloudDecisionEngine(client=_FakeClient())
    resp = engine.decide_multimodal(
        input_blocks=[{"type": "video", "path": str(vid_p), "resolution": "low", "use_files_api": True}],
        questions={"ok": {"type": "noul", "instructions": "Valid?"}},
    )
    assert poll_calls["n"] == 1
    assert captured["input"][0]["uri"].endswith("/files/tmp123")
    assert deleted == ["files/tmp123"]
    assert resp["answers"]["ok"]["noul"] == 0.9

    # Safety block raises DecisionSafetyBlockedError and still cleans up uploaded file
    deleted.clear()
    _FakeClient.decisions = _FakeDecisions(fail_safety=True)
    with pytest.raises(DecisionSafetyBlockedError) as exc_info:
        engine.decide_multimodal(
            input_blocks=[{"type": "video", "path": str(vid_p), "resolution": "low", "use_files_api": True}],
            questions={"ok": {"type": "noul", "instructions": "Valid?"}},
        )
    assert exc_info.value.code == "image_safety"
    assert deleted == ["files/tmp123"]
