"""Pytest configuration keeping unit tests deterministic and offline by default."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_cloud_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from making accidental live Gemini API calls unless LOCALPILOT_LIVE_TESTS=1."""
    if os.environ.get("LOCALPILOT_LIVE_TESTS") == "1":
        return
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
