"""Unit tests for 30% developer-machine preflight doctor (Contract B)."""

from __future__ import annotations

from localpilot.decision.preflight import GIB, HostSnapshot, evaluate_preflight, run_preflight


def _snap(
    *,
    total_gb: float,
    avail_gb: float,
    cpu: str = "Apple M3 Pro",
    is_apple: bool = True,
    colab_ok: bool = True,
    gemini_ok: bool = True,
) -> HostSnapshot:
    return HostSnapshot(
        platform_name="Darwin",
        arch="arm64",
        cpu=cpu,
        gpu=f"{cpu} Integrated GPU",
        is_apple_silicon=is_apple,
        total_ram_bytes=int(total_gb * GIB),
        avail_ram_bytes=int(avail_gb * GIB),
        colab_authenticated=colab_ok,
        colab_email="dev@example.com" if colab_ok else None,
        colab_error=None if colab_ok else "not signed in",
        gemini_api_key_present=gemini_ok,
    )


def test_preflight_36gb_m3_pro() -> None:
    pf = evaluate_preflight(_snap(total_gb=36, avail_gb=18, gemini_ok=True))
    assert pf["ok"] is True
    assert pf["recommendedTier"] == "cloud"

    # Without Gemini API key, 36GB M3 Pro falls back to local balanced tier
    pf_no_key = evaluate_preflight(_snap(total_gb=36, avail_gb=18, gemini_ok=False))
    assert pf_no_key["recommendedTier"] == "balanced"

    best = pf["tiers"]["best"]
    assert best["localAllowed"] is False
    assert best["exceeds30PctRule"] is True
    assert best["recommendedHost"] == "colab"
    assert best["estimatedLocalRamPct"] > 40.0

    bal = pf["tiers"]["balanced"]
    assert bal["localAllowed"] is True
    assert bal["exceeds30PctRule"] is False
    assert bal["recommendedHost"] == "local"
    assert bal["estimatedLocalRamPct"] <= 16.0
    assert bal["estimatedGpuDutyPct"] < 15.0

    cloud = pf["tiers"]["cloud"]
    assert cloud["recommendedHost"] == "cloud"
    assert cloud["estimatedLocalRamBytes"] == 0
    assert cloud["estimatedLocalRamPct"] == 0.0
    assert cloud["exceeds30PctRule"] is False


def test_preflight_16gb_and_24gb_laptops_recommend_colab_for_balanced() -> None:
    pf16 = evaluate_preflight(_snap(total_gb=16, avail_gb=8, cpu="Apple M3"))
    assert pf16["tiers"]["balanced"]["localAllowed"] is False
    assert pf16["tiers"]["balanced"]["exceeds30PctRule"] is True
    assert pf16["tiers"]["balanced"]["recommendedHost"] == "colab"

    # 24GB laptop running Unity Editor (~9GB avail -> 5.4GB > 50% of 9GB avail)
    pf24 = evaluate_preflight(_snap(total_gb=24, avail_gb=9, cpu="Apple M3"))
    assert pf24["tiers"]["balanced"]["localAllowed"] is False
    assert pf24["tiers"]["balanced"]["exceeds30PctRule"] is True
    assert pf24["tiers"]["balanced"]["recommendedHost"] == "colab"


def test_preflight_64gb_workstation_allows_best_locally() -> None:
    pf64 = evaluate_preflight(_snap(total_gb=64, avail_gb=42, cpu="Apple M3 Ultra"))
    best = pf64["tiers"]["best"]
    assert best["localAllowed"] is True
    assert best["exceeds30PctRule"] is False
    assert best["recommendedHost"] == "local"
    assert best["estimatedLocalRamPct"] <= 30.0
    assert best["estimatedGpuDutyPct"] <= 30.0


def test_live_preflight_contract_fields() -> None:
    pf = run_preflight()
    assert pf["ok"] is True
    assert pf["machine"]["totalRamBytes"] > 0
    assert pf["machine"]["availRamBytes"] > 0
    required_tier_fields = {
        "recommendedHost",
        "localAllowed",
        "estimatedLocalRamBytes",
        "estimatedLocalRamPct",
        "estimatedGpuDutyPct",
        "exceeds30PctRule",
        "reason",
    }
    for tier_name in ("best", "balanced", "cloud"):
        assert tier_name in pf["tiers"]
        assert required_tier_fields.issubset(pf["tiers"][tier_name].keys())
