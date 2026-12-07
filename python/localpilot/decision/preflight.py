"""30% developer-machine preflight doctor for SystemOne 3-tier routing.

Evaluates hardware specs (CPU/GPU, total/available RAM), Colab OAuth2 auth status,
and Gemini API key presence against the 30% Rule:
  Local execution of a tier is greenlit ONLY if:
    - estimatedModelRamBytes <= 0.30 * totalRamBytes
    - estimatedModelRamBytes <= 0.50 * availRamBytes
    - estimatedGpuDutyPct <= 30.0  (at 1.2 Hz playtest decision tempo)
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .types import ensure_ssl_certs

GIB = 1024 ** 3

# Default models for the 3 tiers (Frozen Contract B).
TIER_MODELS: dict[str, str] = {
    "best": "baselabs/mammoth-1",
    "balanced": "perplexity-ai/pplx-decider-flash-v1.3",
    "balanced_9b": "fastino/GLiDE-9B",
    "cloud": "gemini-decision-1",
    "utility": "localpilot/utility-v1",
}

# Estimated resident footprint (4-bit quantized weights + KV cache + runtime overhead)
# and estimated GPU duty cycle (%) at 1.2 Hz decision tempo on developer hardware.
TIER_ESTIMATES: dict[str, dict[str, Any]] = {
    "best": {
        "model": "baselabs/mammoth-1",
        "alt_model": "perplexity-ai/pplx-decider-v1.3",
        "params_b": 27.0,
        "estimated_ram_bytes": int(16.5 * GIB),  # ~16.5 GiB 4-bit (~46% of 36 GiB)
        "base_gpu_duty_pct": 38.0,  # at 1.2 Hz on M3 Pro class GPU
        "colab_gpu": "L4",
    },
    "balanced": {
        "model": "perplexity-ai/pplx-decider-flash-v1.3",
        "alt_model": "baselabs/elephant-1",
        "params_b": 4.0,
        "estimated_ram_bytes": int(5.4 * GIB),  # <=5.8 GiB budget covering 4B/9B 4-bit + KV
        "base_gpu_duty_pct": 12.5,  # <15% at 1.2 Hz on M3 Pro
        "colab_gpu": "T4",
    },
    "cloud": {
        "model": "gemini-decision-1",
        "alt_model": None,
        "params_b": 0.0,
        "estimated_ram_bytes": 0,
        "base_gpu_duty_pct": 0.0,
        "colab_gpu": None,
    },
}

DEFAULT_COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")


@dataclass(frozen=True)
class HostSnapshot:
    platform_name: str
    arch: str
    cpu: str
    gpu: str
    is_apple_silicon: bool
    total_ram_bytes: int
    avail_ram_bytes: int
    colab_authenticated: bool
    colab_email: str | None
    colab_error: str | None
    gemini_api_key_present: bool


def _run_cmd(cmd: list[str], timeout: float = 4.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def detect_cpu_gpu() -> tuple[str, str, bool]:
    sys_name = platform.system()
    arch = platform.machine().lower()
    cpu = platform.processor() or arch
    gpu = "Unknown GPU"
    is_apple_silicon = False

    if sys_name == "Darwin":
        rc, out, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if rc == 0 and out:
            cpu = out
        is_apple_silicon = arch in ("arm64", "aarch64") or "Apple" in cpu
        if is_apple_silicon:
            gpu = f"{cpu} Integrated GPU (Metal Unified Memory)"
        else:
            rc2, sp_out, _ = _run_cmd(["system_profiler", "SPDisplaysDataType"], timeout=5.0)
            m = re.search(r"Chipset Model:\s*(.+)", sp_out) if rc2 == 0 else None
            gpu = m.group(1).strip() if m else "macOS GPU"
    elif sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        if shutil.which("nvidia-smi"):
            rc, out, _ = _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
            if rc == 0 and out:
                gpu = out.splitlines()[0].strip()
    return cpu, gpu, is_apple_silicon


def detect_memory_bytes() -> tuple[int, int]:
    """Return (total_ram_bytes, avail_ram_bytes) using native OS utilities."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        total = 0
        rc, out, _ = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if rc == 0 and out.isdigit():
            total = int(out)

        page_size = 16384
        rc_p, out_p, _ = _run_cmd(["sysctl", "-n", "hw.pagesize"])
        if rc_p == 0 and out_p.isdigit():
            page_size = int(out_p)

        avail = 0
        rc_v, vm_out, _ = _run_cmd(["vm_stat"])
        if rc_v == 0 and vm_out:
            pages: dict[str, int] = {}
            for line in vm_out.splitlines():
                m = re.match(r"(.+?):\s+(\d+)\.", line.strip())
                if m:
                    pages[m.group(1).strip().lower()] = int(m.group(2))
            # macOS available memory = free + inactive + speculative + purgeable
            avail_pages = (
                pages.get("pages free", 0)
                + pages.get("pages inactive", 0)
                + pages.get("pages speculative", 0)
                + pages.get("pages purgeable", 0)
            )
            avail = avail_pages * page_size
        if total > 0 and avail <= 0:
            avail = int(total * 0.45)
        if total > 0:
            avail = min(avail, total)
        return total, avail

    if sys_name == "Linux":
        total = 0
        avail = 0
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total = int(line.split()[1]) * 1024
                    elif line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
        except OSError:
            pass
        return total, avail

    return 0, 0


def check_colab_oauth(colab_bin: str | None = None) -> tuple[bool, str | None, str | None]:
    """Run `<colab> --auth=oauth2 whoami` and parse OAuth2 sign-in status."""
    binary = colab_bin or os.environ.get("LOCALPILOT_COLAB_BIN") or DEFAULT_COLAB_BIN
    if not os.path.exists(binary):
        found = shutil.which("colab")
        if found:
            binary = found
        else:
            return False, None, f"colab CLI not found at {binary}"

    rc, out, err = _run_cmd([binary, "--auth=oauth2", "whoami"], timeout=6.0)
    combined = f"{out}\n{err}".strip()
    if rc != 0:
        return False, None, combined or f"colab whoami exited with {rc}"

    email_match = re.search(r"Email:\s*(\S+)", combined)
    email = email_match.group(1).strip() if email_match else None
    if email or "Auth provider: oauth2" in combined:
        return True, email, None
    return False, None, combined or "Colab OAuth2 not signed in"


def check_gemini_api_key() -> bool:
    return bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))


def collect_host_snapshot(colab_bin: str | None = None) -> HostSnapshot:
    ensure_ssl_certs()
    cpu, gpu, is_apple_silicon = detect_cpu_gpu()
    total_ram, avail_ram = detect_memory_bytes()
    colab_ok, colab_email, colab_err = check_colab_oauth(colab_bin=colab_bin)
    gemini_ok = check_gemini_api_key()
    return HostSnapshot(
        platform_name=platform.system(),
        arch=platform.machine(),
        cpu=cpu,
        gpu=gpu,
        is_apple_silicon=is_apple_silicon,
        total_ram_bytes=total_ram,
        avail_ram_bytes=avail_ram,
        colab_authenticated=colab_ok,
        colab_email=colab_email,
        colab_error=colab_err,
        gemini_api_key_present=gemini_ok,
    )


def _estimate_gpu_duty(tier_name: str, snapshot: HostSnapshot) -> float:
    base = float(TIER_ESTIMATES[tier_name]["base_gpu_duty_pct"])
    if tier_name == "cloud":
        return 0.0
    cpu_upper = snapshot.cpu.upper()
    # Scale duty cycle conservatively for non-Pro/Max/Ultra silicon or non-Apple-Silicon hosts.
    if snapshot.is_apple_silicon:
        if "ULTRA" in cpu_upper:
            return round(base * 0.55, 2)
        if "MAX" in cpu_upper:
            return round(base * 0.72, 2)
        if "PRO" in cpu_upper:
            return round(base, 2)
        # Base M1/M2/M3/M4 laptops have fewer GPU cores.
        return round(base * 1.35, 2)
    if "NVIDIA" in snapshot.gpu.upper():
        return round(base * 0.75, 2)
    # CPU-only or unknown integrated GPU exceeds 30% duty easily at 1.2 Hz.
    return round(max(45.0, base * 3.0), 2)


def evaluate_tier(tier_name: str, snapshot: HostSnapshot) -> dict[str, Any]:
    spec = TIER_ESTIMATES[tier_name]
    est_bytes = int(spec["estimated_ram_bytes"])
    total = max(snapshot.total_ram_bytes, 1)
    avail = max(snapshot.avail_ram_bytes, 0)
    est_ram_pct = round((est_bytes / total) * 100.0, 2) if est_bytes > 0 else 0.0
    est_avail_pct = round((est_bytes / avail) * 100.0, 2) if (est_bytes > 0 and avail > 0) else (0.0 if est_bytes == 0 else 100.0)
    est_gpu_duty = _estimate_gpu_duty(tier_name, snapshot)

    if tier_name == "cloud":
        reason = (
            "Cloud API uses 0% local RAM and 0% local GPU."
            if snapshot.gemini_api_key_present
            else "Cloud API uses 0% local RAM, but GOOGLE_API_KEY / GEMINI_API_KEY is not set."
        )
        return {
            "model": spec["model"],
            "recommendedHost": "cloud",
            "localAllowed": False,
            "estimatedLocalRamBytes": 0,
            "estimatedLocalRamPct": 0.0,
            "estimatedGpuDutyPct": 0.0,
            "exceeds30PctRule": False,
            "available": snapshot.gemini_api_key_present,
            "reason": reason,
        }

    # Apply the 30% Rule strictly:
    # 1) estimatedModelRamBytes <= 0.30 * totalRamBytes
    # 2) estimatedModelRamBytes <= 0.50 * availRamBytes
    # 3) estimatedGpuDutyPct <= 30.0 (at 1.2 Hz tempo)
    exceeds_total = est_bytes > 0.30 * snapshot.total_ram_bytes
    exceeds_avail = est_bytes > 0.50 * snapshot.avail_ram_bytes
    exceeds_gpu = est_gpu_duty > 30.0
    exceeds_30_rule = exceeds_total or exceeds_avail or exceeds_gpu

    # For balanced tier on 16GB/24GB laptops, explicitly guard typical Unity+IDE headroom:
    # on <=24GB total RAM, 9B/4B + Unity Editor typically pushes >30% total or >50% avail.
    local_allowed = not exceeds_30_rule
    if tier_name == "balanced" and snapshot.total_ram_bytes <= int(24.5 * GIB) and exceeds_avail:
        local_allowed = False

    reasons: list[str] = []
    if exceeds_total:
        reasons.append(
            f"requires {est_bytes / GIB:.1f} GB ({est_ram_pct:.1f}% of {snapshot.total_ram_bytes / GIB:.0f} GB total RAM > 30% cap)"
        )
    if exceeds_avail:
        reasons.append(
            f"requires {est_bytes / GIB:.1f} GB ({est_avail_pct:.1f}% of {snapshot.avail_ram_bytes / GIB:.1f} GB available RAM > 50% cap)"
        )
    if exceeds_gpu:
        reasons.append(f"estimated GPU duty {est_gpu_duty:.1f}% > 30% cap at 1.2 Hz")

    if local_allowed:
        recommended_host = "local"
        reason = (
            f"Fits 30% rule locally: {est_bytes / GIB:.1f} GB ({est_ram_pct:.1f}% of "
            f"{snapshot.total_ram_bytes / GIB:.0f} GB RAM <= 30%), "
            f"{est_avail_pct:.1f}% of available RAM (<= 50%), GPU duty ~{est_gpu_duty:.1f}% (<= 30%)."
        )
    else:
        if snapshot.colab_authenticated:
            recommended_host = "colab"
            reason = f"Blocked locally ({'; '.join(reasons)}); recommended on Colab GPU ({spec['colab_gpu']})."
        elif snapshot.gemini_api_key_present:
            recommended_host = "colab"
            reason = (
                f"Blocked locally ({'; '.join(reasons)}); recommended on Colab GPU "
                "(sign in via `colab --auth=oauth2 whoami`) or fallback to Cloud API."
            )
        else:
            recommended_host = "colab"
            reason = f"Blocked locally ({'; '.join(reasons)}); recommended on Colab GPU."

    return {
        "model": spec["model"],
        "altModel": spec["alt_model"],
        "recommendedHost": recommended_host,
        "localAllowed": local_allowed,
        "estimatedLocalRamBytes": est_bytes,
        "estimatedLocalRamPct": est_ram_pct,
        "estimatedGpuDutyPct": est_gpu_duty,
        "exceeds30PctRule": exceeds_30_rule,
        "available": local_allowed or snapshot.colab_authenticated,
        "reason": reason,
    }


def evaluate_preflight(snapshot: HostSnapshot) -> dict[str, Any]:
    """Pure evaluation function (easy to unit-test with synthetic hardware snapshots)."""
    tiers = {
        "best": evaluate_tier("best", snapshot),
        "balanced": evaluate_tier("balanced", snapshot),
        "cloud": evaluate_tier("cloud", snapshot),
    }

    # Pick overall default recommendation (prefer zero-local-overhead cloud gemini-decision-1 when API key is configured).
    if snapshot.gemini_api_key_present:
        default_tier = "cloud"
    elif tiers["balanced"]["localAllowed"]:
        default_tier = "balanced"
    elif snapshot.colab_authenticated:
        default_tier = "best"
    else:
        default_tier = "utility"

    machine_info = {
        "platform": snapshot.platform_name,
        "arch": snapshot.arch,
        "cpu": snapshot.cpu,
        "gpu": snapshot.gpu,
        "isAppleSilicon": snapshot.is_apple_silicon,
        "totalRamBytes": snapshot.total_ram_bytes,
        "availRamBytes": snapshot.avail_ram_bytes,
        "totalRamGb": round(snapshot.total_ram_bytes / GIB, 2),
        "availRamGb": round(snapshot.avail_ram_bytes / GIB, 2),
        "ramBudget30PctBytes": int(snapshot.total_ram_bytes * 0.30),
        "availBudget50PctBytes": int(snapshot.avail_ram_bytes * 0.50),
    }

    return {
        "ok": True,
        "checkedAt": round(time.time(), 3),
        "totalRamBytes": snapshot.total_ram_bytes,
        "availRamBytes": snapshot.avail_ram_bytes,
        "machine": machine_info,
        "hardware": machine_info,
        "colab": {
            "available": snapshot.colab_authenticated or (snapshot.colab_error is not None and "not found" not in snapshot.colab_error.lower()),
            "authenticated": snapshot.colab_authenticated,
            "email": snapshot.colab_email,
            "error": snapshot.colab_error,
        },
        "cloud": {
            "apiKeyPresent": snapshot.gemini_api_key_present,
        },
        "auth": {
            "colabOAuth": snapshot.colab_authenticated,
            "colabEmail": snapshot.colab_email,
            "colabError": snapshot.colab_error,
            "geminiApiKey": snapshot.gemini_api_key_present,
        },
        "rules": {
            "maxTotalRamPct": 30.0,
            "maxAvailRamPct": 50.0,
            "maxGpuDutyPct": 30.0,
            "referenceTempoHz": 1.2,
        },
        "recommendedTier": default_tier,
        "tiers": tiers,
    }


def run_preflight(colab_bin: str | None = None) -> dict[str, Any]:
    """Inspect live developer machine and return Contract B GET /v1/preflight JSON."""
    snapshot = collect_host_snapshot(colab_bin=colab_bin)
    return evaluate_preflight(snapshot)
