"""Zero-focus standalone Release build & Player.log hygiene verification (`release-smoke`)."""

from __future__ import annotations

import json
import os
import plistlib
import re
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

_STRIPPED_SHADER_RE = re.compile(
    r"(?:Hidden/[^\s'\"]+|Shader\s+['\"][^'\"]+['\"]\s+(?:not found|not supported|stripped)|"
    r"did not find shader|shader.+stripped)",
    re.IGNORECASE,
)
_EXCEPTION_RE = re.compile(
    r"(?:NullReferenceException|MissingReferenceException|ArgumentException|InvalidOperationException|"
    r"JsonSerializationException|KeyNotFoundException|IndexOutOfRangeException|"
    r"UnauthorizedAccessException|[A-Za-z0-9_.]+Exception:)"
)
_MISSING_GLYPH_RE = re.compile(
    r"(?:not found in font|missing glyph|character with Unicode value .* was not found)",
    re.IGNORECASE,
)
_CONFIG_HASH_RE = re.compile(r"ConfigHash", re.IGNORECASE)


def inspect_release_bundle(app_path: Path | str) -> dict[str, Any]:
    """Inspect a macOS .app Release bundle without executing it (checks executable + no Bridge DLL leak)."""
    ap = Path(app_path).expanduser().resolve()
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not ap.exists():
        blockers.append(
            {
                "category": "bridge_fault",
                "severity": "blocker",
                "signature": "release:app_not_found",
                "summary": f"Release bundle not found: {ap}",
            }
        )
        return {
            "ok": False,
            "appPath": str(ap),
            "executablePath": "",
            "bridgeDllLeaked": False,
            "leakedPaths": [],
            "blockers": blockers,
            "warnings": warnings,
        }

    exe_path = ""
    macos_dir = ap / "Contents" / "MacOS"
    plist_path = ap / "Contents" / "Info.plist"
    if plist_path.is_file():
        try:
            with plist_path.open("rb") as fh:
                plist = plistlib.load(fh)
            bundle_exe = str(plist.get("CFBundleExecutable") or "").strip()
            if bundle_exe and (macos_dir / bundle_exe).is_file():
                exe_path = str((macos_dir / bundle_exe).resolve())
        except Exception:
            pass

    if not exe_path and macos_dir.is_dir():
        stem_cand = macos_dir / ap.stem
        if stem_cand.is_file():
            exe_path = str(stem_cand.resolve())
        else:
            for item in sorted(macos_dir.iterdir()):
                if item.is_file() and os.access(item, os.X_OK):
                    exe_path = str(item.resolve())
                    break

    if not exe_path:
        blockers.append(
            {
                "category": "bridge_fault",
                "severity": "blocker",
                "signature": "release:executable_missing",
                "summary": f"No runnable executable found inside {macos_dir}",
            }
        )

    leaked: list[str] = []
    managed_dir = ap / "Contents" / "Resources" / "Data" / "Managed"
    scan_root = managed_dir if managed_dir.is_dir() else ap
    for cand in scan_root.rglob("LocalPilot.Bridge*"):
        leaked.append(str(cand))

    if leaked:
        blockers.append(
            {
                "category": "script_error",
                "severity": "blocker",
                "signature": "release:bridge_dll_leaked",
                "summary": f"Pure Release bundle leaked LocalPilot.Bridge artifact(s): {', '.join(Path(x).name for x in leaked[:3])}",
            }
        )

    return {
        "ok": len(blockers) == 0,
        "appPath": str(ap),
        "executablePath": exe_path,
        "bridgeDllLeaked": bool(leaked),
        "leakedPaths": leaked,
        "blockers": blockers,
        "warnings": warnings,
    }


def analyze_player_log(
    log_text: str,
    *,
    rules: dict[str, Any] | None = None,
    glyph_spam_threshold: int = 5,
) -> dict[str, Any]:
    """Scan Unity Player.log text for stripped shaders, unhandled exceptions, font glyph spam, and hash fallbacks."""
    lines = (log_text or "").splitlines()
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    stripped_samples: list[str] = []
    exception_samples: list[str] = []
    missing_glyph_lines: list[str] = []
    config_hash_lines: list[str] = []

    rel_cfg = (rules or {}).get("releaseSmoke") if isinstance(rules, dict) else {}
    threshold = int((rel_cfg or {}).get("glyphSpamThreshold") or glyph_spam_threshold)

    custom_patterns: list[tuple[str, re.Pattern[str], str]] = []
    for idx, pat_item in enumerate((rel_cfg or {}).get("logPatterns") or []):
        if not isinstance(pat_item, dict) or not pat_item.get("pattern"):
            continue
        try:
            custom_patterns.append(
                (
                    str(pat_item.get("id") or f"custom_{idx + 1}"),
                    re.compile(str(pat_item["pattern"])),
                    str(pat_item.get("severity") or "warning").lower(),
                )
            )
        except re.error:
            continue

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if _STRIPPED_SHADER_RE.search(line):
            stripped_samples.append(line[:160])
        elif _EXCEPTION_RE.search(line):
            exception_samples.append(line[:160])
        elif _MISSING_GLYPH_RE.search(line):
            missing_glyph_lines.append(line[:160])
        elif _CONFIG_HASH_RE.search(line):
            config_hash_lines.append(line[:160])

        for rid, pat, sev in custom_patterns:
            if pat.search(line):
                sig = f"release:custom_log:{rid}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    target = blockers if sev == "blocker" else warnings
                    target.append(
                        {
                            "category": "script_error",
                            "severity": sev,
                            "signature": sig,
                            "summary": f"Matched Release log rule '{rid}': {line[:140]}",
                        }
                    )

    for idx, sample in enumerate(stripped_samples[:4], start=1):
        sig = f"release:stripped_shader_error:{idx}"
        blockers.append(
            {
                "category": "visual_ui",
                "severity": "blocker",
                "signature": sig,
                "summary": f"Release Player.log stripped/missing shader ({len(stripped_samples)} total): {sample}",
            }
        )

    for idx, sample in enumerate(exception_samples[:4], start=1):
        sig = f"release:unhandled_exception:{idx}"
        blockers.append(
            {
                "category": "script_error",
                "severity": "blocker",
                "signature": sig,
                "summary": f"Release Player.log exception ({len(exception_samples)} total): {sample}",
            }
        )

    if len(missing_glyph_lines) >= max(1, threshold):
        warnings.append(
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": "release:font_glyph_spam",
                "summary": (
                    f"Missing font glyph warning repeated {len(missing_glyph_lines)} time(s) "
                    f"(sample: {missing_glyph_lines[0][:100]})"
                ),
            }
        )

    if config_hash_lines:
        warnings.append(
            {
                "category": "script_error",
                "severity": "warning",
                "signature": "release:config_hash_fallback",
                "summary": (
                    f"ConfigHash fallback logged {len(config_hash_lines)} time(s) "
                    f"(sample: {config_hash_lines[0][:100]})"
                ),
            }
        )

    passed = len(blockers) == 0
    return {
        "passed": passed,
        "blockerCount": len(blockers),
        "warningCount": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
        "counts": {
            "lines": len(lines),
            "strippedShaders": len(stripped_samples),
            "exceptions": len(exception_samples),
            "missingGlyphs": len(missing_glyph_lines),
            "configHashWarnings": len(config_hash_lines),
        },
        "samples": {
            "strippedShaders": stripped_samples[:8],
            "exceptions": exception_samples[:8],
            "missingGlyphs": missing_glyph_lines[:5],
            "configHashWarnings": config_hash_lines[:5],
        },
    }


def _stat_mtime_ns(p: Path) -> int | None:
    try:
        return p.stat().st_mtime_ns
    except OSError:
        return None


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    if port <= 0:
        return False
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def _probe_sidecar_health(port: int) -> dict[str, Any] | None:
    if port <= 0:
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.8) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"raw": raw}
    except Exception:
        return None


def run_release_smoke(
    app_path: Path | str | None = None,
    *,
    data_root: Path | str | None = None,
    allowed_root: Path | str | None = None,
    log_path: Path | str | None = None,
    inspect_log_only: Path | str | None = None,
    sidecar_port: int | None = None,
    guard_paths: Sequence[Path | str] = (),
    wait_sec: float = 8.0,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run zero-focus Release bundle + clean Finder-env launch + Player.log + sidecar lifecycle audit."""
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    bundle_info: dict[str, Any] = {}
    if app_path:
        bundle_info = inspect_release_bundle(app_path)
        blockers.extend(bundle_info.get("blockers") or [])
        warnings.extend(bundle_info.get("warnings") or [])

    if inspect_log_only:
        lp = Path(inspect_log_only).expanduser().resolve()
        if not lp.is_file():
            blockers.append(
                {
                    "category": "script_error",
                    "severity": "blocker",
                    "signature": "release:log_not_found",
                    "summary": f"Release Player.log not found: {lp}",
                }
            )
            log_audit = {"passed": False, "blockers": [], "warnings": [], "counts": {}}
        else:
            log_audit = analyze_player_log(lp.read_text(encoding="utf-8", errors="replace"), rules=rules)
            blockers.extend(log_audit.get("blockers") or [])
            warnings.extend(log_audit.get("warnings") or [])
        passed = len(blockers) == 0
        return {
            "ok": passed,
            "passed": passed,
            "mode": "offline_log_audit",
            "bundle": bundle_info,
            "logPath": str(lp),
            "logAudit": log_audit,
            "blockerCount": len(blockers),
            "warningCount": len(warnings),
            "blockers": blockers,
            "warnings": warnings,
        }

    if not bundle_info or not bundle_info.get("executablePath"):
        passed = False
        return {
            "ok": False,
            "passed": False,
            "mode": "live_release_smoke",
            "bundle": bundle_info,
            "blockerCount": len(blockers),
            "warningCount": len(warnings),
            "blockers": blockers,
            "warnings": warnings,
        }

    guard_before: dict[str, int | None] = {}
    for raw_gp in guard_paths:
        gp = Path(raw_gp).expanduser()
        guard_before[str(gp)] = _stat_mtime_ns(gp)

    resolved_port = int(sidecar_port or 0)
    if resolved_port > 0 and _is_port_open(resolved_port):
        blockers.append(
            {
                "category": "bridge_fault",
                "severity": "blocker",
                "signature": "release:sidecar_port_dirty_before_launch",
                "summary": f"Sidecar port 127.0.0.1:{resolved_port} is already open before launching Release app",
            }
        )

    default_log = Path.home() / "Library" / "Logs" / "Yudian" / "Yudian" / "Player.log"
    resolved_log = Path(log_path).expanduser().resolve() if log_path else default_log
    log_offset = resolved_log.stat().st_size if resolved_log.is_file() else 0

    env: dict[str, str] = {
        "HOME": os.environ.get("HOME", ""),
        "USER": os.environ.get("USER", ""),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
    }
    if data_root:
        droot = Path(data_root).expanduser().resolve()
        droot.mkdir(parents=True, exist_ok=True)
        env["YUDIAN_PLAYER_DATA_ROOT"] = str(droot)
        env["CLAUDE_JOB_DIR"] = str(droot.parent)
    if allowed_root:
        aroot = Path(allowed_root).expanduser().resolve()
        aroot.mkdir(parents=True, exist_ok=True)
        env["YUDIAN_PLAYER_ALLOWED_ROOT"] = str(aroot)

    exe = str(bundle_info["executablePath"])
    proc = subprocess.Popen(
        [exe],
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    sidecar_health: dict[str, Any] | None = None
    deadline = time.monotonic() + max(1.0, float(wait_sec))
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            blockers.append(
                {
                    "category": "script_error",
                    "severity": "blocker",
                    "signature": "release:premature_exit",
                    "summary": f"Release app exited prematurely with code {proc.returncode}",
                }
            )
            break
        if resolved_port > 0 and sidecar_health is None:
            sidecar_health = _probe_sidecar_health(resolved_port)
        time.sleep(0.35)

    if resolved_port > 0:
        if sidecar_health is None:
            sidecar_health = _probe_sidecar_health(resolved_port)
        if sidecar_health is None:
            blockers.append(
                {
                    "category": "bridge_fault",
                    "severity": "blocker",
                    "signature": "release:sidecar_not_self_spawned",
                    "summary": f"Release app did not self-spawn bundled sidecar on 127.0.0.1:{resolved_port} within {wait_sec}s",
                }
            )
        else:
            parent_pid = sidecar_health.get("parent_pid")
            if parent_pid is not None and int(parent_pid) != proc.pid:
                blockers.append(
                    {
                        "category": "bridge_fault",
                        "severity": "blocker",
                        "signature": "release:sidecar_wrong_parent_pid",
                        "summary": f"Sidecar parent_pid={parent_pid} does not match launched app pid={proc.pid}",
                    }
                )

    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=2.0)

    port_closed_after = True
    if resolved_port > 0:
        port_deadline = time.monotonic() + 5.0
        while time.monotonic() < port_deadline and _is_port_open(resolved_port):
            time.sleep(0.25)
        if _is_port_open(resolved_port):
            port_closed_after = False
            blockers.append(
                {
                    "category": "bridge_fault",
                    "severity": "blocker",
                    "signature": "release:sidecar_orphan_after_quit",
                    "summary": f"Bundled sidecar kept port 127.0.0.1:{resolved_port} open >5s after Release app quit",
                }
            )

    new_log_text = ""
    if resolved_log.is_file():
        raw_bytes = resolved_log.read_bytes()
        sliced = raw_bytes[log_offset:] if len(raw_bytes) >= log_offset else raw_bytes
        new_log_text = sliced.decode("utf-8", errors="replace")

    log_audit = analyze_player_log(new_log_text, rules=rules)
    blockers.extend(log_audit.get("blockers") or [])
    warnings.extend(log_audit.get("warnings") or [])

    guard_ok = True
    for gp_str, before_ns in guard_before.items():
        after_ns = _stat_mtime_ns(Path(gp_str))
        if after_ns != before_ns:
            guard_ok = False
            blockers.append(
                {
                    "category": "script_error",
                    "severity": "blocker",
                    "signature": f"release:guarded_path_mutated:{Path(gp_str).name}",
                    "summary": f"Guarded formal save/path mtime changed during isolated Release smoke: {gp_str}",
                }
            )

    passed = len(blockers) == 0
    return {
        "ok": passed,
        "passed": passed,
        "mode": "live_release_smoke",
        "pid": proc.pid,
        "bundle": bundle_info,
        "sidecarPort": resolved_port or None,
        "sidecarHealth": sidecar_health,
        "portClosedAfterQuit": port_closed_after,
        "guardPathsIntact": guard_ok,
        "logPath": str(resolved_log),
        "logAudit": log_audit,
        "blockerCount": len(blockers),
        "warningCount": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
    }
