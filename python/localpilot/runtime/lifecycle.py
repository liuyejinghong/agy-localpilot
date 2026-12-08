"""Cross-process cold-restart & save/load lifecycle verification (`play restart-check`)."""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .bridge_client import BridgeClient, BridgeError, discover_bridge_file

DEFAULT_FORBIDDEN_SAVE_TEXTS: tuple[str, ...] = (
    "无法读取",
    "存档损坏",
    "不支持或无法访问",
    "corrupt",
    "failed to load",
    "暂无存档",
)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _is_tcp_open(port: int, host: str = "127.0.0.1") -> bool:
    if port <= 0:
        return False
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def _stop_process(pid: int, *, timeout_sec: float = 10.0) -> bool:
    if pid <= 0 or not _is_pid_alive(pid):
        return True
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return not _is_pid_alive(pid)

    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(0.2)

    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(0.3)
    return not _is_pid_alive(pid)


def _resolve_app_executable(app_path: Path) -> Path:
    macos_dir = app_path / "Contents" / "MacOS"
    if not macos_dir.is_dir():
        raise FileNotFoundError(f"App bundle missing Contents/MacOS: {app_path}")
    stem_exe = macos_dir / app_path.stem
    if stem_exe.is_file():
        return stem_exe
    for cand in sorted(macos_dir.iterdir()):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"No executable found inside {macos_dir}")


def _validate_saved_files(save_dir: Path, save_glob: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    blockers: list[dict[str, Any]] = []
    files_info: list[dict[str, Any]] = []
    if not save_dir.is_dir():
        blockers.append(
            {
                "category": "script_error",
                "severity": "blocker",
                "signature": "restart:save_dir_missing",
                "summary": f"Save directory does not exist before restart: {save_dir}",
            }
        )
        return files_info, blockers

    matched = sorted(p for p in save_dir.glob(save_glob) if p.is_file())
    if not matched:
        blockers.append(
            {
                "category": "script_error",
                "severity": "blocker",
                "signature": "restart:no_save_files",
                "summary": f"No save files matching '{save_glob}' found in {save_dir}",
            }
        )
        return files_info, blockers

    for sf in matched:
        size = sf.stat().st_size
        valid_json = False
        parse_err = ""
        if sf.suffix.lower() == ".json":
            try:
                parsed = json.loads(sf.read_text(encoding="utf-8"))
                valid_json = isinstance(parsed, dict)
            except Exception as exc:
                parse_err = str(exc)
        else:
            valid_json = size > 0
        files_info.append(
            {
                "path": str(sf),
                "name": sf.name,
                "sizeBytes": size,
                "validJson": valid_json,
                **({"error": parse_err} if parse_err else {}),
            }
        )
        if size <= 0 or (sf.suffix.lower() == ".json" and not valid_json):
            blockers.append(
                {
                    "category": "script_error",
                    "severity": "blocker",
                    "signature": f"restart:invalid_save_file:{sf.name}",
                    "summary": f"Save file '{sf.name}' invalid/empty before restart (size={size}): {parse_err or 'invalid root'}",
                }
            )
    return files_info, blockers


def _find_forbidden_in_elements(
    elements: Sequence[dict[str, Any]],
    forbidden_texts: Sequence[str],
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for el in elements:
        if not isinstance(el, dict):
            continue
        if not el.get("visible", True) or not el.get("active", True):
            continue
        text = str(el.get("text") or "").strip()
        if not text:
            continue
        lower = text.lower()
        name = str(el.get("name") or "unknown")
        for tok in forbidden_texts:
            t_clean = str(tok or "").strip()
            if not t_clean:
                continue
            if t_clean.lower() in lower:
                sig = f"restart:forbidden_save_ui:{name}:{t_clean}"
                if sig not in seen:
                    seen.add(sig)
                    hits.append(
                        {
                            "category": "script_error",
                            "severity": "blocker",
                            "signature": sig,
                            "summary": f"Cold-restart UI shows save error token '{t_clean}' in {name}: '{text[:90]}'",
                        }
                    )
    return hits


def run_restart_check(
    *,
    bridge_json_path: Path | str,
    save_dir: Path | str,
    save_glob: str = "*.json",
    relaunch_cmd: Sequence[str] | str | None = None,
    app_path: Path | str | None = None,
    data_root: Path | str | None = None,
    allowed_root: Path | str | None = None,
    bridge_port: int | None = None,
    pid: int | None = None,
    forbidden_texts: Sequence[str] = DEFAULT_FORBIDDEN_SAVE_TEXTS,
    continue_text: str | None = None,
    continue_name: str | None = None,
    wait_ready_sec: float = 20.0,
    shutdown_wait_sec: float = 10.0,
    relaunch_env: dict[str, str] | None = None,
    connect_fn: Callable[[Path], BridgeClient] | None = None,
) -> dict[str, Any]:
    """Stop current Unity session, verify clean shutdown, cold-relaunch with same save root, and verify save loading."""
    bj_path = Path(bridge_json_path).expanduser().resolve()
    sdir = Path(save_dir).expanduser().resolve()
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    save_files, save_blockers = _validate_saved_files(sdir, save_glob)
    blockers.extend(save_blockers)

    old_info: dict[str, Any] = {}
    if bj_path.is_file():
        try:
            old_info = discover_bridge_file(bj_path)
        except BridgeError:
            old_info = {}

    old_pid = int(pid if pid is not None else (old_info.get("pid") or 0))
    old_port = int(bridge_port if bridge_port is not None else (old_info.get("tcpPort") or 0))

    if old_pid > 0:
        stopped = _stop_process(old_pid, timeout_sec=shutdown_wait_sec)
        if not stopped:
            blockers.append(
                {
                    "category": "bridge_fault",
                    "severity": "blocker",
                    "signature": "restart:old_process_stuck",
                    "summary": f"Previous Unity process pid={old_pid} failed to exit before cold relaunch",
                }
            )

    if old_port > 0:
        deadline_port = time.monotonic() + 3.0
        while time.monotonic() < deadline_port and _is_tcp_open(old_port):
            time.sleep(0.15)
        if _is_tcp_open(old_port):
            blockers.append(
                {
                    "category": "bridge_fault",
                    "severity": "blocker",
                    "signature": "restart:old_port_still_open",
                    "summary": f"Previous bridge port {old_port} remained open after shutdown",
                }
            )

    # Clear previous bridge discovery file so we observe a genuine new session write
    if bj_path.is_file():
        try:
            bj_path.unlink()
        except OSError:
            pass

    cmd_list: list[str]
    if isinstance(relaunch_cmd, str) and relaunch_cmd.strip():
        cmd_list = shlex.split(relaunch_cmd)
    elif isinstance(relaunch_cmd, (list, tuple)) and relaunch_cmd:
        cmd_list = [str(x) for x in relaunch_cmd]
    elif app_path:
        cmd_list = [str(_resolve_app_executable(Path(app_path).expanduser().resolve()))]
    else:
        raise ValueError("Specify either relaunch_cmd or app_path for cold restart")

    env = dict(os.environ)
    env.setdefault("YUDIAN_ALLOW_UNFOCUSED_VIRTUAL_INPUT", "1")
    env["LOCALPILOT_DISCOVERY_PATH"] = str(bj_path)
    if data_root:
        droot = str(Path(data_root).expanduser().resolve())
        env["YUDIAN_PLAYER_DATA_ROOT"] = droot
    if allowed_root:
        aroot = str(Path(allowed_root).expanduser().resolve())
        env["YUDIAN_PLAYER_ALLOWED_ROOT"] = aroot
    if bridge_port:
        env["YUDIAN_AI_BRIDGE_PORT"] = str(int(bridge_port))
        env["YUDIAN_AI_BRIDGE_URL"] = f"http://127.0.0.1:{int(bridge_port)}"
    if relaunch_env:
        env.update({str(k): str(v) for k, v in relaunch_env.items()})

    proc = subprocess.Popen(
        cmd_list,
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    new_info: dict[str, Any] = {}
    new_pid = 0
    ready = False
    deadline = time.monotonic() + max(1.0, float(wait_ready_sec))
    while time.monotonic() < deadline:
        if bj_path.is_file():
            try:
                cand = discover_bridge_file(bj_path)
                cand_pid = int(cand.get("pid") or proc.pid or 0)
                if cand_pid > 0 and (old_pid <= 0 or cand_pid != old_pid):
                    new_info = cand
                    new_pid = cand_pid
                    ready = True
                    break
            except BridgeError:
                pass
        if proc.poll() is not None and not bj_path.is_file():
            break
        time.sleep(0.25)

    inspected_ui_count = 0
    continue_clicked = False

    if not ready:
        blockers.append(
            {
                "category": "bridge_fault",
                "severity": "blocker",
                "signature": "restart:relaunch_timeout",
                "summary": f"Relaunched process did not publish fresh bridge.json at {bj_path} within {wait_ready_sec}s",
            }
        )
    else:
        connector = connect_fn or (lambda p: BridgeClient.from_discovery_file(p, timeout=10.0))
        client: BridgeClient | None = None
        last_exc: Exception | None = None
        for _ in range(8):
            try:
                client = connector(bj_path)
                client.connect()
                break
            except Exception as exc:
                last_exc = exc
                client = None
                time.sleep(0.25)
        if client is None:
            blockers.append(
                {
                    "category": "bridge_fault",
                    "severity": "blocker",
                    "signature": "restart:bridge_connect_failed",
                    "summary": f"Failed to connect to relaunched bridge: {last_exc}",
                }
            )
        else:
            with client:
                snap = client.ui_snapshot()
                els = snap.get("elements") if isinstance(snap, dict) else []
                els = els if isinstance(els, list) else []
                inspected_ui_count = len(els)
                blockers.extend(_find_forbidden_in_elements(els, forbidden_texts))

                if continue_name or continue_text:
                    match_el = None
                    for el in els:
                        if not isinstance(el, dict) or not el.get("visible", True) or not el.get("active", True):
                            continue
                        if continue_name and str(el.get("name") or "") == continue_name:
                            match_el = el
                            break
                        if continue_text and continue_text in str(el.get("text") or ""):
                            match_el = el
                            break
                    if match_el is None:
                        blockers.append(
                            {
                                "category": "flow_stall",
                                "severity": "blocker",
                                "signature": "restart:continue_button_missing",
                                "summary": f"Could not locate continue button ({continue_name or continue_text}) after cold restart",
                            }
                        )
                    elif match_el.get("interactable", True) is False:
                        blockers.append(
                            {
                                "category": "flow_stall",
                                "severity": "blocker",
                                "signature": "restart:continue_button_disabled",
                                "summary": f"Continue button '{match_el.get('name')}' is disabled after cold restart: '{match_el.get('text')}'",
                            }
                        )
                    else:
                        act_args: dict[str, Any] = {"action": "click"}
                        if match_el.get("id"):
                            act_args["id"] = match_el["id"]
                        elif continue_name:
                            act_args["name"] = continue_name
                        else:
                            act_args["text"] = continue_text
                        try:
                            client.ui_act(**act_args)
                            continue_clicked = True
                            time.sleep(0.5)
                            post_snap = client.ui_snapshot()
                            post_els = post_snap.get("elements") if isinstance(post_snap, dict) else []
                            if isinstance(post_els, list):
                                blockers.extend(_find_forbidden_in_elements(post_els, forbidden_texts))
                        except BridgeError as exc:
                            blockers.append(
                                {
                                    "category": "flow_stall",
                                    "severity": "blocker",
                                    "signature": "restart:continue_click_failed",
                                    "summary": f"Clicking continue button after restart failed: {exc}",
                                }
                            )

                try:
                    tel = client.telemetry(include_findings=True)
                    findings = tel.get("findings") if isinstance(tel, dict) else []
                    for f in findings or ():
                        if not isinstance(f, dict):
                            continue
                        sev = str(f.get("severity") or "warning").lower()
                        if sev == "blocker":
                            blockers.append(f)
                        elif sev == "warning":
                            warnings.append(f)
                except BridgeError as exc:
                    warnings.append(
                        {
                            "category": "bridge_fault",
                            "severity": "warning",
                            "signature": "restart:telemetry_unavailable",
                            "summary": f"Post-restart telemetry query failed: {exc}",
                        }
                    )

    passed = len(blockers) == 0
    return {
        "ok": passed,
        "passed": passed,
        "action": "restart-check",
        "oldPid": old_pid,
        "newPid": new_pid or new_info.get("pid", 0),
        "bridgeJsonPath": str(bj_path),
        "saveDir": str(sdir),
        "saveFiles": save_files,
        "inspectedUiCount": inspected_ui_count,
        "continueClicked": continue_clicked,
        "blockerCount": len(blockers),
        "warningCount": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
    }
