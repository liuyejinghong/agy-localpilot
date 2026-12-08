"""Pure-stdlib CLI for Agy LocalPilot (`run`, `probe`, `regress`, `status`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from .play_cli import run_play_command
from .runtime.bridge_client import BridgeClient, BridgeError
from .runtime.decision_client import DecisionClient
from .runtime.harness import Harness, RegressSuite
from .runtime.release_smoke import run_release_smoke
from .runtime.rules import resolve_rules_for_play
from .runtime.runner import Runner, run_probe, run_regress
from .runtime.state_store import StateStore, default_cache_dir, validate_run_id


def _load_python_target(spec: str, default_names: Sequence[str]) -> Any:
    """Load `path/to/file.py[:attr]` without mutating global package state."""
    if ":" in spec:
        file_part, attr_name = spec.rsplit(":", 1)
    else:
        file_part, attr_name = spec, ""

    path = Path(file_part).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Target script not found: {path}")

    mod_name = f"_localpilot_user_{path.stem}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Cannot import target script: {path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)

    candidates = [attr_name] if attr_name else list(default_names)
    for name in candidates:
        if hasattr(module, name):
            obj = getattr(module, name)
            return obj() if callable(obj) and not isinstance(obj, (Harness, RegressSuite)) else obj
    raise AttributeError(
        f"None of {candidates} found in {path}; specify explicitly as '{path}:<symbol>'"
    )


def _make_bridge(args: argparse.Namespace, store: StateStore) -> BridgeClient:
    timeout = float(getattr(args, "timeout", 10.0))
    if getattr(args, "socket", None) or getattr(args, "tcp_port", None):
        return BridgeClient(
            socket_path=getattr(args, "socket", None),
            tcp_port=getattr(args, "tcp_port", None),
            timeout=timeout,
            state_store=store,
        )
    bridge_json = getattr(args, "bridge_json", None) or os.environ.get("LOCALPILOT_DISCOVERY_PATH")
    if bridge_json:
        return BridgeClient.from_discovery_file(
            bridge_json,
            timeout=timeout,
            state_store=store,
        )
    if getattr(args, "project", None):
        return BridgeClient.from_project(
            args.project,
            timeout=timeout,
            state_store=store,
        )
    raise BridgeError("Specify --bridge-json <path>, --project <unity_project_path>, --socket <uds>, or --tcp-port <port>")


def _emit_output(payload: dict[str, Any], as_json: bool, human_line: str) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(human_line)


def _cmd_probe(args: argparse.Namespace) -> int:
    store = StateStore(run_id=args.run_id, cache_dir=args.cache_dir)
    try:
        bridge = _make_bridge(args, store)
    except BridgeError as exc:
        err = {"ok": False, "error": str(exc)}
        _emit_output(err, args.json, f"[probe] FAIL: {exc}")
        return 2

    with bridge:
        res = run_probe(
            bridge,
            project=args.project or "",
            state_store=store,
            out_frame=args.out_frame,
            kind=args.mode or "probe",
            budget_sec=float(args.budget) if args.budget is not None else 10.0,
        )
    _emit_output(
        res.to_dict(),
        args.json,
        (
            f"[probe] OK transport={res.transport} ui={res.ui_count} "
            f"frame={res.frame_width}x{res.frame_height} ({res.frame_bytes} B)"
            if res.ok
            else f"[probe] FAIL: {res.error}"
        ),
    )
    return 0 if res.ok else 1


def _cmd_run(args: argparse.Namespace) -> int:
    store = StateStore(run_id=args.run_id, cache_dir=args.cache_dir)
    try:
        harness = _load_python_target(args.harness, ("HARNESS", "harness", "build_harness"))
        if not isinstance(harness, Harness):
            raise TypeError(f"Expected Harness instance, got {type(harness).__name__}")
        if args.project:
            harness.project = args.project
        if args.mode:
            harness.kind = args.mode
        if args.budget is not None:
            harness.budget_seconds = float(args.budget)
        if getattr(args, "fail_on_blocker", False):
            harness.fail_on_blocker = True
        elif getattr(args, "no_fail_on_blocker", False):
            harness.fail_on_blocker = False
        elif harness.kind == "verify":
            harness.fail_on_blocker = True
        bridge = _make_bridge(args, store)
    except Exception as exc:
        err = {"ok": False, "error": str(exc)}
        _emit_output(err, args.json, f"[run] SETUP ERROR: {exc}")
        return 2

    decision = DecisionClient(
        base_url=args.decision_url,
        enabled=not args.no_decision,
    )
    with bridge:
        runner = Runner(
            harness,
            bridge,
            decision_client=decision,
            state_store=store,
        )
        res = runner.run(restart=not args.resume)

    _emit_output(
        res.to_dict(),
        args.json,
        (
            f"[run] status={res.status} steps={res.completed_steps}/{res.total_steps} "
            f"elapsed={res.elapsed_sec:.2f}s issues={len(res.issues)} runId={res.run_id}"
        ),
    )
    return 0 if res.status == "completed" else 1


def _cmd_regress(args: argparse.Namespace) -> int:
    store = StateStore(run_id=args.run_id, cache_dir=args.cache_dir)
    try:
        suite = _load_python_target(args.suite, ("SUITE", "suite", "build_suite"))
        if not isinstance(suite, RegressSuite):
            raise TypeError(f"Expected RegressSuite instance, got {type(suite).__name__}")
        if args.project:
            suite.project = args.project
        bridge = _make_bridge(args, store)
    except Exception as exc:
        err = {"passed": False, "exitCode": 2, "error": str(exc)}
        _emit_output(err, args.json, f"[regress] SETUP ERROR: {exc}")
        return 2

    with bridge:
        res = run_regress(
            suite,
            bridge,
            state_store=store,
            name_filter=args.filter,
            kind=args.mode or "regress",
            budget_sec=float(args.budget) if args.budget is not None else None,
        )

    passed_n = sum(1 for c in res.cases if c.passed)
    _emit_output(
        res.to_dict(),
        args.json,
        (
            f"[regress] suite={res.suite} passed={passed_n}/{len(res.cases)} "
            f"exit={res.exit_code} elapsed={res.elapsed_sec:.2f}s issues={len(res.issues)}"
        ),
    )
    return res.exit_code


def _cmd_status(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir).expanduser() if args.cache_dir else default_cache_dir()
    active = StateStore.read_active_run(cache_root)
    if active is None:
        payload = {"active": False, "cacheDir": str(cache_root)}
        _emit_output(payload, args.json, "[status] No active or recent run found.")
        return 0

    raw_run_id = str(active.get("runId", ""))
    issues_count = 0
    telemetry_count = 0
    run_id = ""
    if raw_run_id:
        try:
            run_id = validate_run_id(raw_run_id)
        except ValueError:
            run_id = ""
    if run_id:
        run_dir = cache_root / "runs" / run_id
        if run_dir.exists():
            issues_file = run_dir / "issues.jsonl"
            telem_file = run_dir / "telemetry.jsonl"
            if issues_file.exists():
                issues_count = sum(1 for line in issues_file.read_text(encoding="utf-8").splitlines() if line.strip())
            if telem_file.exists():
                telemetry_count = sum(1 for line in telem_file.read_text(encoding="utf-8").splitlines() if line.strip())

    payload = {
        "active": True,
        "run": active,
        "issueEvents": issues_count,
        "telemetrySamples": telemetry_count,
    }
    _emit_output(
        payload,
        args.json,
        (
            f"[status] runId={run_id} kind={active.get('kind')} status={active.get('status')} "
            f"elapsed={active.get('elapsedSec')}s issues={issues_count} telemetry={telemetry_count}"
        ),
    )
    return 0


def _cmd_release_smoke(args: argparse.Namespace) -> int:
    rules = resolve_rules_for_play(
        rules_path=getattr(args, "rules", None),
        project_path=getattr(args, "project", None),
    )
    rel_cfg = rules.get("releaseSmoke") if isinstance(rules.get("releaseSmoke"), dict) else {}
    guard_paths = list(args.guard_path or ()) or list(rel_cfg.get("guardPaths") or ())
    sidecar_port = args.sidecar_port if args.sidecar_port is not None else rel_cfg.get("sidecarPort")
    res = run_release_smoke(
        app_path=args.app,
        data_root=args.data_root,
        allowed_root=args.allowed_root,
        log_path=args.log_path,
        inspect_log_only=args.inspect_log_only,
        sidecar_port=sidecar_port,
        guard_paths=guard_paths,
        wait_sec=float(args.wait),
        rules=rules if rules.get("rulesPath") else None,
    )
    _emit_output(
        res,
        args.json,
        (
            f"[release-smoke] passed={res['passed']} mode={res['mode']} "
            f"blockers={res['blockerCount']} warnings={res['warningCount']}"
        ),
    )
    return 0 if res["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localpilot",
        description="Agy LocalPilot pure-stdlib Unity playtest runtime CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_conn_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--bridge-json", default=None, help="Explicit path to standalone/editor bridge.json")
        p.add_argument("--project", default="", help="Unity project path containing Library/LocalPilot/bridge.json")
        p.add_argument("--socket", default=None, help="Explicit Unix Domain Socket path")
        p.add_argument("--tcp-port", type=int, default=None, help="Explicit TCP fallback port")
        p.add_argument("--timeout", type=float, default=10.0, help="Bridge RPC timeout in seconds")
        p.add_argument("--run-id", default=None, help="Explicit runId")
        p.add_argument("--cache-dir", default=None, help="Override ~/.cache/agy-localpilot directory")
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p_probe = sub.add_parser("probe", help="Probe Unity bridge health, UI, telemetry, and JPEG capture")
    _add_conn_args(p_probe)
    p_probe.add_argument("--mode", default="probe", help="Run kind/mode label (e.g. probe, verify, explore)")
    p_probe.add_argument("--budget", type=float, default=None, help="Budget metadata in seconds")
    p_probe.add_argument("--out-frame", default=None, help="Optional path to also write captured JPEG")
    p_probe.set_defaults(func=_cmd_probe)

    p_run = sub.add_parser("run", help="Run a playtest Harness")
    _add_conn_args(p_run)
    p_run.add_argument("--harness", required=True, help="Path to Python harness file (path.py[:symbol])")
    p_run.add_argument("--mode", default=None, help="Override harness kind/mode (verify|goal|explore|regress)")
    p_run.add_argument("--budget", type=float, default=None, help="Override run budget in seconds")
    p_run.add_argument("--decision-url", default=None, help="Override Decision Service URL")
    p_run.add_argument("--no-decision", action="store_true", help="Disable HTTP decision server (Tier-0 utility only)")
    p_run.add_argument("--resume", action="store_true", help="Resume without resetting state")
    p_run.add_argument("--fail-on-blocker", action="store_true", help="Fail run exit code if any blocker issue occurs")
    p_run.add_argument("--no-fail-on-blocker", action="store_true", help="Do not fail run exit code on blocker issues")
    p_run.set_defaults(func=_cmd_run)

    p_regress = sub.add_parser("regress", help="Run a zero-LLM deterministic regression suite")
    _add_conn_args(p_regress)
    p_regress.add_argument("--suite", required=True, help="Path to Python suite file (path.py[:symbol])")
    p_regress.add_argument("--mode", default="regress", help="Run kind/mode label")
    p_regress.add_argument("--budget", type=float, default=None, help="Override suite budget in seconds")
    p_regress.add_argument("--filter", default=None, help="Substring filter for case names")
    p_regress.set_defaults(func=_cmd_regress)

    p_status = sub.add_parser("status", help="Show active/latest run status from Contract C cache")
    p_status.add_argument("--cache-dir", default=None, help="Override ~/.cache/agy-localpilot directory")
    p_status.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_status.set_defaults(func=_cmd_status)

    p_release = sub.add_parser(
        "release-smoke",
        help="Verify pure Release .app bundle, zero-focus launch, bundled sidecar, and Player.log hygiene",
    )
    p_release.add_argument("--app", default=None, help="Path to standalone Release Yudian.app")
    p_release.add_argument("--project", default="", help="Optional Unity/repo dir to auto-locate .localpilot/rules.json")
    p_release.add_argument("--data-root", default=None, help="Isolated YUDIAN_PLAYER_DATA_ROOT")
    p_release.add_argument("--allowed-root", default=None, help="Isolated YUDIAN_PLAYER_ALLOWED_ROOT")
    p_release.add_argument("--log-path", default=None, help="Override Player.log path")
    p_release.add_argument("--inspect-log-only", default=None, help="Offline audit existing Player.log without launching app")
    p_release.add_argument("--sidecar-port", type=int, default=None, help="Bundled sidecar port (e.g. 8765)")
    p_release.add_argument("--guard-path", action="append", default=[], help="Formal save path(s) whose mtime must stay unchanged")
    p_release.add_argument("--wait", type=float, default=8.0, help="Seconds to let live Release app boot and settle")
    p_release.add_argument("--rules", default=None, help="Optional path to .localpilot/rules.json")
    p_release.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_release.set_defaults(func=_cmd_release_smoke)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] == "play":
        return int(run_play_command(raw[1:]))
    parser = build_parser()
    args = parser.parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
