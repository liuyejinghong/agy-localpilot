"""SystemOne Decision Service HTTP API (Frozen Contract B on http://127.0.0.1:18910).

Endpoints:
  - GET  /v1/preflight  : 30% developer-machine preflight doctor + 3-tier recommendations
  - GET  /v1/health     : active tier, host, model, warmupStage, ramMb, ramPct, idleTtlSec
  - POST /v1/decide     : SystemOne decision inference (choice / noul / score)
  - POST /v1/tier       : switch active tier/host (enforcing 30% rule unless overridden)
  - POST /v1/stop       : unload local worker / stop Colab session immediately

Zero-Idle Overhead:
  - Server boots lightweight (<30 MB RSS) with `warmupStage: "idle"`.
  - Local MLX worker spawns on-demand and auto-exits after `idleTtlSec=300` (5 min),
    returning 100% of RAM to macOS.
  - Colab VM runs an internal 15-min inactivity self-shutdown watchdog AND executes
    `colab --auth=oauth2 stop -s <session>` on stop/exit.
"""

from __future__ import annotations

import argparse
import http.server
import json
import signal
import threading
import time
from typing import Any

from .cloud_gemini import DEFAULT_CLOUD_MODEL, GeminiCloudDecisionEngine
from .colab_tunnel import DEFAULT_COLAB_MODEL, DEFAULT_COLAB_SESSION, ColabTunnelManager
from .local_mlx import DEFAULT_LOCAL_MODEL, LocalMlxSubprocessBackend
from .preflight import TIER_MODELS, detect_memory_bytes, run_preflight
from .types import (
    DEFAULT_COLAB_WATCHDOG_SEC,
    DEFAULT_HOST,
    DEFAULT_IDLE_TTL_SEC,
    DEFAULT_PORT,
    ensure_ssl_certs,
    get_cache_root,
    get_process_rss_bytes,
    validate_decide_request,
)
from .utility import UtilityDecisionEngine

VALID_TIERS = ("best", "balanced", "cloud", "utility")
VALID_HOSTS = ("local", "colab", "cloud", "inproc")


def load_saved_tier_config() -> tuple[str | None, str | None]:
    """Read `selectedTier` and `executionHost` from `<cache>/config.json` if present."""
    cfg_path = get_cache_root() / "config.json"
    if not cfg_path.exists():
        return None, None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, None
    except Exception:
        return None, None

    tier = data.get("selectedTier")
    if not isinstance(tier, str) or tier not in VALID_TIERS:
        tier = None
    host = data.get("executionHost")
    if not isinstance(host, str) or host in ("", "auto") or host not in VALID_HOSTS:
        host = None
    return tier, host


class DecisionServiceState:
    """Thread-safe router owning the active tier backend and idle-reaper lifecycle."""

    def __init__(
        self,
        *,
        tier: str | None = None,
        host: str | None = None,
        model: str | None = None,
        idle_ttl_sec: int = DEFAULT_IDLE_TTL_SEC,
        colab_watchdog_sec: int = DEFAULT_COLAB_WATCHDOG_SEC,
        colab_session: str = DEFAULT_COLAB_SESSION,
        preflight_fn: Any | None = None,
        backend_override: Any | None = None,
    ) -> None:
        ensure_ssl_certs()
        self._lock = threading.RLock()
        self.idle_ttl_sec = int(idle_ttl_sec)
        self.colab_watchdog_sec = int(colab_watchdog_sec)
        self.colab_session = colab_session
        self._preflight_fn = preflight_fn or run_preflight
        self._total_ram_bytes = max(detect_memory_bytes()[0], 1)

        saved_tier, saved_host = load_saved_tier_config()
        resolved_tier = tier or saved_tier or "balanced"
        resolved_host = host if host is not None else (saved_host if tier is None else None)
        if resolved_host in (None, "", "auto"):
            resolved_host = self._default_host_for_tier(resolved_tier)

        self.tier: str = resolved_tier
        self.host: str = resolved_host
        self.model: str = model or TIER_MODELS.get(self.tier, DEFAULT_LOCAL_MODEL)
        self._backend: Any = backend_override
        self._stop_reaper = threading.Event()
        self._reaper_thread: threading.Thread | None = None

        if self._backend is None:
            self._backend = self._build_backend(self.tier, self.host, self.model)

    @staticmethod
    def _default_host_for_tier(tier: str) -> str:
        return {
            "best": "colab",
            "balanced": "local",
            "cloud": "cloud",
            "utility": "inproc",
        }.get(tier, "local")

    def _build_backend(self, tier: str, host: str, model: str) -> Any:
        if tier == "utility" or host == "inproc":
            return UtilityDecisionEngine()
        if tier == "cloud" or host == "cloud":
            return GeminiCloudDecisionEngine(model_id=model or DEFAULT_CLOUD_MODEL)
        if host == "colab":
            return ColabTunnelManager(
                model_id=model or DEFAULT_COLAB_MODEL,
                session_name=self.colab_session,
                watchdog_sec=self.colab_watchdog_sec,
                tier=tier,
            )
        # Local Apple Silicon MLX subprocess backend (spawns on-demand, auto-exits after idle_ttl_sec).
        return LocalMlxSubprocessBackend(
            model_id=model or DEFAULT_LOCAL_MODEL,
            tier=tier,
            idle_ttl_sec=self.idle_ttl_sec,
        )

    def start_reaper(self) -> None:
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return

        def _loop() -> None:
            while not self._stop_reaper.wait(timeout=10.0):
                with self._lock:
                    backend = self._backend
                if backend is not None and hasattr(backend, "check_idle"):
                    try:
                        backend.check_idle()
                    except Exception:
                        pass

        self._reaper_thread = threading.Thread(target=_loop, daemon=True, name="lp-idle-reaper")
        self._reaper_thread.start()

    def get_preflight(self) -> dict[str, Any]:
        return self._preflight_fn()

    def get_health(self) -> dict[str, Any]:
        with self._lock:
            backend = self._backend
            warmup = backend.warmup_stage() if backend is not None else "idle"
            backend_ram_mb = float(backend.memory_mb()) if backend is not None else 0.0
            server_ram_mb = get_process_rss_bytes() / (1024 * 1024)
            total_ram_mb = round(backend_ram_mb if backend_ram_mb > 0 else server_ram_mb, 2)
            ram_pct = round((total_ram_mb * 1024 * 1024 / self._total_ram_bytes) * 100.0, 2)
            return {
                "ok": True,
                "tier": self.tier,
                "host": self.host,
                "model": backend.model_id if backend is not None else self.model,
                "warmupStage": warmup,
                "ramMb": total_ram_mb,
                "ramPct": ram_pct,
                "idleTtlSec": self.idle_ttl_sec,
            }

    def switch_tier(
        self,
        *,
        tier: str,
        host: str | None = None,
        model: str | None = None,
        force_local: bool = False,
    ) -> dict[str, Any]:
        if tier not in ("best", "balanced", "cloud", "utility"):
            raise ValueError(f"Unsupported tier {tier!r}")
        resolved_host = None if host in (None, "", "auto") else host
        resolved_host = resolved_host or self._default_host_for_tier(tier)

        # Enforce 30% Rule before allowing local host switch unless caller explicitly forces it.
        if resolved_host == "local" and tier in ("best", "balanced") and not force_local:
            pf = self.get_preflight()
            tier_pf = (pf.get("tiers") or {}).get(tier) or {}
            if not tier_pf.get("localAllowed", False):
                resolved_host = str(tier_pf.get("recommendedHost") or "colab")

        resolved_model = model or TIER_MODELS.get(tier, DEFAULT_LOCAL_MODEL)

        with self._lock:
            if self._backend is not None:
                try:
                    self._backend.stop()
                except Exception:
                    pass
            self.tier = tier
            self.host = resolved_host
            self.model = resolved_model
            self._backend = self._build_backend(self.tier, self.host, self.model)
        return self.get_health()

    def decide(self, payload: dict[str, Any]) -> dict[str, Any]:
        validate_decide_request(payload)
        with self._lock:
            backend = self._backend
        if backend is None:
            raise RuntimeError("No active decision backend configured")
        resp = backend.decide(payload)
        # Ensure Contract B response fields are always present.
        resp.setdefault("model", self.model)
        resp.setdefault("tier", self.tier)
        resp.setdefault("prefix_cached", False)
        resp.setdefault("latency_ms", 0.0)
        resp.setdefault("answers", {})
        return resp

    def stop_backend(self) -> dict[str, Any]:
        with self._lock:
            if self._backend is not None:
                self._backend.stop()
        return self.get_health()

    def shutdown(self) -> None:
        self._stop_reaper.set()
        self.stop_backend()


def create_http_server(
    state: DecisionServiceState,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> http.server.ThreadingHTTPServer:
    class DecisionHTTPHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return None

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path == "/v1/preflight":
                    self._send_json(200, state.get_preflight())
                    return
                if path == "/v1/health":
                    self._send_json(200, state.get_health())
                    return
                self._send_json(404, {"ok": False, "error": f"Unknown route: {path}"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                return

            try:
                if path == "/v1/decide":
                    result = state.decide(body)
                    self._send_json(200, result)
                    return
                if path == "/v1/tier":
                    result = state.switch_tier(
                        tier=str(body.get("tier", "balanced")),
                        host=body.get("host"),
                        model=body.get("model"),
                        force_local=bool(body.get("force_local", False)),
                    )
                    self._send_json(200, result)
                    return
                if path == "/v1/stop":
                    result = state.stop_backend()
                    self._send_json(200, result)
                    return
                if path == "/v1/shutdown":
                    result = state.stop_backend()
                    self._send_json(200, {**result, "ok": True, "shuttingDown": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                self._send_json(404, {"ok": False, "error": f"Unknown route: {path}"})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    http.server.ThreadingHTTPServer.allow_reuse_address = True
    return http.server.ThreadingHTTPServer((host, port), DecisionHTTPHandler)


def main(argv: list[str] | None = None) -> int:
    ensure_ssl_certs()
    parser = argparse.ArgumentParser(description="SystemOne Decision Service (Contract B)")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--tier", choices=("best", "balanced", "cloud", "utility"), default=None)
    parser.add_argument("--backend-host", choices=("local", "colab", "cloud", "inproc", "auto"), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--idle-ttl", type=int, default=DEFAULT_IDLE_TTL_SEC)
    parser.add_argument("--colab-session", default=DEFAULT_COLAB_SESSION)
    args = parser.parse_args(argv)

    svc = DecisionServiceState(
        tier=args.tier,
        host=args.backend_host,
        model=args.model,
        idle_ttl_sec=args.idle_ttl,
        colab_session=args.colab_session,
    )
    svc.start_reaper()
    httpd = create_http_server(svc, host=args.host, port=args.port)

    def _handle_signal(signum: int, frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        httpd.serve_forever()
    finally:
        svc.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
