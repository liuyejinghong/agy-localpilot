"""Local mock Unity Bridge (UDS + TCP) and mock Decision HTTP servers for integration tests."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from localpilot.runtime.bridge_client import decode_frame, encode_frame

# Minimal valid JPEG SOI..EOI payload for raw binary framing tests.
FAKE_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


class MockUnityBridgeServer:
    """In-process Contract A Unity Bridge server supporting both UDS and TCP loopback."""

    def __init__(
        self,
        *,
        socket_path: str | None = None,
        enable_tcp: bool = True,
    ) -> None:
        self.socket_path = socket_path
        self.enable_tcp = enable_tcp
        self.tcp_port: int | None = None

        self._uds_sock: socket.socket | None = None
        self._tcp_sock: socket.socket | None = None
        self._stop = threading.Event()
        self._clients_lock = threading.Lock()
        self._clients: list[socket.socket] = []
        self._threads: list[threading.Thread] = []

        # Mutable simulated game state for tests.
        self.paused: bool = False
        self.frame_seq: int = 0
        self.frame_count: int = 1
        self.game_t: float = 0.0
        self.inputs: list[dict[str, Any]] = []
        self.pointers: list[dict[str, Any]] = []
        self.ui_acts: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.ui_elements: list[dict[str, Any]] = [
            {"path": "Canvas/PlayButton", "text": "Play", "role": "button", "cx": 0.5, "cy": 0.5},
            {"path": "Canvas/BuildButton", "text": "Build", "role": "button", "cx": 0.2, "cy": 0.8},
        ]
        self.fields: dict[str, Any] = {
            "stage": "init",
            "placement_valid": False,
            "camera_pos": [0.0, 0.0],
            "player_pose": [0.0, 0.0, 0.0],
        }
        self.telemetry_data: dict[str, Any] = {
            "fps": 60.0,
            "fps1Low": 55.2,
            "frameMsMedian": 16.6,
            "maxHitchMs": 22.1,
            "monoUsedMb": 142.5,
            "totalAllocMb": 310.0,
            "goCount": 420,
            "gcCount": 3,
            "bridgeOverheadMs": 0.08,
            "bridgeGcBytes": 0,
        }
        self.custom_handler: Callable[[str, dict[str, Any]], tuple[bool, dict[str, Any], bytes, str]] | None = None

    def start(self) -> MockUnityBridgeServer:
        if self.socket_path:
            try:
                os.unlink(self.socket_path)
            except FileNotFoundError:
                pass
            uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            uds.bind(self.socket_path)
            uds.listen(8)
            uds.settimeout(0.2)
            self._uds_sock = uds
            t = threading.Thread(target=self._accept_loop, args=(uds,), daemon=True)
            t.start()
            self._threads.append(t)

        if self.enable_tcp:
            tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tcp.bind(("127.0.0.1", 0))
            tcp.listen(8)
            tcp.settimeout(0.2)
            self.tcp_port = int(tcp.getsockname()[1])
            self._tcp_sock = tcp
            t = threading.Thread(target=self._accept_loop, args=(tcp,), daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def write_bridge_json(self, project_dir: Path | str, *, include_uds: bool = True) -> Path:
        lp_dir = Path(project_dir) / "Library" / "LocalPilot"
        lp_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "socket": self.socket_path if include_uds else "/tmp/nonexistent-agy-localpilot.sock",
            "tcpPort": self.tcp_port,
            "pid": os.getpid(),
            "unityVersion": "6000.6.6f1",
            "productName": "YudianMock",
            "startedAt": int(time.time()),
        }
        path = lp_dir / "bridge.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def close(self) -> None:
        self._stop.set()
        for s in (self._uds_sock, self._tcp_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        with self._clients_lock:
            for c in self._clients:
                try:
                    c.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        for t in self._threads:
            t.join(timeout=1.0)
        if self.socket_path:
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

    def __enter__(self) -> MockUnityBridgeServer:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _accept_loop(self, srv: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._clients_lock:
                self._clients.append(conn)
            t = threading.Thread(target=self._client_loop, args=(conn,), daemon=True)
            t.start()
            self._threads.append(t)

    def push_event(self, event: str, data: dict[str, Any], t: float = 1.0) -> None:
        frame = encode_frame({"id": 0, "event": event, "t": t, "data": data})
        with self._clients_lock:
            for c in list(self._clients):
                try:
                    c.sendall(frame)
                except OSError:
                    pass

    def _client_loop(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                req, _ = decode_frame(conn)
                self.requests.append(req)
                req_id = int(req.get("id", 0))
                op = str(req.get("op", ""))
                args = req.get("args") if isinstance(req.get("args"), dict) else {}
                ok, data, binary, err = self._dispatch(op, args)
                self.frame_count += 1
                self.game_t += 0.016
                resp = {
                    "id": req_id,
                    "ok": ok,
                    "t": round(self.game_t, 4),
                    "frame": self.frame_count,
                    "data": data,
                }
                if err:
                    resp["error"] = err
                conn.sendall(encode_frame(resp, binary))
        except Exception:
            pass
        finally:
            with self._clients_lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch(self, op: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any], bytes, str]:
        if self.custom_handler is not None:
            return self.custom_handler(op, args)

        if op == "hello":
            return True, {"protocol": "localpilot-v1", "unityVersion": "6000.6.6f1"}, b"", ""
        if op == "ui_snapshot":
            return True, {"elements": list(self.ui_elements)}, b"", ""
        if op == "telemetry":
            return True, dict(self.telemetry_data), b"", ""
        if op == "capture":
            self.frame_seq += 1
            return (
                True,
                {"width": 960, "height": 540, "format": "jpeg", "seq": self.frame_seq},
                FAKE_JPEG_BYTES,
                "",
            )
        if op == "input":
            self.inputs.append(dict(args))
            return True, {"accepted": True}, b"", ""
        if op == "pointer":
            self.pointers.append(dict(args))
            return True, {"accepted": True}, b"", ""
        if op == "ui_act":
            self.ui_acts.append(dict(args))
            if args.get("text") == "MissingButton":
                return False, {}, b"", "UI element not found"
            return True, {"acted": True}, b"", ""
        if op == "pause":
            self.paused = bool(args.get("paused", True))
            return True, {"paused": self.paused}, b"", ""
        if op == "eval_field":
            path = str(args.get("path", ""))
            return True, {"path": path, "value": self.fields.get(path)}, b"", ""
        if op == "batch":
            ops = args.get("ops", [])
            return True, {"count": len(ops)}, b"", ""
        if op in ("record", "session"):
            return True, {"ok": True, "op": op}, b"", ""
        return False, {}, b"", f"Unknown op: {op}"


class MockDecisionServer:
    """In-process Contract B Decision HTTP Server."""

    def __init__(self) -> None:
        self.decide_calls: list[dict[str, Any]] = []
        self.health_calls: int = 0
        self.preflight_calls: int = 0
        self.decide_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> MockDecisionServer:
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _write_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/health":
                    owner.health_calls += 1
                    self._write_json(
                        200,
                        {
                            "ok": True,
                            "tier": "balanced",
                            "host": "local",
                            "model": "mock-decider-9b",
                            "warmupStage": "ready",
                            "ramMb": 120.0,
                            "ramPct": 0.3,
                            "idleTtlSec": 300,
                        },
                    )
                elif self.path == "/v1/preflight":
                    owner.preflight_calls += 1
                    self._write_json(200, {"ok": True, "tiers": {}})
                else:
                    self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(body)
                if self.path == "/v1/decide":
                    owner.decide_calls.append(payload)
                    if owner.decide_handler is not None:
                        resp = owner.decide_handler(payload)
                    else:
                        questions = payload.get("questions", {})
                        pick = questions.get("pick", {})
                        criteria = list((pick.get("criteria") or {}).keys())
                        first = criteria[0] if criteria else ""
                        probs = {k: (1.0 if k == first else 0.0) for k in criteria}
                        resp = {
                            "model": "mock-decider-9b",
                            "tier": "balanced",
                            "latency_ms": 12.5,
                            "prefix_cached": True,
                            "answers": {
                                "pick": {"type": "choice", "choice": first, "probabilities": probs}
                            },
                        }
                    self._write_json(200, resp)
                else:
                    self._write_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def __enter__(self) -> MockDecisionServer:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()
