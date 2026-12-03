"""Contract A Unity Bridge binary UDS/TCP client (pure stdlib)."""

from __future__ import annotations

import json
import os
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .state_store import StateStore

FRAME_HEADER = struct.Struct(">II")  # [uint32_be json_len][uint32_be bin_len]
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_BIN_BYTES = 32 * 1024 * 1024


class BridgeError(RuntimeError):
    """Raised when Unity Bridge transport or protocol fails."""


@dataclass(frozen=True)
class BridgeResponse:
    id: int
    ok: bool
    t: float = 0.0
    frame: int = 0
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    binary: bytes = b""


@dataclass(frozen=True)
class CaptureFrame:
    jpeg: bytes
    width: int
    height: int
    format: str = "jpeg"
    seq: int = 0
    t: float = 0.0
    frame: int = 0


def encode_frame(payload: dict[str, Any], binary: bytes = b"") -> bytes:
    """Encode a Contract A wire frame."""
    json_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return FRAME_HEADER.pack(len(json_bytes), len(binary)) + json_bytes + binary


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        n = sock.recv_into(view[received:], size - received)
        if n == 0:
            raise ConnectionError("Unity bridge socket closed")
        received += n
    return bytes(buf)


def decode_frame(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    """Read and decode a single Contract A wire frame from a connected socket."""
    header = _recv_exact(sock, FRAME_HEADER.size)
    json_len, bin_len = FRAME_HEADER.unpack(header)
    if json_len > MAX_JSON_BYTES or bin_len > MAX_BIN_BYTES:
        raise BridgeError(f"Frame exceeds safety bounds: json_len={json_len}, bin_len={bin_len}")
    json_bytes = _recv_exact(sock, json_len)
    bin_bytes = _recv_exact(sock, bin_len) if bin_len > 0 else b""
    try:
        parsed = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeError(f"Malformed JSON frame from Unity bridge: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BridgeError("Unity bridge frame JSON root must be an object")
    return parsed, bin_bytes


def discover_bridge_file(bridge_json_path: Path | str) -> dict[str, Any]:
    """Read an explicit `bridge.json` discovery file (e.g. standalone Development Build)."""
    bridge_json = Path(bridge_json_path).expanduser()
    if not bridge_json.exists():
        raise BridgeError(f"Unity bridge discovery file not found: {bridge_json}")
    try:
        data = json.loads(bridge_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BridgeError(f"Failed to read {bridge_json}: {exc}") from exc
    if not isinstance(data, dict):
        raise BridgeError(f"Invalid bridge.json content in {bridge_json}")
    return data


def discover_bridge(project_path: Path | str) -> dict[str, Any]:
    """Read `<UnityProject>/Library/LocalPilot/bridge.json`."""
    bridge_json = Path(project_path).expanduser() / "Library" / "LocalPilot" / "bridge.json"
    return discover_bridge_file(bridge_json)


class _PendingRequest:
    __slots__ = ("event", "response", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: BridgeResponse | None = None
        self.error: Exception | None = None


class BridgeClient:
    """Thread-safe binary UDS + TCP fallback client with push-event dispatch."""

    def __init__(
        self,
        *,
        socket_path: str | None = None,
        tcp_port: int | None = None,
        tcp_host: str = "127.0.0.1",
        timeout: float = 10.0,
        state_store: StateStore | None = None,
        on_telemetry: Callable[[dict[str, Any], float], None] | None = None,
        on_finding: Callable[[dict[str, Any], float], None] | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.tcp_port = tcp_port
        self.tcp_host = tcp_host
        self.timeout = float(timeout)
        self.state_store = state_store
        self.on_telemetry = on_telemetry
        self.on_finding = on_finding

        self._sock: socket.socket | None = None
        self._transport: str = ""
        self._send_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, _PendingRequest] = {}
        self._next_id = 0
        self._closed = False
        self._reader_thread: threading.Thread | None = None
        self._last_t: float = 0.0
        self._last_frame: int = 0

    @classmethod
    def from_discovery_file(
        cls,
        bridge_json_path: Path | str,
        *,
        timeout: float = 10.0,
        state_store: StateStore | None = None,
        on_telemetry: Callable[[dict[str, Any], float], None] | None = None,
        on_finding: Callable[[dict[str, Any], float], None] | None = None,
    ) -> BridgeClient:
        info = discover_bridge_file(bridge_json_path)
        return cls(
            socket_path=info.get("socket"),
            tcp_port=info.get("tcpPort"),
            timeout=timeout,
            state_store=state_store,
            on_telemetry=on_telemetry,
            on_finding=on_finding,
        )

    @classmethod
    def from_project(
        cls,
        project_path: Path | str,
        *,
        timeout: float = 10.0,
        state_store: StateStore | None = None,
        on_telemetry: Callable[[dict[str, Any], float], None] | None = None,
        on_finding: Callable[[dict[str, Any], float], None] | None = None,
    ) -> BridgeClient:
        info = discover_bridge(project_path)
        return cls(
            socket_path=info.get("socket"),
            tcp_port=info.get("tcpPort"),
            timeout=timeout,
            state_store=state_store,
            on_telemetry=on_telemetry,
            on_finding=on_finding,
        )

    @property
    def transport(self) -> str:
        return self._transport

    @property
    def connected(self) -> bool:
        return self._sock is not None and not self._closed

    def attach_state_store(self, state_store: StateStore | None) -> None:
        self.state_store = state_store

    def connect(self) -> BridgeClient:
        if self._sock is not None:
            return self

        errors: list[str] = []
        sock: socket.socket | None = None

        if self.socket_path and hasattr(socket, "AF_UNIX"):
            try:
                uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                uds.settimeout(self.timeout)
                uds.connect(self.socket_path)
                uds.settimeout(None)  # blocking reader thread
                sock = uds
                self._transport = f"unix://{self.socket_path}"
            except OSError as exc:
                errors.append(f"UDS({self.socket_path}): {exc}")
                try:
                    uds.close()  # type: ignore[possibly-undefined]
                except OSError:
                    pass

        if sock is None and self.tcp_port:
            try:
                tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tcp.settimeout(self.timeout)
                tcp.connect((self.tcp_host, int(self.tcp_port)))
                tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                tcp.settimeout(None)
                sock = tcp
                self._transport = f"tcp://{self.tcp_host}:{self.tcp_port}"
            except OSError as exc:
                errors.append(f"TCP({self.tcp_host}:{self.tcp_port}): {exc}")
                try:
                    tcp.close()  # type: ignore[possibly-undefined]
                except OSError:
                    pass

        if sock is None:
            detail = "; ".join(errors) if errors else "no socket_path or tcp_port provided"
            raise BridgeError(f"Unable to connect to Unity bridge: {detail}")

        self._sock = sock
        self._closed = False
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="localpilot-bridge-reader",
            daemon=True,
        )
        self._reader_thread.start()
        return self

    def close(self) -> None:
        self._closed = True
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        self._fail_all_pending(BridgeError("Bridge client closed"))
        if self._reader_thread is not None and self._reader_thread is not threading.current_thread():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None

    def __enter__(self) -> BridgeClient:
        return self.connect()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _send_all_with_timeout(
        self,
        sock: socket.socket,
        data: bytes,
        timeout_sec: float,
        op: str,
    ) -> None:
        """Write all bytes with a select()-guarded deadline so a frozen receiver cannot deadlock."""
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        view = memoryview(data)
        sent = 0
        total = len(data)
        while sent < total:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BridgeError(f"Unity bridge send '{op}' timed out after {timeout_sec}s")
            _, writable, _ = select.select([], [sock], [], remaining)
            if not writable:
                raise BridgeError(f"Unity bridge send '{op}' timed out after {timeout_sec}s")
            n = sock.send(view[sent:])
            if n == 0:
                raise BridgeError(f"Unity bridge socket closed while sending '{op}'")
            sent += n

    def _fail_all_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.error = exc
            waiter.event.set()

    def _reader_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        try:
            while not self._closed:
                payload, binary = decode_frame(sock)
                msg_id = int(payload.get("id", 0))
                if msg_id == 0:
                    self._handle_push_event(payload)
                    continue

                resp = BridgeResponse(
                    id=msg_id,
                    ok=bool(payload.get("ok", False)),
                    t=float(payload.get("t", 0.0)),
                    frame=int(payload.get("frame", 0)),
                    data=payload.get("data") if isinstance(payload.get("data"), dict) else {},
                    error=str(payload.get("error", "") or ""),
                    binary=binary,
                )
                self._last_t = resp.t
                self._last_frame = resp.frame
                with self._pending_lock:
                    waiter = self._pending.pop(msg_id, None)
                if waiter is not None:
                    waiter.response = resp
                    waiter.event.set()
        except Exception as exc:
            if not self._closed:
                self._fail_all_pending(BridgeError(f"Unity bridge disconnected: {exc}"))
        finally:
            self._closed = True

    def _handle_push_event(self, payload: dict[str, Any]) -> None:
        event = str(payload.get("event", ""))
        t = float(payload.get("t", 0.0))
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        if event == "telemetry":
            if self.state_store is not None:
                self.state_store.append_telemetry(data, t=t)
            if self.on_telemetry is not None:
                try:
                    self.on_telemetry(data, t)
                except Exception:
                    pass
        elif event == "finding":
            if self.state_store is not None:
                self.state_store.emit_issue(
                    category=str(data.get("category", "script_error")),
                    severity=str(data.get("severity", "warning")),
                    signature=str(data.get("signature", "")),
                    summary=str(data.get("summary", "")),
                    t=float(data.get("t", t)),
                    count=data.get("count"),
                )
            if self.on_finding is not None:
                try:
                    self.on_finding(data, t)
                except Exception:
                    pass

    def request(
        self,
        op: str,
        args: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        check_ok: bool = True,
    ) -> BridgeResponse:
        if self._sock is None or self._closed:
            raise BridgeError("Bridge client is not connected")

        waiter = _PendingRequest()
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = waiter

        wait_sec = self.timeout if timeout is None else float(timeout)
        frame = encode_frame({"id": req_id, "op": op, "args": args or {}})
        try:
            with self._send_lock:
                sock = self._sock
                if sock is None:
                    raise BridgeError("Bridge client is not connected")
                self._send_all_with_timeout(sock, frame, wait_sec, op)
        except (OSError, BridgeError) as exc:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            if isinstance(exc, BridgeError):
                raise
            raise BridgeError(f"Failed sending '{op}' to Unity bridge: {exc}") from exc

        if not waiter.event.wait(timeout=wait_sec):
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise BridgeError(f"Unity bridge request '{op}' (id={req_id}) timed out after {wait_sec}s")

        if waiter.error is not None:
            raise waiter.error
        assert waiter.response is not None
        if check_ok and not waiter.response.ok:
            raise BridgeError(
                f"Unity bridge op '{op}' failed: {waiter.response.error or 'unknown error'}"
            )
        return waiter.response

    # --- Typed Contract A Operations ---

    def hello(self, client_name: str = "agy-localpilot-python") -> dict[str, Any]:
        return self.request("hello", {"client": client_name}).data

    def batch(self, ops: list[dict[str, Any]]) -> dict[str, Any]:
        return self.request("batch", {"ops": ops}).data

    def ui_snapshot(self) -> dict[str, Any]:
        return self.request("ui_snapshot").data

    def input(self, **args: Any) -> dict[str, Any]:
        return self.request("input", args).data

    def pointer(self, **args: Any) -> dict[str, Any]:
        return self.request("pointer", args).data

    def ui_act(self, **args: Any) -> dict[str, Any]:
        return self.request("ui_act", args).data

    def capture(
        self,
        *,
        fresh: bool = True,
        seq: int = 0,
        quality: int = 75,
        full_res: bool = False,
        max_width: int = 0,
        max_height: int = 0,
        format: str = "jpeg",
        **extra: Any,
    ) -> CaptureFrame:
        req: dict[str, Any] = {"fresh": bool(fresh), "seq": int(seq), "quality": int(quality), **extra}
        if full_res:
            req["fullRes"] = True
        if max_width > 0:
            req["maxWidth"] = int(max_width)
        if max_height > 0:
            req["maxHeight"] = int(max_height)
        if format and format != "jpeg":
            req["format"] = str(format)
        resp = self.request("capture", req)
        data = resp.data
        return CaptureFrame(
            jpeg=resp.binary,
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            format=str(data.get("format", format)),
            seq=int(data.get("seq", 0)),
            t=resp.t,
            frame=resp.frame,
        )

    def ui_audit(self, **args: Any) -> dict[str, Any]:
        return self.request("ui_audit", args).data

    def bounds_audit(self, **args: Any) -> dict[str, Any]:
        return self.request("bounds_audit", args).data

    def record(self, **args: Any) -> dict[str, Any]:
        return self.request("record", args).data

    def telemetry(self, include_findings: bool = False) -> dict[str, Any]:
        args = {"includeFindings": True} if include_findings else {}
        return self.request("telemetry", args).data

    def eval_field(self, path: str, **args: Any) -> Any:
        req = {"path": path, **args}
        return self.request("eval_field", req).data

    def pause(self, paused: bool = True) -> dict[str, Any]:
        return self.request("pause", {"paused": bool(paused)}).data

    def session(self, **args: Any) -> dict[str, Any]:
        return self.request("session", args).data

    def profiler(self, *, action: str = "status", path: str | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"action": str(action)}
        if path is not None:
            req["path"] = str(path)
        return self.request("profiler", req).data
