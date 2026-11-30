"""Contract C state & stream persistence under ~/.cache/agy-localpilot/."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_CATEGORIES = frozenset({"script_error", "flow_stall", "visual_ui", "perf_leak"})
VALID_SEVERITIES = frozenset({"blocker", "warning", "notice"})
RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def validate_run_id(run_id: str) -> str:
    """Validate runId to prevent path traversal outside `~/.cache/agy-localpilot/runs/`."""
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run_id {run_id!r}: must match ^[A-Za-z0-9._-]{{1,128}}$ without '..'")
    return run_id


def default_cache_dir() -> Path:
    override = os.environ.get("AGY_LOCALPILOT_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agy-localpilot"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to path using a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    atomic_write_bytes(path, encoded)


@dataclass
class IssueRecord:
    ts: float
    t: float
    category: str
    severity: str
    signature: str
    summary: str
    count: int = 1
    framePath: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetryRecord:
    ts: float
    t: float
    fps: float = 0.0
    fps1Low: float = 0.0
    maxHitchMs: float = 0.0
    monoUsedMb: float = 0.0
    totalAllocMb: float = 0.0
    goCount: int = 0
    gcCount: int = 0
    bridgeOverheadMs: float = 0.0
    decisionLatencyMs: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActiveRunState:
    runId: str
    project: str = ""
    kind: str = "goal"
    status: str = "starting"
    warmupStage: str = "idle"
    startedAt: float = field(default_factory=time.time)
    budgetSec: float = 600.0
    elapsedSec: float = 0.0
    episode: int = 1
    steps: list[dict[str, str]] = field(default_factory=list)
    currentAction: dict[str, Any] = field(
        default_factory=lambda: {"name": "", "confidence": 0.0, "forSec": 0.0}
    )
    tierInfo: dict[str, Any] = field(default_factory=dict)
    latestFramePath: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "runId": self.runId,
            "project": self.project,
            "kind": self.kind,
            "status": self.status,
            "warmupStage": self.warmupStage,
            "startedAt": self.startedAt,
            "budgetSec": self.budgetSec,
            "elapsedSec": self.elapsedSec,
            "episode": self.episode,
            "steps": list(self.steps),
            "currentAction": dict(self.currentAction),
            "tierInfo": dict(self.tierInfo),
            "latestFramePath": self.latestFramePath,
        }


class StateStore:
    """Thread-safe writer for Contract C dashboard state, issues, telemetry, and frames."""

    def __init__(
        self,
        run_id: str | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
        raw_run_id = run_id if run_id is not None else f"run-{int(time.time())}-{os.urandom(3).hex()}"
        self.run_id = validate_run_id(raw_run_id)
        self.state_dir = self.cache_dir / "state"
        self.run_dir = self.cache_dir / "runs" / self.run_id
        self.active_run_path = self.state_dir / "active_run.json"
        self.issues_path = self.run_dir / "issues.jsonl"
        self.telemetry_path = self.run_dir / "telemetry.jsonl"
        self.latest_frame_path = self.run_dir / "latest_frame.jpg"
        self.config_path = self.cache_dir / "config.json"

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._dedup_issues: dict[tuple[str, str], IssueRecord] = {}
        self._last_decision_latency_ms: float = 0.0
        self._telemetry_count: int = 0

    def read_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {"selectedTier": "balanced", "executionHost": "auto"}
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"selectedTier": "balanced", "executionHost": "auto"}

    def write_active_run(self, state: ActiveRunState | dict[str, Any]) -> None:
        payload = state.to_dict() if isinstance(state, ActiveRunState) else dict(state)
        with self._lock:
            atomic_write_json(self.active_run_path, payload)

    @classmethod
    def read_active_run(cls, cache_dir: Path | str | None = None) -> dict[str, Any] | None:
        root = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
        path = root / "state" / "active_run.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def save_latest_frame(self, jpeg_bytes: bytes) -> str:
        if not jpeg_bytes:
            return ""
        with self._lock:
            atomic_write_bytes(self.latest_frame_path, jpeg_bytes)
            return str(self.latest_frame_path)

    def set_decision_latency_ms(self, latency_ms: float) -> None:
        with self._lock:
            self._last_decision_latency_ms = float(latency_ms)

    def emit_issue(
        self,
        *,
        category: str,
        severity: str,
        signature: str,
        summary: str,
        t: float = 0.0,
        count: int | None = None,
        frame_path: str | None = None,
        ts: float | None = None,
    ) -> IssueRecord:
        """Deduplicate by (category, signature) and append updated record to issues.jsonl."""
        cat = category if category in VALID_CATEGORIES else "script_error"
        sev = severity if severity in VALID_SEVERITIES else "warning"
        sig = signature.strip() or f"{cat}:{summary[:64]}"
        now = time.time() if ts is None else float(ts)
        fpath = (
            frame_path
            if frame_path is not None
            else (str(self.latest_frame_path) if self.latest_frame_path.exists() else "")
        )

        with self._lock:
            key = (cat, sig)
            existing = self._dedup_issues.get(key)
            if existing is None:
                rec = IssueRecord(
                    ts=now,
                    t=float(t),
                    category=cat,
                    severity=sev,
                    signature=sig,
                    summary=summary,
                    count=max(1, int(count)) if count is not None else 1,
                    framePath=fpath,
                )
                self._dedup_issues[key] = rec
            else:
                if count is not None and int(count) > existing.count:
                    existing.count = int(count)
                else:
                    existing.count += 1
                existing.ts = now
                existing.t = float(t)
                if summary:
                    existing.summary = summary
                # Escalate severity if a worse severity arrives for the same signature.
                rank = {"notice": 0, "warning": 1, "blocker": 2}
                if rank[sev] > rank[existing.severity]:
                    existing.severity = sev
                if fpath:
                    existing.framePath = fpath
                rec = existing

            line = json.dumps(rec.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
            with self.issues_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            return IssueRecord(**rec.to_dict())

    def append_telemetry(
        self,
        data: dict[str, Any],
        *,
        t: float | None = None,
        decision_latency_ms: float | None = None,
        ts: float | None = None,
    ) -> TelemetryRecord:
        now = time.time() if ts is None else float(ts)
        with self._lock:
            dec_ms = (
                float(decision_latency_ms)
                if decision_latency_ms is not None
                else float(data.get("decisionLatencyMs", self._last_decision_latency_ms))
            )
            rec = TelemetryRecord(
                ts=now,
                t=float(t if t is not None else data.get("t", 0.0)),
                fps=float(data.get("fps", 0.0)),
                fps1Low=float(data.get("fps1Low", 0.0)),
                maxHitchMs=float(data.get("maxHitchMs", 0.0)),
                monoUsedMb=float(data.get("monoUsedMb", 0.0)),
                totalAllocMb=float(data.get("totalAllocMb", 0.0)),
                goCount=int(data.get("goCount", 0)),
                gcCount=int(data.get("gcCount", 0)),
                bridgeOverheadMs=float(data.get("bridgeOverheadMs", 0.0)),
                decisionLatencyMs=dec_ms,
            )
            line = json.dumps(rec.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
            with self.telemetry_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            self._telemetry_count += 1
            return rec

    @property
    def unique_issues(self) -> list[IssueRecord]:
        with self._lock:
            return [IssueRecord(**rec.to_dict()) for rec in self._dedup_issues.values()]

    @property
    def has_blockers(self) -> bool:
        with self._lock:
            return any(rec.severity == "blocker" for rec in self._dedup_issues.values())

    @property
    def telemetry_count(self) -> int:
        with self._lock:
            return self._telemetry_count
