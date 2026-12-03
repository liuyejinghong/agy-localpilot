"""15 Hz playtest Runner, Observer thread, async Watcher, Probe, and zero-LLM Regress engine."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .bridge_client import BridgeClient, BridgeError
from .decision_client import DecisionClient, DecisionResult
from .harness import Harness, Option, RegressCase, RegressSuite, Status, Step
from .memory import SashMemory, compute_state_diff
from .state_store import ActiveRunState, IssueRecord, StateStore


def _default_observe(bridge: BridgeClient) -> dict[str, Any]:
    state: dict[str, Any] = {}
    try:
        state["ui"] = bridge.ui_snapshot()
    except BridgeError:
        state["ui"] = {}
    try:
        state["telemetry"] = bridge.telemetry()
    except BridgeError:
        state["telemetry"] = {}
    return state


def _state_fingerprint(state: dict[str, Any], progress_key: Callable[[dict[str, Any]], Any] | None) -> str:
    if progress_key is not None:
        try:
            val = progress_key(state)
            return json.dumps(val, sort_keys=True, default=str)
        except Exception:
            return ""
    # Exclude noisy timing/telemetry fields from default progress comparison.
    filtered = {k: v for k, v in state.items() if k not in ("telemetry", "t", "ts", "frame")}
    try:
        return json.dumps(filtered, sort_keys=True, default=str)
    except TypeError:
        return repr(filtered)


@dataclass
class ActionContext:
    bridge: BridgeClient
    store: StateStore
    step: Step
    option: Option
    started_at: float
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()


@dataclass
class RunResult:
    run_id: str
    status: str
    completed_steps: int
    total_steps: int
    elapsed_sec: float
    stalled: bool = False
    decisions: int = 0
    model_calls: int = 0
    issues: list[IssueRecord] = field(default_factory=list)
    active_run_path: str = ""
    error: str = ""
    memory_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runId": self.run_id,
            "status": self.status,
            "completedSteps": self.completed_steps,
            "totalSteps": self.total_steps,
            "elapsedSec": round(self.elapsed_sec, 3),
            "stalled": self.stalled,
            "decisions": self.decisions,
            "modelCalls": self.model_calls,
            "issues": [i.to_dict() for i in self.issues],
            "activeRunPath": self.active_run_path,
            "error": self.error,
            "memorySummary": self.memory_summary,
        }


@dataclass
class ProbeResult:
    ok: bool
    transport: str
    hello: dict[str, Any] = field(default_factory=dict)
    ui_count: int = 0
    telemetry: dict[str, Any] = field(default_factory=dict)
    frame_bytes: int = 0
    frame_width: int = 0
    frame_height: int = 0
    frame_path: str = ""
    run_id: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegressCaseResult:
    name: str
    title: str
    passed: bool
    elapsed_sec: float
    status: str
    error: str = ""
    blocker_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegressResult:
    suite: str
    run_id: str
    passed: bool
    exit_code: int
    elapsed_sec: float
    cases: list[RegressCaseResult] = field(default_factory=list)
    issues: list[IssueRecord] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "runId": self.run_id,
            "passed": self.passed,
            "exitCode": self.exit_code,
            "elapsedSec": round(self.elapsed_sec, 3),
            "cases": [c.to_dict() for c in self.cases],
            "issues": [i.to_dict() for i in self.issues],
            "error": self.error,
        }


class Watcher:
    """Async multimodal background watcher that never blocks the 15 Hz tick loop."""

    def __init__(
        self,
        *,
        store: StateStore,
        decision_client: DecisionClient | None = None,
        check_fn: Callable[[bytes, dict[str, Any]], list[dict[str, Any]] | None] | None = None,
        prompt: str = "",
        min_interval_sec: float = 4.0,
    ) -> None:
        self.store = store
        self.decision_client = decision_client
        self.check_fn = check_fn
        self.prompt = prompt
        self.min_interval_sec = float(min_interval_sec)

        self._cond = threading.Condition()
        self._pending_frame: tuple[bytes, dict[str, Any], float] | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        self._last_run_at = 0.0
        self.checks_run = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="localpilot-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def submit(self, jpeg_bytes: bytes, state: dict[str, Any], game_t: float = 0.0) -> None:
        """Non-blocking overwrite of the latest frame slot for async inspection."""
        if not jpeg_bytes:
            return
        with self._cond:
            self._pending_frame = (jpeg_bytes, dict(state), float(game_t))
            self._cond.notify()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._pending_frame is None:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                item = self._pending_frame
                self._pending_frame = None

            if item is None:
                continue

            now = time.monotonic()
            if self._last_run_at > 0 and (now - self._last_run_at) < self.min_interval_sec:
                continue
            self._last_run_at = now

            jpeg_bytes, state, game_t = item
            try:
                findings = self._inspect(jpeg_bytes, state)
                self.checks_run += 1
                for item_finding in findings:
                    self.store.emit_issue(
                        category=str(item_finding.get("category", "visual_ui")),
                        severity=str(item_finding.get("severity", "warning")),
                        signature=str(item_finding.get("signature", "watcher:visual")),
                        summary=str(item_finding.get("summary", "Visual anomaly detected")),
                        t=game_t,
                    )
            except Exception:
                # Never crash the background watcher thread.
                pass

    def _inspect(self, jpeg_bytes: bytes, state: dict[str, Any]) -> list[dict[str, Any]]:
        if self.check_fn is not None:
            res = self.check_fn(jpeg_bytes, state)
            return list(res) if res else []

        if self.prompt and self.decision_client is not None and self.decision_client.enabled:
            resp = self.decision_client.decide_raw(
                session_id=f"{self.store.run_id}-watcher",
                static_prefix={"goal": "Visual QA anomaly watch", "instructions": self.prompt},
                state=state,
                images_jpeg=[jpeg_bytes],
                questions={
                    "anomaly": {
                        "type": "choice",
                        "instructions": self.prompt,
                        "criteria": {
                            "ok": "Frame looks normal with no UI overlap, black screen, or visual bug",
                            "visual_ui": "Visible UI overlap, broken HUD, clipping, or black/frozen screen",
                        },
                    }
                },
            )
            answers = resp.get("answers") if isinstance(resp.get("answers"), dict) else {}
            anom = answers.get("anomaly") if isinstance(answers.get("anomaly"), dict) else {}
            if anom.get("choice") == "visual_ui":
                return [
                    {
                        "category": "visual_ui",
                        "severity": "warning",
                        "signature": "watcher:visual_ui",
                        "summary": str(anom.get("reason") or "Multimodal watcher flagged visual/UI issue"),
                    }
                ]
        return []


class Runner:
    """15 Hz playtest execution loop with observer thread, hysteresis, backoff, and stall/resume."""

    COOLDOWN_BASE_SEC = 0.5
    COOLDOWN_MAX_SEC = 8.0

    def __init__(
        self,
        harness: Harness,
        bridge: BridgeClient,
        *,
        decision_client: DecisionClient | None = None,
        state_store: StateStore | None = None,
        watcher: Watcher | None = None,
        on_stall: Callable[[RunResult], None] | None = None,
    ) -> None:
        self.harness = harness
        self.bridge = bridge
        self.decision_client = decision_client or DecisionClient()
        self.store = state_store or StateStore()
        self.watcher = watcher
        self.on_stall = on_stall

        self.bridge.attach_state_store(self.store)

        # Persistent run state across pause/resume (`restart=False`).
        self._started_wall: float = 0.0
        self._elapsed_accum: float = 0.0
        self._episode: int = 1
        self._step_index: int = 0
        self._step_states: list[str] = ["pending"] * len(self.harness.steps)
        self._step_entered: set[int] = set()
        self._step_elapsed: dict[int, float] = {}

        # Option scheduling state.
        self._active_option: Option | None = None
        self._active_ctx: ActionContext | None = None
        self._active_before_state: dict[str, Any] = {}
        self._active_confidence: float = 0.0
        self._fail_counts: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}
        self._last_decision_at: float = 0.0
        self._last_probs: dict[str, float] = {}
        self._tier_info: dict[str, Any] = {}
        self._decisions_count: int = 0
        self._model_calls_count: int = 0

        # SASH dual-timescale memory & reflection state (preserved across restart=False resume).
        self.memory = SashMemory(
            window_size=harness.memory_window,
            max_episodes=harness.memory_max_episodes,
            reflect_interval=harness.reflect_interval,
        )
        self._half_stall_reflected: bool = False

        # Shared observer snapshot.
        self._state_lock = threading.Lock()
        self._latest_state: dict[str, Any] = {}
        self._latest_jpeg: bytes = b""
        self._latest_frame_path: str = ""
        self._observer_stop = threading.Event()
        self._observer_thread: threading.Thread | None = None

    @property
    def cooldown_until(self) -> dict[str, float]:
        return dict(self._cooldown_until)

    @property
    def fail_counts(self) -> dict[str, int]:
        return dict(self._fail_counts)

    def _reset_state(self) -> None:
        self._started_wall = time.time()
        self._elapsed_accum = 0.0
        self._episode = 1
        self._step_index = 0
        self._step_states = ["pending"] * len(self.harness.steps)
        self._step_entered.clear()
        self._step_elapsed.clear()
        self._clear_active_option()
        self._fail_counts.clear()
        self._cooldown_until.clear()
        self._last_decision_at = 0.0
        self._last_probs.clear()
        self._decisions_count = 0
        self._model_calls_count = 0
        self.memory.reset()
        self._half_stall_reflected = False

    def _run_reflection(self, reasons: list[str], phase: str, state: dict[str, Any]) -> None:
        if not self.harness.enable_memory:
            return
        if self.harness.on_reflect is not None:
            try:
                res = self.harness.on_reflect(self.memory.to_dict(), dict(state))
            except Exception:
                res = None
            if isinstance(res, dict) and str(res.get("summary") or "").strip():
                blocker_val: str | None = None
                if "blocker" in res:
                    blocker_val = "" if res["blocker"] is None else str(res["blocker"])
                self.memory.reflect(
                    summary=str(res["summary"]),
                    phase=str(res.get("phase") or phase),
                    next_goal=str(res.get("next_goal") or ""),
                    blocker=blocker_val,
                    dead_ends=res.get("dead_ends") or (),
                    bugs=res.get("bugs") or (),
                    reasons=reasons,
                    keep_recent=0,
                )
                return
        self.memory.auto_reflect(reasons, phase=phase)

    def _record_option_outcome(
        self,
        opt: Option,
        step: Step,
        after_state: dict[str, Any],
        *,
        elapsed_total: float,
        outcome: str,
        progressed: bool,
    ) -> None:
        if not self.harness.enable_memory:
            return
        delta = compute_state_diff(self._active_before_state, after_state)
        _, status = self.memory.record_step(
            opt.name,
            detail=delta,
            t=elapsed_total,
            progressed=progressed,
            outcome=outcome,
        )
        if status.due:
            self._run_reflection(status.reasons, step.name, after_state)

    def _clear_active_option(self) -> None:
        if self._active_ctx is not None:
            self._active_ctx.cancel_event.set()
        self._active_option = None
        self._active_ctx = None
        self._active_before_state = {}
        self._active_confidence = 0.0

    def _get_state_copy(self) -> tuple[dict[str, Any], bytes]:
        with self._state_lock:
            return dict(self._latest_state), self._latest_jpeg

    def _observe_once(self) -> dict[str, Any]:
        fn = self.harness.observe or _default_observe
        state = fn(self.bridge)
        if not isinstance(state, dict):
            state = {"value": state}
        with self._state_lock:
            self._latest_state = dict(state)
        return state

    def _observer_loop(self) -> None:
        obs_interval = 1.0 / max(2.0, min(self.harness.tick_hz, max(self.harness.tempo * 2.0, 4.0)))
        last_frame_at = 0.0
        while not self._observer_stop.is_set():
            t0 = time.monotonic()
            state: dict[str, Any] = {}
            try:
                state = self._observe_once()
            except Exception:
                pass

            now = time.monotonic()
            if self.harness.frame_interval_seconds > 0 and (
                last_frame_at == 0.0 or (now - last_frame_at) >= self.harness.frame_interval_seconds
            ):
                last_frame_at = now
                try:
                    frame = self.bridge.capture()
                    if frame.jpeg:
                        fpath = self.store.save_latest_frame(frame.jpeg)
                        with self._state_lock:
                            self._latest_jpeg = frame.jpeg
                            self._latest_frame_path = fpath
                        if self.watcher is not None:
                            self.watcher.submit(frame.jpeg, state, game_t=frame.t)
                except Exception:
                    pass

            sleep_for = obs_interval - (time.monotonic() - t0)
            if sleep_for > 0:
                self._observer_stop.wait(timeout=sleep_for)

    def _write_active_run(self, status: str, elapsed_sec: float, warmup_stage: str = "ready") -> None:
        steps_payload = [
            {
                "name": step.name,
                "title": step.title,
                "state": self._step_states[idx] if idx < len(self._step_states) else "pending",
            }
            for idx, step in enumerate(self.harness.steps)
        ]
        if self._active_option is not None and self._active_ctx is not None:
            cur_action = {
                "name": self._active_option.name,
                "confidence": round(self._active_confidence, 4),
                "forSec": round(self._active_ctx.elapsed, 3),
            }
        else:
            cur_action = {"name": "", "confidence": 0.0, "forSec": 0.0}

        with self._state_lock:
            frame_path = self._latest_frame_path

        active = ActiveRunState(
            runId=self.store.run_id,
            project=self.harness.project,
            kind=self.harness.kind,
            status=status,
            warmupStage=warmup_stage,
            startedAt=self._started_wall or time.time(),
            budgetSec=self.harness.budget_seconds,
            elapsedSec=round(elapsed_sec, 3),
            episode=self._episode,
            steps=steps_payload,
            currentAction=cur_action,
            tierInfo=self._tier_info,
            latestFramePath=frame_path,
        )
        self.store.write_active_run(active)

    def _apply_quick_failure_backoff(self, option: Option, now: float) -> float:
        count = self._fail_counts.get(option.name, 0) + 1
        self._fail_counts[option.name] = count
        cooldown = min(self.COOLDOWN_MAX_SEC, self.COOLDOWN_BASE_SEC * (2 ** (count - 1)))
        self._cooldown_until[option.name] = now + cooldown
        return cooldown

    def _select_option(
        self,
        step: Step,
        state: dict[str, Any],
        jpeg: bytes,
        now: float,
    ) -> tuple[Option | None, float]:
        eligible = [
            opt
            for opt in step.options
            if now >= self._cooldown_until.get(opt.name, 0.0) and opt.is_eligible(state)
        ]
        if not eligible:
            return None, 0.0

        # Single-option zero-model shortcut.
        if len(eligible) == 1:
            only = eligible[0]
            self._decisions_count += 1
            self._last_probs = {only.name: 1.0}
            return only, 1.0

        # If current option is active, non-interruptible, within max_seconds, and no urgent option exists:
        urgent_opts = [opt for opt in eligible if opt.urgent]
        if (
            self._active_option is not None
            and self._active_ctx is not None
            and self._active_option in eligible
            and not self._active_option.interruptible
            and self._active_ctx.elapsed < self._active_option.max_seconds
            and not any(u.name != self._active_option.name for u in urgent_opts)
        ):
            return self._active_option, self._active_confidence

        criteria = {opt.name: (opt.description or opt.name) for opt in eligible}
        utilities = {opt.name: opt.utility for opt in eligible}
        prefer_util = self.harness.prefer_utility or all(opt.utility is not None for opt in eligible)

        decision_state = dict(state)
        if self.harness.enable_memory and (self.memory.total_steps > 0 or self.memory.episodes):
            decision_state["_memory"] = self.memory.brief(max_episodes=4, max_recent=4)

        result: DecisionResult = self.decision_client.choose(
            session_id=self.store.run_id,
            goal=step.goal or self.harness.goal,
            instructions=self.harness.instructions,
            state=decision_state,
            criteria=criteria,
            utilities=utilities,
            images_jpeg=[jpeg] if jpeg else (),
            prefer_utility=prefer_util,
        )
        self._decisions_count += 1
        if result.model not in ("utility", "shortcut"):
            self._model_calls_count += 1
        self.store.set_decision_latency_ms(result.latency_ms)
        self._tier_info = {
            "tier": result.tier,
            "model": result.model,
            "latencyMs": round(result.latency_ms, 2),
            "prefixCached": result.prefix_cached,
        }
        self._last_probs = dict(result.probabilities)

        by_name = {opt.name: opt for opt in eligible}
        chosen = by_name[result.choice]

        # Hysteresis check: switch_margin=0.25 unless urgent or current expired/ineligible.
        if (
            self._active_option is not None
            and self._active_ctx is not None
            and self._active_option.name in by_name
            and chosen.name != self._active_option.name
            and self._active_ctx.elapsed < self._active_option.max_seconds
        ):
            if not chosen.urgent:
                if not self._active_option.interruptible:
                    return self._active_option, result.probabilities.get(
                        self._active_option.name, self._active_confidence
                    )
                cur_prob = result.probabilities.get(self._active_option.name, 0.0)
                cand_prob = result.probabilities.get(chosen.name, 0.0)
                if (cand_prob - cur_prob) < self.harness.switch_margin:
                    return self._active_option, cur_prob

        return chosen, result.probabilities.get(chosen.name, result.confidence)

    def run(self, *, restart: bool = True) -> RunResult:
        """Run the harness to completion, budget expiry, or stall pause.

        Passing `restart=False` resumes from the exact paused step without resetting progress.
        """
        if restart or self._started_wall == 0.0:
            self._reset_state()
        else:
            # Resume after pause.
            try:
                self.bridge.pause(False)
            except BridgeError:
                pass

        cfg = self.store.read_config()
        health = self.decision_client.health(timeout=0.5)
        if health:
            self._tier_info = {
                "tier": health.get("tier", cfg.get("selectedTier", "unknown")),
                "host": health.get("host", cfg.get("executionHost", "unknown")),
                "model": health.get("model", "unknown"),
                "selectedTier": cfg.get("selectedTier", "balanced"),
                "executionHost": cfg.get("executionHost", "auto"),
            }
            warmup_stage = str(health.get("warmupStage", "ready"))
        else:
            self._tier_info = {
                "tier": "utility",
                "host": "inproc",
                "model": "utility",
                "selectedTier": cfg.get("selectedTier", "balanced"),
                "executionHost": cfg.get("executionHost", "auto"),
            }
            warmup_stage = "ready"

        # Take an initial observation synchronously so tick 0 has real state.
        initial_state = self._observe_once()
        last_fp = _state_fingerprint(initial_state, self.harness.progress_key)

        self._observer_stop.clear()
        self._observer_thread = threading.Thread(
            target=self._observer_loop,
            name="localpilot-observer",
            daemon=True,
        )
        self._observer_thread.start()
        if self.watcher is not None:
            self.watcher.start()

        tick_dt = 1.0 / max(1.0, self.harness.tick_hz)
        decide_dt = 1.0 / max(0.1, self.harness.tempo)
        segment_start = time.monotonic()
        last_progress_at = segment_start
        last_active_write = 0.0
        final_status = "completed"
        stalled = False
        error_msg = ""

        self._write_active_run("running", self._elapsed_accum, warmup_stage=warmup_stage)

        try:
            while self._step_index < len(self.harness.steps):
                tick_start = time.monotonic()
                elapsed_total = self._elapsed_accum + (tick_start - segment_start)

                if elapsed_total >= self.harness.budget_seconds:
                    final_status = "failed"
                    error_msg = f"Run budget exceeded ({self.harness.budget_seconds}s)"
                    self.store.emit_issue(
                        category="flow_stall",
                        severity="blocker",
                        signature="budget:exceeded",
                        summary=error_msg,
                        t=elapsed_total,
                    )
                    break

                step = self.harness.steps[self._step_index]
                if self._step_index not in self._step_entered:
                    self._step_entered.add(self._step_index)
                    self._step_states[self._step_index] = "running"
                    self._step_elapsed.setdefault(self._step_index, 0.0)
                    if step.on_enter is not None:
                        step.on_enter(self.bridge)
                    self._write_active_run("running", elapsed_total)

                state, jpeg = self._get_state_copy()
                fp = _state_fingerprint(state, self.harness.progress_key)
                if fp != last_fp:
                    last_fp = fp
                    last_progress_at = tick_start
                    self._half_stall_reflected = False

                # Check step completion.
                if step.is_done(state):
                    if self.harness.enable_memory and self.memory.steps_since_reflect > 0:
                        self._run_reflection(["phase_shift"], step.name, state)
                    self._step_states[self._step_index] = "done"
                    self._clear_active_option()
                    self._step_index += 1
                    last_progress_at = tick_start
                    self._half_stall_reflected = False
                    self._last_decision_at = 0.0
                    self._write_active_run("running", elapsed_total)
                    continue

                # Check step timeout.
                step_limit = step.max_seconds if step.max_seconds is not None else self.harness.step_seconds
                cur_step_elapsed = self._step_elapsed.get(self._step_index, 0.0)
                if cur_step_elapsed >= step_limit:
                    self._step_states[self._step_index] = "failed"
                    self._clear_active_option()
                    final_status = "failed"
                    error_msg = f"Step '{step.name}' timed out after {step_limit:.1f}s"
                    self.store.emit_issue(
                        category="flow_stall",
                        severity="blocker",
                        signature=f"step_timeout:{step.name}",
                        summary=error_msg,
                        t=elapsed_total,
                    )
                    break

                # Half-stall pre-pause reflection (allows diagnosis/re-goal before hard pause).
                stall_elapsed = tick_start - last_progress_at
                if (
                    self.harness.enable_memory
                    and not self._half_stall_reflected
                    and stall_elapsed >= (self.harness.stall_seconds * 0.5)
                ):
                    self._half_stall_reflected = True
                    self._run_reflection(["no_progress"], step.name, state)

                # Check stall timeout -> pause game and allow resume(restart=False).
                if stall_elapsed >= self.harness.stall_seconds:
                    stalled = True
                    final_status = "paused"
                    self._clear_active_option()
                    stall_summary = (
                        f"No progress in step '{step.name}' for "
                        f"{self.harness.stall_seconds:.1f}s; paused for inspection/resume"
                    )
                    if self.harness.enable_memory:
                        ref_note = self.memory.open_blocker or (
                            self.memory.episodes[-1].summary if self.memory.episodes else ""
                        )
                        if ref_note:
                            stall_summary += f" | reflection: {ref_note}"
                    self.store.emit_issue(
                        category="flow_stall",
                        severity="warning",
                        signature=f"stall:{step.name}",
                        summary=stall_summary,
                        t=elapsed_total,
                    )
                    try:
                        self.bridge.pause(True)
                    except BridgeError:
                        pass
                    break

                # Decision cadence or immediate decision if no active option.
                need_decide = (
                    self._active_option is None
                    or (tick_start - self._last_decision_at) >= decide_dt
                    or (
                        self._active_ctx is not None
                        and self._active_ctx.elapsed >= self._active_option.max_seconds
                    )
                )
                if need_decide:
                    self._last_decision_at = tick_start
                    chosen, confidence = self._select_option(step, state, jpeg, tick_start)
                    if chosen is None:
                        self._clear_active_option()
                    elif self._active_option is None or chosen.name != self._active_option.name:
                        self._clear_active_option()
                        self._active_option = chosen
                        self._active_ctx = ActionContext(
                            bridge=self.bridge,
                            store=self.store,
                            step=step,
                            option=chosen,
                            started_at=tick_start,
                        )
                        self._active_before_state = dict(state)
                        self._active_confidence = confidence
                    else:
                        self._active_confidence = confidence

                # Execute one tick of active option.
                if self._active_option is not None and self._active_ctx is not None:
                    opt = self._active_option
                    ctx = self._active_ctx
                    outcome: Any = Status.RUNNING
                    raised: Exception | None = None
                    try:
                        outcome = opt.act(ctx, state)
                    except Exception as exc:
                        raised = exc
                        outcome = Status.FAILED

                    now_after = time.monotonic()
                    if raised is not None or outcome in (Status.FAILED, False):
                        if raised is not None:
                            self.store.emit_issue(
                                category="script_error",
                                severity="warning",
                                signature=f"option_exception:{opt.name}:{type(raised).__name__}",
                                summary=f"Option '{opt.name}' raised {type(raised).__name__}: {raised}",
                                t=elapsed_total,
                            )
                        if ctx.elapsed <= opt.quick_fail_seconds:
                            self._apply_quick_failure_backoff(opt, now_after)
                        self._record_option_outcome(
                            opt, step, state, elapsed_total=elapsed_total, outcome="failed", progressed=False
                        )
                        self._clear_active_option()
                        self._last_decision_at = 0.0
                    elif outcome in (Status.DONE, True):
                        after_state = self._observe_once()
                        after_fp = _state_fingerprint(after_state, self.harness.progress_key)
                        effect_ok = True
                        if opt.effect is not None:
                            try:
                                effect_ok = bool(opt.effect(self._active_before_state, after_state))
                            except Exception:
                                effect_ok = False
                        progressed = False
                        if not effect_ok:
                            if ctx.elapsed <= opt.quick_fail_seconds:
                                self._apply_quick_failure_backoff(opt, now_after)
                        else:
                            self._fail_counts.pop(opt.name, None)
                            self._cooldown_until.pop(opt.name, None)
                            if after_fp != last_fp or opt.effect is not None:
                                last_fp = after_fp
                                last_progress_at = now_after
                                self._half_stall_reflected = False
                                progressed = True
                        self._record_option_outcome(
                            opt,
                            step,
                            after_state,
                            elapsed_total=elapsed_total,
                            outcome="done" if progressed else "no_effect",
                            progressed=progressed,
                        )
                        self._clear_active_option()
                        self._last_decision_at = 0.0
                    elif ctx.elapsed >= opt.max_seconds:
                        self._record_option_outcome(
                            opt, step, state, elapsed_total=elapsed_total, outcome="timeout", progressed=False
                        )
                        self._clear_active_option()
                        self._last_decision_at = 0.0

                if (tick_start - last_active_write) >= 0.5:
                    last_active_write = tick_start
                    self._write_active_run("running", elapsed_total)

                loop_elapsed = time.monotonic() - tick_start
                self._step_elapsed[self._step_index] = cur_step_elapsed + max(loop_elapsed, tick_dt)
                sleep_for = tick_dt - loop_elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            self._elapsed_accum += time.monotonic() - segment_start
            self._observer_stop.set()
            if self._observer_thread is not None:
                self._observer_thread.join(timeout=2.0)
                self._observer_thread = None
            if self.watcher is not None:
                self.watcher.stop()
            self._write_active_run(final_status, self._elapsed_accum)

        completed = sum(1 for st in self._step_states if st == "done")
        unique_issues = self.store.unique_issues
        if final_status == "completed" and self.harness.fail_on_blocker:
            blockers = [iss for iss in unique_issues if iss.severity == "blocker"]
            if blockers:
                final_status = "failed"
                error_msg = f"Blocker findings detected ({len(blockers)}): {blockers[0].summary}"
                self._write_active_run(final_status, self._elapsed_accum)
        result = RunResult(
            run_id=self.store.run_id,
            status=final_status,
            completed_steps=completed,
            total_steps=len(self.harness.steps),
            elapsed_sec=self._elapsed_accum,
            stalled=stalled,
            decisions=self._decisions_count,
            model_calls=self._model_calls_count,
            issues=unique_issues,
            active_run_path=str(self.store.active_run_path),
            error=error_msg,
            memory_summary=self.memory.brief() if self.harness.enable_memory else {},
        )
        if stalled and self.on_stall is not None:
            self.on_stall(result)
        return result


def run_probe(
    bridge: BridgeClient,
    *,
    project: str = "",
    state_store: StateStore | None = None,
    out_frame: Path | str | None = None,
    kind: str = "probe",
    budget_sec: float = 10.0,
) -> ProbeResult:
    """Connect and probe Unity bridge health, UI snapshot, telemetry, and raw JPEG capture."""
    store = state_store or StateStore()
    started = time.time()
    try:
        if not bridge.connected:
            bridge.connect()
        bridge.attach_state_store(store)
        hello = bridge.hello()
        ui = bridge.ui_snapshot()
        telem = bridge.telemetry()
        frame = bridge.capture()

        cache_frame_path = ""
        result_frame_path = ""
        if frame.jpeg:
            cache_frame_path = store.save_latest_frame(frame.jpeg)
            result_frame_path = cache_frame_path
            if out_frame is not None:
                target = Path(out_frame).expanduser()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(frame.jpeg)
                result_frame_path = str(target)

        if telem:
            store.append_telemetry(telem)

        elements = ui.get("elements") if isinstance(ui, dict) else []
        ui_count = len(elements) if isinstance(elements, list) else 0

        store.write_active_run(
            ActiveRunState(
                runId=store.run_id,
                project=project,
                kind=kind or "probe",
                status="completed",
                warmupStage="ready",
                startedAt=started,
                budgetSec=float(budget_sec),
                elapsedSec=round(time.time() - started, 3),
                episode=1,
                steps=[{"name": "probe", "title": "Bridge Probe", "state": "done"}],
                currentAction={"name": "probe", "confidence": 1.0, "forSec": 0.0},
                tierInfo={"tier": "utility", "host": "inproc", "model": "probe"},
                latestFramePath=cache_frame_path,
            )
        )
        return ProbeResult(
            ok=True,
            transport=bridge.transport,
            hello=hello,
            ui_count=ui_count,
            telemetry=telem,
            frame_bytes=len(frame.jpeg),
            frame_width=frame.width,
            frame_height=frame.height,
            frame_path=result_frame_path,
            run_id=store.run_id,
        )
    except Exception as exc:
        return ProbeResult(
            ok=False,
            transport=bridge.transport,
            run_id=store.run_id,
            error=str(exc),
        )


def run_regress(
    suite: RegressSuite,
    bridge: BridgeClient,
    *,
    state_store: StateStore | None = None,
    name_filter: str | None = None,
    kind: str = "regress",
    budget_sec: float | None = None,
) -> RegressResult:
    """Zero-LLM deterministic regression runner with standard exit codes (0=pass, 1=fail, 2=setup)."""
    store = state_store or StateStore()
    started = time.monotonic()
    started_wall = time.time()

    try:
        if not bridge.connected:
            bridge.connect()
        bridge.attach_state_store(store)
    except Exception as exc:
        return RegressResult(
            suite=suite.name,
            run_id=store.run_id,
            passed=False,
            exit_code=2,
            elapsed_sec=time.monotonic() - started,
            error=f"Bridge connection failed: {exc}",
        )

    selected = [
        c for c in suite.cases if not name_filter or name_filter.lower() in c.name.lower()
    ]
    step_states = [{"name": c.name, "title": c.title, "state": "pending"} for c in selected]
    zero_llm_client = DecisionClient(enabled=False)

    def _sync_active(status: str, current_name: str = "") -> None:
        store.write_active_run(
            ActiveRunState(
                runId=store.run_id,
                project=suite.project,
                kind=kind or "regress",
                status=status,
                warmupStage="ready",
                startedAt=started_wall,
                budgetSec=float(budget_sec) if budget_sec is not None else (sum(c.max_seconds for c in selected) or 60.0),
                elapsedSec=round(time.monotonic() - started, 3),
                episode=1,
                steps=list(step_states),
                currentAction={"name": current_name, "confidence": 1.0, "forSec": 0.0},
                tierInfo={"tier": "utility", "host": "inproc", "model": "zero-llm"},
                latestFramePath=str(store.latest_frame_path) if store.latest_frame_path.exists() else "",
            )
        )

    _sync_active("running")
    case_results: list[RegressCaseResult] = []

    for idx, case in enumerate(selected):
        step_states[idx]["state"] = "running"
        _sync_active("running", case.name)
        c_start = time.monotonic()
        before_blockers = sum(1 for i in store.unique_issues if i.severity == "blocker")
        passed = False
        status = "failed"
        err = ""

        try:
            if case.harness is not None:
                case.harness.kind = "regress"
                case.harness.prefer_utility = True
                case.harness.budget_seconds = min(case.harness.budget_seconds, case.max_seconds)
                runner = Runner(
                    case.harness,
                    bridge,
                    decision_client=zero_llm_client,
                    state_store=store,
                )
                res = runner.run(restart=True)
                passed = res.status == "completed"
                status = res.status
                err = res.error
            elif case.run is not None:
                out = case.run(bridge, store)
                if out is False or out == Status.FAILED:
                    passed = False
                    status = "failed"
                    err = "Case returned False/FAILED"
                else:
                    passed = True
                    status = "done"
            else:
                passed = False
                status = "failed"
                err = "RegressCase has neither 'run' nor 'harness'"
        except Exception as exc:
            passed = False
            status = "failed"
            err = f"{type(exc).__name__}: {exc}"
            store.emit_issue(
                category="script_error",
                severity="blocker",
                signature=f"regress:{case.name}:{type(exc).__name__}",
                summary=err,
                t=time.monotonic() - started,
            )

        after_blockers = sum(1 for i in store.unique_issues if i.severity == "blocker")
        new_blockers = max(0, after_blockers - before_blockers)
        if suite.fail_on_blocker and new_blockers > 0:
            passed = False
            status = "failed"
            if not err:
                err = f"{new_blockers} blocker issue(s) emitted"

        step_states[idx]["state"] = "done" if passed else "failed"
        case_results.append(
            RegressCaseResult(
                name=case.name,
                title=case.title,
                passed=passed,
                elapsed_sec=round(time.monotonic() - c_start, 3),
                status=status,
                error=err,
                blocker_count=new_blockers,
            )
        )

    all_passed = all(c.passed for c in case_results) and (
        not suite.fail_on_blocker or not store.has_blockers
    )
    exit_code = 0 if all_passed else 1
    _sync_active("completed" if all_passed else "failed")

    return RegressResult(
        suite=suite.name,
        run_id=store.run_id,
        passed=all_passed,
        exit_code=exit_code,
        elapsed_sec=time.monotonic() - started,
        cases=case_results,
        issues=store.unique_issues,
    )
