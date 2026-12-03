"""Declarative playtest Harness, Step, Option, Status, and RegressSuite definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Status(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    STALLED = "stalled"
    PAUSED = "paused"


@dataclass
class Option:
    """A macro action selectable by the playtest runner."""

    name: str
    act: Callable[[Any, dict[str, Any]], Any]
    description: str = ""
    can_run: Callable[[dict[str, Any]], bool] | None = None
    utility: Callable[[dict[str, Any]], float] | None = None
    effect: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None
    interruptible: bool = True
    urgent: bool = False
    max_seconds: float = 30.0
    quick_fail_seconds: float = 2.0

    def is_eligible(self, state: dict[str, Any]) -> bool:
        if self.can_run is None:
            return True
        try:
            return bool(self.can_run(state))
        except Exception:
            return False


@dataclass
class Step:
    """One ordered stage in a playtest Harness."""

    name: str
    title: str
    options: list[Option] = field(default_factory=list)
    goal: str = ""
    done: Callable[[dict[str, Any]], bool] | None = None
    max_seconds: float | None = None
    on_enter: Callable[[Any], None] | None = None

    def is_done(self, state: dict[str, Any]) -> bool:
        if self.done is None:
            return False
        try:
            return bool(self.done(state))
        except Exception:
            return False


@dataclass
class Harness:
    """Top-level playtest specification."""

    goal: str
    steps: list[Step] = field(default_factory=list)
    options: list[Option] = field(default_factory=list)
    observe: Callable[[Any], dict[str, Any]] | None = None
    instructions: str = ""
    tempo: float = 1.2
    tick_hz: float = 15.0
    switch_margin: float = 0.25
    stall_seconds: float = 45.0
    step_seconds: float = 150.0
    budget_seconds: float = 600.0
    frame_interval_seconds: float = 4.0
    kind: str = "goal"
    project: str = ""
    progress_key: Callable[[dict[str, Any]], Any] | None = None
    prefer_utility: bool = False
    fail_on_blocker: bool = False
    enable_memory: bool = True
    memory_window: int = 6
    memory_max_episodes: int = 16
    reflect_interval: int = 12
    on_reflect: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None

    def __post_init__(self) -> None:
        if not self.steps and self.options:
            self.steps = [
                Step(
                    name="main",
                    title=self.goal[:60] or "Main Goal",
                    goal=self.goal,
                    options=list(self.options),
                )
            ]


@dataclass
class RegressCase:
    """Single deterministic zero-LLM regression test case."""

    name: str
    title: str = ""
    run: Callable[[Any, Any], Any] | None = None
    harness: Harness | None = None
    max_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not self.title:
            self.title = self.name


@dataclass
class RegressSuite:
    """Collection of zero-LLM regression cases."""

    name: str
    cases: list[RegressCase] = field(default_factory=list)
    project: str = ""
    fail_on_blocker: bool = True
