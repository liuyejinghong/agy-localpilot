"""SASH (Sliding-And-Sawtooth Hybrid) dual-timescale memory & adaptive reflection gate.

Pure Python standard library (zero extra RAM/GPU overhead):
- Short-term sliding window (`recent`, bounded to `window_size`) holds step-level observations.
- Long-term episodic ledger (`episodes`, bounded to `max_episodes`) folds digested windows into
  compact causal summaries via sawtooth compression.
- Adaptive reflection gate fires on 4 conditions: `periodic`, `no_progress`, `oscillation`,
  and `phase_shift`, preventing zero-change hallucinations and dead-end loops.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .state_store import atomic_write_json

PASSIVE_ACTIONS = frozenset({"look", "sweep"})


def _short_repr(val: Any, max_len: int = 24) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return f"{val:.2f}" if isinstance(val, float) else str(val)
    if isinstance(val, str):
        return val if len(val) <= max_len else val[: max_len - 1] + "…"
    if isinstance(val, (list, tuple, set)):
        return f"len={len(val)}"
    if isinstance(val, dict):
        return f"keys={len(val)}"
    s = str(val)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def compute_state_diff(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    max_keys: int = 6,
) -> str:
    """Summarize key differences between two observed state dicts in a compact string."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return ""
    changes: list[str] = []
    all_keys = sorted((set(before.keys()) | set(after.keys())) - {k for k in (set(before) | set(after)) if str(k).startswith("_")})
    for k in all_keys:
        if len(changes) >= max_keys:
            break
        in_b = k in before
        in_a = k in after
        if not in_b:
            changes.append(f"+{k}:{_short_repr(after[k])}")
            continue
        if not in_a:
            changes.append(f"-{k}")
            continue
        vb, va = before[k], after[k]
        if vb == va:
            continue
        if isinstance(vb, (list, tuple)) and isinstance(va, (list, tuple)):
            if len(vb) != len(va):
                changes.append(f"{k}:len {len(vb)}->{len(va)}")
            else:
                changes.append(f"{k}:changed")
        elif isinstance(vb, dict) and isinstance(va, dict):
            if len(vb) != len(va):
                changes.append(f"{k}:keys {len(vb)}->{len(va)}")
            else:
                changes.append(f"{k}:changed")
        else:
            changes.append(f"{k}:{_short_repr(vb)}->{_short_repr(va)}")
    return ", ".join(changes)


@dataclass
class MemoryStep:
    step: int
    t: float
    action: str
    detail: str = ""
    changed_pct: float | None = None
    progressed: bool | None = None
    outcome: str = "ok"
    grid_xy: tuple[int, int] | None = None
    frame_path: str = ""
    expectation: str = ""
    contradiction: str = ""
    idle_wait_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.grid_xy is not None:
            d["grid_xy"] = [int(self.grid_xy[0]), int(self.grid_xy[1])]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryStep:
        gxy = data.get("grid_xy")
        parsed_xy = (int(gxy[0]), int(gxy[1])) if isinstance(gxy, (list, tuple)) and len(gxy) == 2 else None
        cp = data.get("changed_pct")
        prog = data.get("progressed")
        return cls(
            step=int(data.get("step", 0)),
            t=float(data.get("t", 0.0)),
            action=str(data.get("action", "")),
            detail=str(data.get("detail", "")),
            changed_pct=float(cp) if cp is not None else None,
            progressed=bool(prog) if prog is not None else None,
            outcome=str(data.get("outcome", "ok")),
            grid_xy=parsed_xy,
            frame_path=str(data.get("frame_path", "")),
            expectation=str(data.get("expectation", "")),
            contradiction=str(data.get("contradiction", "")),
            idle_wait_sec=float(data.get("idle_wait_sec", 0.0) or 0.0),
        )


@dataclass
class MemoryEpisode:
    episode_id: int
    step_start: int
    step_end: int
    phase: str
    summary: str
    dead_ends: list[str] = field(default_factory=list)
    open_blocker: str = ""
    next_goal: str = ""
    reasons: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)
    contradictions: list[str] = field(default_factory=list)
    idle_wait_sec: float = 0.0
    boredom_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEpisode:
        return cls(
            episode_id=int(data.get("episode_id", 0)),
            step_start=int(data.get("step_start", 0)),
            step_end=int(data.get("step_end", 0)),
            phase=str(data.get("phase", "")),
            summary=str(data.get("summary", "")),
            dead_ends=[str(x) for x in (data.get("dead_ends") or [])],
            open_blocker=str(data.get("open_blocker", "")),
            next_goal=str(data.get("next_goal", "")),
            reasons=[str(x) for x in (data.get("reasons") or [])],
            ts=float(data.get("ts", 0.0)),
            contradictions=[str(x) for x in (data.get("contradictions") or [])],
            idle_wait_sec=float(data.get("idle_wait_sec", 0.0) or 0.0),
            boredom_note=str(data.get("boredom_note", "")),
        )


@dataclass
class ReflectionStatus:
    due: bool
    reasons: list[str] = field(default_factory=list)
    steps_since_reflect: int = 0
    no_progress_streak: int = 0
    repeated_target: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "due": self.due,
            "reasons": list(self.reasons),
            "stepsSinceReflect": self.steps_since_reflect,
            "noProgressStreak": self.no_progress_streak,
            "repeatedTarget": self.repeated_target,
        }


class SashMemory:
    """Two-timescale Sliding-And-Sawtooth Hybrid memory with adaptive reflection triggers."""

    def __init__(
        self,
        *,
        window_size: int = 6,
        max_episodes: int = 16,
        reflect_interval: int = 8,
        no_progress_threshold: int = 3,
        oscillation_threshold: int = 3,
        phase_shift_diff_pct: float = 25.0,
        phase_shift_min_steps: int = 2,
        max_dead_ends: int = 20,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.max_episodes = max(1, int(max_episodes))
        self.reflect_interval = max(0, int(reflect_interval))
        self.no_progress_threshold = max(0, int(no_progress_threshold))
        self.oscillation_threshold = max(2, int(oscillation_threshold))
        self.phase_shift_diff_pct = float(phase_shift_diff_pct)
        self.phase_shift_min_steps = max(1, int(phase_shift_min_steps))
        self.max_dead_ends = max(1, int(max_dead_ends))

        self.total_steps: int = 0
        self.steps_since_reflect: int = 0
        self.no_progress_streak: int = 0
        self.last_reflect_step: int = 0
        self.current_phase: str = ""
        self.current_goal: str = ""
        self.open_blocker: str = ""
        self.episodes: list[MemoryEpisode] = []
        self.recent: list[MemoryStep] = []
        self.dead_ends: list[str] = []
        self.bugs: list[dict[str, Any]] = []
        self.contradictions: list[dict[str, Any]] = []
        self.total_idle_wait_sec: float = 0.0

    def reset(self) -> None:
        self.total_steps = 0
        self.steps_since_reflect = 0
        self.no_progress_streak = 0
        self.last_reflect_step = 0
        self.current_phase = ""
        self.current_goal = ""
        self.open_blocker = ""
        self.episodes.clear()
        self.recent.clear()
        self.dead_ends.clear()
        self.bugs.clear()
        self.contradictions.clear()
        self.total_idle_wait_sec = 0.0

    def _record_contradictions(self, items: Sequence[str]) -> list[str]:
        now = time.time()
        existing = {str(c.get("summary", "")).strip().lower() for c in self.contradictions}
        added: list[str] = []
        for raw in items:
            cleaned = str(raw or "").strip()
            if not cleaned:
                continue
            added.append(cleaned)
            if cleaned.lower() not in existing:
                existing.add(cleaned.lower())
                self.contradictions.append(
                    {
                        "step": self.total_steps,
                        "phase": self.current_phase,
                        "summary": cleaned,
                        "ts": round(now, 3),
                    }
                )
        return added

    def record_step(
        self,
        action: str,
        detail: str = "",
        *,
        t: float = 0.0,
        changed_pct: float | None = None,
        progressed: bool | None = None,
        outcome: str = "ok",
        grid_xy: tuple[int, int] | None = None,
        frame_path: str = "",
        phase_shifted: bool = False,
        expectation: str = "",
        contradiction: str = "",
        idle_wait_sec: float = 0.0,
    ) -> tuple[MemoryStep, ReflectionStatus]:
        self.total_steps += 1
        self.steps_since_reflect += 1

        norm_action = str(action or "").strip()
        if progressed is None and norm_action != "look" and changed_pct is not None:
            progressed = float(changed_pct) >= 0.5

        if norm_action != "look":
            if progressed is False:
                self.no_progress_streak += 1
            elif progressed is True:
                self.no_progress_streak = 0

        wait_s = max(0.0, float(idle_wait_sec or 0.0))
        if wait_s > 0.0:
            self.total_idle_wait_sec = round(self.total_idle_wait_sec + wait_s, 3)

        clean_contra = str(contradiction or "").strip()
        if clean_contra:
            self._record_contradictions((clean_contra,))

        entry = MemoryStep(
            step=self.total_steps,
            t=round(float(t), 3),
            action=norm_action,
            detail=str(detail or ""),
            changed_pct=round(float(changed_pct), 2) if changed_pct is not None else None,
            progressed=progressed,
            outcome=str(outcome or "ok"),
            grid_xy=(int(grid_xy[0]), int(grid_xy[1])) if grid_xy is not None else None,
            frame_path=str(frame_path or ""),
            expectation=str(expectation or "").strip(),
            contradiction=clean_contra,
            idle_wait_sec=round(wait_s, 3),
        )
        self.recent.append(entry)
        if len(self.recent) > self.window_size:
            self.recent = self.recent[-self.window_size :]

        status = self.check_reflection(phase_shifted=phase_shifted)
        return entry, status

    def _detect_oscillation(self) -> str:
        active = [
            s for s in self.recent
            if s.step > self.last_reflect_step and s.action not in PASSIVE_ACTIONS
        ]
        if len(active) < self.oscillation_threshold:
            return ""

        # 1) Exact (action, detail) repetition
        exact_counts: Counter[tuple[str, str]] = Counter((s.action, s.detail) for s in active)
        top_key, top_cnt = exact_counts.most_common(1)[0]
        if top_cnt >= self.oscillation_threshold:
            return f"{top_key[0]}({top_key[1]})" if top_key[1] else top_key[0]

        # 2) Spatial coordinate clustering (grid_xy within Euclidean distance < 25)
        with_xy = [s for s in active if s.grid_xy is not None]
        for s in with_xy:
            sx, sy = s.grid_xy  # type: ignore[misc]
            cluster = [
                o for o in with_xy
                if o.action == s.action
                and math.hypot(o.grid_xy[0] - sx, o.grid_xy[1] - sy) < 25.0  # type: ignore[index]
            ]
            if len(cluster) >= self.oscillation_threshold:
                return f"{s.action}@({sx},{sy})"

        # 3) Alternating A -> B -> A -> B pattern
        if len(active) >= 4:
            sig = [(s.action, s.detail) for s in active[-4:]]
            if sig[0] == sig[2] and sig[1] == sig[3] and sig[0] != sig[1]:
                a = f"{sig[0][0]}({sig[0][1]})" if sig[0][1] else sig[0][0]
                b = f"{sig[1][0]}({sig[1][1]})" if sig[1][1] else sig[1][0]
                return f"{a}<->{b}"

        return ""

    def check_reflection(self, *, phase_shifted: bool = False) -> ReflectionStatus:
        reasons: list[str] = []
        if self.reflect_interval > 0 and self.steps_since_reflect >= self.reflect_interval:
            reasons.append("periodic")
        if self.no_progress_threshold > 0 and self.no_progress_streak >= self.no_progress_threshold:
            reasons.append("no_progress")

        repeated = self._detect_oscillation()
        if repeated:
            reasons.append("oscillation")

        latest = self.recent[-1] if self.recent else None
        visual_shift = (
            latest is not None
            and latest.step > self.last_reflect_step
            and self.steps_since_reflect >= self.phase_shift_min_steps
            and self.total_steps > 1
            and latest.changed_pct is not None
            and latest.changed_pct >= self.phase_shift_diff_pct
        )
        if phase_shifted or visual_shift:
            reasons.append("phase_shift")

        return ReflectionStatus(
            due=bool(reasons),
            reasons=reasons,
            steps_since_reflect=self.steps_since_reflect,
            no_progress_streak=self.no_progress_streak,
            repeated_target=repeated,
        )

    def reflect(
        self,
        *,
        summary: str,
        phase: str = "",
        next_goal: str = "",
        blocker: str | None = None,
        dead_ends: Sequence[str] = (),
        bugs: Sequence[str] = (),
        reasons: Sequence[str] = (),
        keep_recent: int = 1,
        contradictions: Sequence[str] = (),
        idle_wait_sec: float = 0.0,
        boredom_note: str = "",
    ) -> MemoryEpisode:
        """Sawtooth fold: compress digested sliding window into one Episode and reset counters."""
        unfolded = [s for s in self.recent if s.step > self.last_reflect_step]
        step_start = unfolded[0].step if unfolded else max(1, self.last_reflect_step + 1 if self.total_steps > self.last_reflect_step else self.total_steps)
        step_end = self.total_steps

        if phase:
            self.current_phase = str(phase).strip()
        if next_goal:
            self.current_goal = str(next_goal).strip()
        if blocker is not None:
            self.open_blocker = str(blocker).strip()

        clean_dead_ends = [str(d).strip() for d in dead_ends if str(d).strip()]
        for d in clean_dead_ends:
            if d not in self.dead_ends:
                self.dead_ends.append(d)
        if len(self.dead_ends) > self.max_dead_ends:
            self.dead_ends = self.dead_ends[-self.max_dead_ends :]

        now = time.time()
        existing_bugs = {str(b.get("summary", "")).strip().lower() for b in self.bugs}
        for bug_text in bugs:
            cleaned = str(bug_text).strip()
            if cleaned and cleaned.lower() not in existing_bugs:
                existing_bugs.add(cleaned.lower())
                self.bugs.append(
                    {
                        "step": self.total_steps,
                        "phase": self.current_phase,
                        "summary": cleaned,
                        "ts": round(now, 3),
                    }
                )

        step_contradictions = [s.contradiction for s in unfolded if s.contradiction]
        clean_contradictions = self._record_contradictions([*step_contradictions, *contradictions])
        wait_s = max(0.0, float(idle_wait_sec or 0.0))
        if wait_s > 0.0:
            self.total_idle_wait_sec = round(self.total_idle_wait_sec + wait_s, 3)

        next_ep_id = (self.episodes[-1].episode_id + 1) if self.episodes else 1
        ep = MemoryEpisode(
            episode_id=next_ep_id,
            step_start=step_start,
            step_end=step_end,
            phase=self.current_phase,
            summary=str(summary).strip(),
            dead_ends=clean_dead_ends,
            open_blocker=self.open_blocker,
            next_goal=self.current_goal,
            reasons=[str(r) for r in reasons] if reasons else ["manual"],
            ts=round(now, 3),
            contradictions=clean_contradictions,
            idle_wait_sec=round(wait_s, 3),
            boredom_note=str(boredom_note or "").strip(),
        )
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            self.episodes = self.episodes[-self.max_episodes :]

        keep = max(0, int(keep_recent))
        self.recent = self.recent[-keep:] if keep > 0 else []
        self.last_reflect_step = self.total_steps
        self.steps_since_reflect = 0
        self.no_progress_streak = 0
        return ep

    def auto_reflect(
        self,
        reasons: Sequence[str] = (),
        *,
        phase: str = "",
    ) -> MemoryEpisode:
        """Deterministic zero-LLM reflection fold for Runner / fallback paths."""
        unfolded = [s for s in self.recent if s.step > self.last_reflect_step]
        action_outcomes: Counter[tuple[str, str]] = Counter((s.action, s.outcome) for s in unfolded)
        fail_counts: Counter[str] = Counter(
            s.action for s in unfolded if s.outcome in ("failed", "no_effect", "timeout") or s.progressed is False
        )
        new_dead_ends = [act for act, cnt in fail_counts.items() if cnt >= 2]
        parts = [f"{act}({out})x{cnt}" for (act, out), cnt in action_outcomes.most_common(4)]
        phase_label = phase or self.current_phase or "run"
        reason_str = ",".join(reasons) if reasons else "auto"
        summary = f"[{phase_label}|{reason_str}] " + (", ".join(parts) if parts else "no actions recorded")
        if new_dead_ends:
            summary += f"; dead_ends={','.join(new_dead_ends)}"
        blocker: str | None = None
        if "no_progress" in reasons:
            blocker = f"no_progress in {phase_label}" + (f" (stuck on {','.join(new_dead_ends)})" if new_dead_ends else "")
        elif "phase_shift" in reasons:
            blocker = ""
        return self.reflect(
            summary=summary,
            phase=phase_label,
            blocker=blocker,
            dead_ends=new_dead_ends,
            reasons=reasons or ["auto"],
            keep_recent=0,
        )

    def brief(self, *, max_episodes: int = 4, max_recent: int = 4) -> dict[str, Any]:
        out: dict[str, Any] = {
            "totalSteps": self.total_steps,
            "episodeCount": len(self.episodes),
            "stepsSinceReflect": self.steps_since_reflect,
            "noProgressStreak": self.no_progress_streak,
            "phase": self.current_phase,
            "nextGoal": self.current_goal,
            "openBlocker": self.open_blocker,
            "deadEnds": list(self.dead_ends[-6:]),
            "episodes": [
                {
                    "id": e.episode_id,
                    "steps": f"{e.step_start}-{e.step_end}",
                    "phase": e.phase,
                    "summary": e.summary,
                }
                for e in self.episodes[-max_episodes:]
            ],
            "recent": [
                {
                    "step": s.step,
                    "action": s.action,
                    "detail": s.detail,
                    "changedPct": s.changed_pct,
                    "outcome": s.outcome,
                }
                for s in self.recent[-max_recent:]
            ],
        }
        if self.contradictions:
            out["contradictions"] = [str(c.get("summary", ""))[:80] for c in self.contradictions[-3:]]
        if self.total_idle_wait_sec > 0.0:
            out["totalIdleWaitSec"] = round(self.total_idle_wait_sec, 1)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "config": {
                "window_size": self.window_size,
                "max_episodes": self.max_episodes,
                "reflect_interval": self.reflect_interval,
                "no_progress_threshold": self.no_progress_threshold,
                "oscillation_threshold": self.oscillation_threshold,
                "phase_shift_diff_pct": self.phase_shift_diff_pct,
                "phase_shift_min_steps": self.phase_shift_min_steps,
                "max_dead_ends": self.max_dead_ends,
            },
            "total_steps": self.total_steps,
            "steps_since_reflect": self.steps_since_reflect,
            "no_progress_streak": self.no_progress_streak,
            "last_reflect_step": self.last_reflect_step,
            "current_phase": self.current_phase,
            "current_goal": self.current_goal,
            "open_blocker": self.open_blocker,
            "dead_ends": list(self.dead_ends),
            "bugs": list(self.bugs),
            "contradictions": list(self.contradictions),
            "total_idle_wait_sec": round(self.total_idle_wait_sec, 3),
            "episodes": [e.to_dict() for e in self.episodes],
            "recent": [s.to_dict() for s in self.recent],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SashMemory:
        cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
        mem = cls(
            window_size=int(cfg.get("window_size", 6)),
            max_episodes=int(cfg.get("max_episodes", 16)),
            reflect_interval=int(cfg.get("reflect_interval", 8)),
            no_progress_threshold=int(cfg.get("no_progress_threshold", 3)),
            oscillation_threshold=int(cfg.get("oscillation_threshold", 3)),
            phase_shift_diff_pct=float(cfg.get("phase_shift_diff_pct", 25.0)),
            phase_shift_min_steps=int(cfg.get("phase_shift_min_steps", 2)),
            max_dead_ends=int(cfg.get("max_dead_ends", 20)),
        )
        mem.total_steps = int(data.get("total_steps", 0))
        mem.steps_since_reflect = int(data.get("steps_since_reflect", 0))
        mem.no_progress_streak = int(data.get("no_progress_streak", 0))
        mem.last_reflect_step = int(data.get("last_reflect_step", 0))
        mem.current_phase = str(data.get("current_phase", ""))
        mem.current_goal = str(data.get("current_goal", ""))
        mem.open_blocker = str(data.get("open_blocker", ""))
        mem.dead_ends = [str(x) for x in (data.get("dead_ends") or [])]
        mem.bugs = [dict(b) for b in (data.get("bugs") or []) if isinstance(b, dict)]
        mem.contradictions = [dict(c) for c in (data.get("contradictions") or []) if isinstance(c, dict)]
        mem.total_idle_wait_sec = float(data.get("total_idle_wait_sec", 0.0) or 0.0)
        mem.episodes = [MemoryEpisode.from_dict(e) for e in (data.get("episodes") or []) if isinstance(e, dict)]
        mem.recent = [MemoryStep.from_dict(s) for s in (data.get("recent") or []) if isinstance(s, dict)]
        return mem

    def save(self, path: Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path, **defaults: Any) -> SashMemory:
        if not path.exists():
            return cls(**defaults)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return cls.from_dict(raw)
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        return cls(**defaults)

    @staticmethod
    def append_journal(journal_path: Path, event: dict[str, Any]) -> None:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
        with journal_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
