"""Tier-0 in-process utility/heuristic Decision Engine (0 MB extra RAM, <0.5 ms latency).

Used both as:
1) Zero-LLM fast baseline in LocalPilot-Bench-50.
2) In-process fallback when Option.utility is provided or external model servers are off.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .types import (
    build_answer_from_probs,
    extract_question_options,
    format_state_text,
    softmax_logits,
    validate_decide_request,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
    "are", "not", "you", "can", "will", "should", "best", "action", "option",
    "choose", "select", "next", "current", "state", "now", "when", "what",
    "which", "has", "was", "were", "only", "all", "any", "use", "its",
})


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in _STOPWORDS}


class UtilityDecisionEngine:
    """Deterministic, zero-model Tier-0 SystemOne decision engine."""

    tier = "utility"
    host = "inproc"
    model_id = "localpilot/utility-v1"

    def warmup_stage(self) -> str:
        return "ready"

    def memory_mb(self) -> float:
        return 0.0

    def stop(self) -> None:
        return None

    def _score_choice(
        self,
        state: Any,
        state_text: str,
        question: dict[str, Any],
    ) -> list[float]:
        keys, descs = extract_question_options(question)
        # 1) Honor explicit numeric utility scores if caller supplied them in state or question.
        explicit_utilities = None
        if isinstance(question.get("utilities"), dict):
            explicit_utilities = question["utilities"]
        elif isinstance(state, dict) and isinstance(state.get("option_utilities"), dict):
            explicit_utilities = state["option_utilities"]
        if explicit_utilities is not None:
            return [float(explicit_utilities.get(k, 0.0)) for k in keys]

        state_lower = state_text.lower()
        state_tokens = _tokenize(state_text)
        instr_tokens = _tokenize(str(question.get("instructions") or ""))

        # Extract numeric hints from structured state dicts when present.
        state_dict = state if isinstance(state, dict) else {}
        modal_open = bool(
            state_dict.get("modal_open")
            or state_dict.get("popup_visible")
            or state_dict.get("dialog_open")
            or "modal" in state_lower
            or "popup" in state_lower
            or "overlay blocking" in state_lower
        )
        low_power = (
            (isinstance(state_dict.get("power_net"), (int, float)) and state_dict["power_net"] < 0)
            or (isinstance(state_dict.get("power"), (int, float)) and state_dict["power"] < 0)
            or "brownout" in state_lower
            or "blackout" in state_lower
            or "power deficit" in state_lower
            or "power: -" in state_lower
        )
        hp = state_dict.get("hp_pct", state_dict.get("hp", state_dict.get("player_hp")))
        low_hp = (
            (isinstance(hp, (int, float)) and hp <= 25)
            or "critical hp" in state_lower
            or "low hp" in state_lower
        )

        scores: list[float] = []
        for k, desc in zip(keys, descs):
            opt_text = f"{k} {desc}".lower()
            opt_tokens = _tokenize(opt_text)
            overlap = len(opt_tokens & state_tokens)
            instr_overlap = len(opt_tokens & instr_tokens)
            score = 0.25 * overlap + 0.15 * instr_overlap

            # Lightweight domain heuristics (intentionally simple so Tier-0 is a real baseline, not an oracle).
            if modal_open and any(w in opt_text for w in ("dismiss", "close", "confirm", "accept", "ok", "acknowledge")):
                score += 1.5
            if low_power and any(w in opt_text for w in ("generator", "power", "solar", "wind", "reactor", "battery")):
                score += 1.4
            if low_hp and any(w in opt_text for w in ("heal", "potion", "retreat", "dodge", "medkit", "shield")):
                score += 1.4
            if any(w in opt_text for w in ("wait", "idle", "nothing", "ignore")):
                score -= 0.6
            if "insufficient" in opt_text or "locked" in opt_text or "disabled" in opt_text or "cooldown" in opt_text:
                score -= 1.0
            scores.append(score)
        return scores

    def _score_noul(self, state_text: str, question: dict[str, Any]) -> list[float]:
        # Returns logits for [false, true].
        state_lower = state_text.lower()
        instr_tokens = _tokenize(str(question.get("instructions") or ""))
        state_tokens = _tokenize(state_text)
        overlap = len(instr_tokens & state_tokens)
        neg_hits = sum(1 for w in ("none", "false", "no ", "inactive", "closed", "0 ", "clear") if w in state_lower)
        pos_hits = sum(1 for w in ("true", "active", "open", "critical", "blocked", "brownout", "deficit", "alert") if w in state_lower)
        logit_true = 0.35 * overlap + 0.45 * pos_hits - 0.35 * neg_hits
        return [0.0, logit_true]

    def _score_rubric(self, state_text: str, question: dict[str, Any]) -> list[float]:
        _, descs = extract_question_options(question)
        state_tokens = _tokenize(state_text)
        scores: list[float] = []
        for idx, desc in enumerate(descs):
            overlap = len(_tokenize(desc) & state_tokens)
            # Mild center prior so uninformative rubrics stay calibrated near middle.
            center = (len(descs) - 1) / 2.0
            scores.append(0.45 * overlap - 0.1 * abs(idx - center))
        return scores

    def decide(self, request: dict[str, Any]) -> dict[str, Any]:
        validate_decide_request(request)
        t0 = time.perf_counter()
        state = request.get("state")
        state_text = format_state_text(request.get("static_prefix"), state)
        answers: dict[str, Any] = {}

        for qid, question in request["questions"].items():
            qtype = question["type"]
            if qtype == "choice":
                logits = self._score_choice(state, state_text, question)
            elif qtype == "noul":
                logits = self._score_noul(state_text, question)
            elif qtype == "score":
                logits = self._score_rubric(state_text, question)
            else:
                raise ValueError(f"Unsupported question type: {qtype!r}")
            probs = softmax_logits(logits, temperature=1.0)
            answers[qid] = build_answer_from_probs(question, probs)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "model": self.model_id,
            "tier": self.tier,
            "latency_ms": latency_ms,
            "prefix_cached": False,
            "answers": answers,
        }
