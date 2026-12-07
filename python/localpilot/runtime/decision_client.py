"""Contract B SystemOne Decision Service HTTP client + Tier-0 utility fallback (pure stdlib)."""

from __future__ import annotations

import base64
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

DEFAULT_DECISION_URL = "http://127.0.0.1:18910"


@dataclass(frozen=True)
class DecisionResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    model: str = "utility"
    tier: str = "utility"
    latency_ms: float = 0.0
    prefix_cached: bool = False
    answers: dict[str, Any] = field(default_factory=dict)


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    if len(scores) == 1:
        k = next(iter(scores))
        return {k: 1.0}
    max_s = max(scores.values())
    exps = {k: math.exp(max(-50.0, min(50.0, v - max_s))) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


class DecisionClient:
    """Pure-stdlib HTTP client for Contract B (`127.0.0.1:18910`) with utility fallback."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 15.0,
        enabled: bool = True,
    ) -> None:
        env_url = os.environ.get("AGY_LOCALPILOT_DECISION_URL")
        self.base_url = (base_url or env_url or DEFAULT_DECISION_URL).rstrip("/")
        self.timeout = float(timeout)
        self.enabled = bool(enabled)

    def _http_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"

        import urllib.request

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def health(self, timeout: float = 2.0) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        try:
            return self._http_json("GET", "/v1/health", timeout=timeout)
        except (TimeoutError, OSError, json.JSONDecodeError, ValueError):
            return None

    def preflight(self, timeout: float = 5.0) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        try:
            return self._http_json("GET", "/v1/preflight", timeout=timeout)
        except (TimeoutError, OSError, json.JSONDecodeError, ValueError):
            return None

    def decide_raw(
        self,
        *,
        session_id: str,
        static_prefix: dict[str, Any],
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        images_jpeg: Sequence[bytes] = (),
        images_b64: Sequence[str] = (),
        media: Sequence[dict[str, Any]] = (),
        media_resolution: str | None = None,
    ) -> dict[str, Any]:
        encoded_images = list(images_b64)
        for img in images_jpeg:
            if img:
                encoded_images.append(base64.b64encode(img).decode("ascii"))
        payload: dict[str, Any] = {
            "session_id": session_id,
            "static_prefix": static_prefix,
            "state": state,
            "images_b64": encoded_images,
            "questions": questions,
        }
        if media:
            payload["media"] = list(media)
        if media_resolution:
            payload["media_resolution"] = media_resolution
        return self._http_json("POST", "/v1/decide", payload)

    def choose_utility(
        self,
        *,
        state: dict[str, Any],
        option_names: Sequence[str],
        utilities: dict[str, Callable[[dict[str, Any]], float] | None],
    ) -> DecisionResult:
        """Tier-0 in-process zero-model scoring via Option.utility(state)."""
        t0 = time.perf_counter()
        raw_scores: dict[str, float] = {}
        for name in option_names:
            fn = utilities.get(name)
            try:
                raw_scores[name] = float(fn(state)) if fn is not None else 0.0
            except Exception:
                raw_scores[name] = -1e6

        probs = _softmax(raw_scores)
        best = max(option_names, key=lambda n: (raw_scores[n], probs.get(n, 0.0)))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionResult(
            choice=best,
            probabilities=probs,
            confidence=probs.get(best, 1.0),
            model="utility",
            tier="utility",
            latency_ms=latency_ms,
            prefix_cached=False,
            answers={"pick": {"type": "choice", "choice": best, "probabilities": probs}},
        )

    def choose(
        self,
        *,
        session_id: str,
        goal: str,
        instructions: str,
        state: dict[str, Any],
        criteria: dict[str, str],
        utilities: dict[str, Callable[[dict[str, Any]], float] | None] | None = None,
        images_jpeg: Sequence[bytes] = (),
        prefer_utility: bool = False,
    ) -> DecisionResult:
        """Choose among candidate options using Decision Server or in-process utility fallback."""
        option_names = list(criteria.keys())
        if not option_names:
            raise ValueError("DecisionClient.choose requires at least one candidate option")
        if len(option_names) == 1:
            only = option_names[0]
            return DecisionResult(
                choice=only,
                probabilities={only: 1.0},
                confidence=1.0,
                model="shortcut",
                tier="utility",
                latency_ms=0.0,
                prefix_cached=False,
                answers={"pick": {"type": "choice", "choice": only, "probabilities": {only: 1.0}}},
            )

        util_map = utilities or {}
        all_have_utility = all(util_map.get(name) is not None for name in option_names)
        if not self.enabled or (prefer_utility and all_have_utility):
            return self.choose_utility(
                state=state,
                option_names=option_names,
                utilities=util_map,
            )

        t0 = time.perf_counter()
        try:
            resp = self.decide_raw(
                session_id=session_id,
                static_prefix={"goal": goal, "instructions": instructions},
                state=state,
                images_jpeg=images_jpeg,
                questions={
                    "pick": {
                        "type": "choice",
                        "instructions": f"Select the best next action for goal: {goal}",
                        "criteria": criteria,
                    }
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            answers = resp.get("answers") if isinstance(resp.get("answers"), dict) else {}
            pick = answers.get("pick") if isinstance(answers.get("pick"), dict) else {}
            raw_probs = pick.get("probabilities") if isinstance(pick.get("probabilities"), dict) else {}
            probs = {name: float(raw_probs.get(name, 0.0)) for name in option_names}
            total_p = sum(probs.values())
            if total_p > 0:
                probs = {k: v / total_p for k, v in probs.items()}
            choice = str(pick.get("choice", ""))
            if choice not in criteria:
                choice = max(option_names, key=lambda n: probs.get(n, 0.0))
            if total_p <= 0:
                probs = {n: (1.0 if n == choice else 0.0) for n in option_names}
            return DecisionResult(
                choice=choice,
                probabilities=probs,
                confidence=probs.get(choice, 1.0),
                model=str(resp.get("model", "unknown")),
                tier=str(resp.get("tier", "unknown")),
                latency_ms=float(resp.get("latency_ms", elapsed_ms)),
                prefix_cached=bool(resp.get("prefix_cached", False)),
                answers=answers,
            )
        except (TimeoutError, OSError, json.JSONDecodeError, ValueError):
            # Seamless fallback to in-process utility scoring when decision server is offline.
            return self.choose_utility(
                state=state,
                option_names=option_names,
                utilities=util_map,
            )
