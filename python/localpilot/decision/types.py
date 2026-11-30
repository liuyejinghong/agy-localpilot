"""Shared types, Contract B normalization, SSL cert setup, and atomic warmup state updates."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18910
DEFAULT_IDLE_TTL_SEC = 300
DEFAULT_COLAB_WATCHDOG_SEC = 900

WARMUP_STAGES = (
    "idle",
    "allocating_gpu",
    "loading_weights",
    "starting_server",
    "ready",
)

def get_cache_root() -> Path:
    override = os.environ.get("AGY_LOCALPILOT_CACHE_DIR")
    if override and override.strip():
        return Path(os.path.expanduser(override.strip()))
    return Path(os.path.expanduser("~/.cache/agy-localpilot"))


CACHE_ROOT = get_cache_root()
ACTIVE_RUN_PATH = CACHE_ROOT / "state" / "active_run.json"


def ensure_ssl_certs() -> str | None:
    """Configure SSL_CERT_FILE via certifi so macOS Python HTTPS/HF calls never fail."""
    try:
        import certifi

        ca_path = certifi.where()
        os.environ.setdefault("SSL_CERT_FILE", ca_path)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_path)
        return ca_path
    except Exception:
        return os.environ.get("SSL_CERT_FILE")


def get_process_rss_bytes() -> int:
    """Return current process RSS in bytes (best-effort across macOS/Linux)."""
    # Prefer live RSS via ps on macOS (ru_maxrss is peak, not live).
    try:
        import subprocess

        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            return int(out) * 1024
    except Exception:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is in KiB.
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def get_peak_rss_bytes() -> int:
    """Return peak RSS of current process in bytes."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def format_state_text(static_prefix: dict[str, Any] | str | None, state: Any) -> str:
    """Compose a deterministic state string from static_prefix and dynamic state."""
    parts: list[str] = []
    if isinstance(static_prefix, dict):
        goal = static_prefix.get("goal")
        instructions = static_prefix.get("instructions")
        if goal:
            parts.append(f"Goal: {goal}")
        if instructions:
            parts.append(f"Instructions: {instructions}")
        extras = {k: v for k, v in static_prefix.items() if k not in ("goal", "instructions") and v is not None}
        if extras:
            parts.append(json.dumps(extras, ensure_ascii=False, sort_keys=True))
    elif isinstance(static_prefix, str) and static_prefix.strip():
        parts.append(static_prefix.strip())

    if isinstance(state, str):
        parts.append(state)
    elif state is not None:
        parts.append(json.dumps(state, ensure_ascii=False, sort_keys=True))
    return "\n\n".join(p for p in parts if p)


def format_static_prefix_text(static_prefix: dict[str, Any] | str | None) -> str:
    if isinstance(static_prefix, dict):
        parts: list[str] = []
        if static_prefix.get("goal"):
            parts.append(f"Goal: {static_prefix['goal']}")
        if static_prefix.get("instructions"):
            parts.append(f"Instructions: {static_prefix['instructions']}")
        extras = {k: v for k, v in static_prefix.items() if k not in ("goal", "instructions") and v is not None}
        if extras:
            parts.append(json.dumps(extras, ensure_ascii=False, sort_keys=True))
        return "\n".join(parts)
    if isinstance(static_prefix, str):
        return static_prefix.strip()
    return ""


def validate_decide_request(payload: dict[str, Any]) -> None:
    """Validate Contract B POST /v1/decide payload."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    questions = payload.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("'questions' must be a non-empty object")
    for qid, q in questions.items():
        if not isinstance(qid, str) or not qid:
            raise ValueError("Question IDs must be non-empty strings")
        if not isinstance(q, dict):
            raise ValueError(f"Question {qid!r} must be an object")
        qtype = q.get("type")
        if qtype not in ("choice", "noul", "score"):
            raise ValueError(f"Question {qid!r}: unsupported type {qtype!r}")
        if qtype == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, dict) or len(crit) < 1:
                raise ValueError(f"Question {qid!r}: choice criteria must be a non-empty dict")
        elif qtype == "score":
            crit = q.get("criteria")
            if not isinstance(crit, list) or len(crit) < 2:
                raise ValueError(f"Question {qid!r}: score criteria must be a list of >=2 levels")


def extract_question_options(question: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (option_keys, option_descriptions) in prompt order for choice/noul/score."""
    qtype = question["type"]
    if qtype == "choice":
        criteria = question["criteria"]
        keys = list(criteria.keys())
        descs = [
            f"{k}: {v}" if isinstance(v, str) and v else (
                f"{k}: {json.dumps(v, ensure_ascii=False)}" if v not in (None, "") else str(k)
            )
            for k, v in criteria.items()
        ]
        return keys, descs
    if qtype == "score":
        criteria = question["criteria"]
        keys = [str(i) for i in range(len(criteria))]
        descs = [str(c) for c in criteria]
        return keys, descs
    if qtype == "noul":
        criteria = question.get("criteria") or {}
        if not isinstance(criteria, dict):
            criteria = {}
        return ["false", "true"], [
            str(criteria.get("false") or "No / false"),
            str(criteria.get("true") or "Yes / true"),
        ]
    raise ValueError(f"Unsupported question type: {qtype!r}")


def softmax_logits(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    temp = max(float(temperature), 1e-6)
    scaled = [float(x) / temp for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    if s <= 0 or not math.isfinite(s):
        return [1.0 / len(logits)] * len(logits)
    return [e / s for e in exps]


def build_answer_from_probs(question: dict[str, Any], probs: Sequence[float]) -> dict[str, Any]:
    """Build Contract B normalized answer dict from calibrated probabilities."""
    keys, descs = extract_question_options(question)
    vals = [max(0.0, float(p)) for p in probs]
    if len(vals) != len(keys) or not vals:
        raise ValueError(f"Probability length {len(vals)} != option count {len(keys)}")
    total = sum(vals)
    if total <= 0 or not math.isfinite(total):
        vals = [1.0 / len(keys)] * len(keys)
    else:
        vals = [v / total for v in vals]

    qtype = question["type"]
    if qtype == "noul":
        p_true = vals[1]
        conf = abs(2.0 * p_true - 1.0)
        return {
            "type": "noul",
            "noul": round(p_true, 6),
            "confidence": round(conf, 6),
        }

    best_idx = max(range(len(vals)), key=vals.__getitem__)
    dist = {k: round(v, 6) for k, v in zip(keys, vals)}
    if qtype == "choice":
        n = len(vals)
        conf = 1.0 if n == 1 else max(0.0, min(1.0, (vals[best_idx] - 1.0 / n) / (1.0 - 1.0 / n)))
        return {
            "type": "choice",
            "choice": keys[best_idx],
            "probabilities": dist,
            "confidence": round(conf, 6),
        }

    # score
    score_val = sum(i * p for i, p in enumerate(vals))
    midpoint = (len(vals) - 1) / 2.0
    baseline = sum(abs(i - midpoint) for i in range(len(vals))) / len(vals)
    distance = sum(p * abs(i - best_idx) for i, p in enumerate(vals))
    conf = 1.0 if baseline <= 0 else max(0.0, min(1.0, 1.0 - distance / baseline))
    return {
        "type": "score",
        "score": round(score_val, 6),
        "probabilities": dist,
        "legend": dict(zip(keys, descs)),
        "confidence": round(conf, 6),
    }


def update_active_run_warmup(
    warmup_stage: str,
    *,
    tier: str | None = None,
    host: str | None = None,
    model: str | None = None,
    detail: str | None = None,
    active_run_path: Path | None = None,
) -> bool:
    """Atomically update warmupStage in active_run.json ONLY when an active run exists.

    Returns True if active_run.json existed and was updated, False otherwise.
    """
    if warmup_stage not in WARMUP_STAGES:
        raise ValueError(f"Invalid warmup_stage {warmup_stage!r}")
    path = active_run_path or (get_cache_root() / "state" / "active_run.json")
    if not path.exists():
        return False
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return False
    except Exception:
        return False

    data["warmupStage"] = warmup_stage
    tier_info = data.get("tierInfo")
    if not isinstance(tier_info, dict):
        tier_info = {}
    if tier is not None:
        tier_info["tier"] = tier
    if host is not None:
        tier_info["host"] = host
    if model is not None:
        tier_info["model"] = model
    if detail is not None:
        tier_info["detail"] = detail
    tier_info["warmupStage"] = warmup_stage
    tier_info["updatedAt"] = round(time.time(), 3)
    data["tierInfo"] = tier_info

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".active_run.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        return True
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False


class DecisionBackend(Protocol):
    tier: str
    host: str
    model_id: str

    def decide(self, request: dict[str, Any]) -> dict[str, Any]: ...
    def warmup_stage(self) -> str: ...
    def memory_mb(self) -> float: ...
    def stop(self) -> None: ...
