"""Cloud Tier SystemOne Decision Engine backed by Google GenAI `gemini-decision-1` (v1beta)."""

from __future__ import annotations

import base64
import os
import time
from typing import Any

from .types import (
    ensure_ssl_certs,
    format_state_text,
    validate_decide_request,
)

DEFAULT_CLOUD_MODEL = "gemini-decision-1"


def _detect_image_mime(raw_b64: str) -> tuple[str, str]:
    """Strip optional data-URI prefix and infer MIME type from base64 magic bytes."""
    s = raw_b64.strip()
    if s.startswith("data:") and "," in s:
        header, payload = s.split(",", 1)
        mime = header[5:].split(";", 1)[0].strip() or "image/jpeg"
        return payload.strip(), mime
    try:
        head = base64.b64decode(s[:32], validate=False)
        if head.startswith(b"\x89PNG"):
            return s, "image/png"
        if head.startswith(b"RIFF") and b"WEBP" in head:
            return s, "image/webp"
        if head.startswith(b"GIF8"):
            return s, "image/gif"
    except Exception:
        pass
    return s, "image/jpeg"


def _build_gemini_input(request: dict[str, Any]) -> Any:
    text = format_state_text(request.get("static_prefix"), request.get("state"))
    images = request.get("images_b64") or []
    if not images:
        return text or "Empty state."
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for img in images:
        if not isinstance(img, str) or not img.strip():
            continue
        data_b64, mime = _detect_image_mime(img)
        blocks.append({"type": "image", "data": data_b64, "mime_type": mime})
    return blocks or (text or "Empty state.")


def _build_gemini_questions(questions: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for qid, q in questions.items():
        qtype = q["type"]
        instructions = str(q.get("instructions") or "Choose the best matching option.")
        if qtype == "choice":
            criteria = {
                str(k): (str(v) if v is not None else str(k))
                for k, v in q["criteria"].items()
            }
            out[qid] = {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        elif qtype == "noul":
            entry: dict[str, Any] = {
                "type": "noul",
                "instructions": instructions,
            }
            if isinstance(q.get("criteria"), dict) and q["criteria"]:
                entry["criteria"] = {
                    k: str(v) for k, v in q["criteria"].items() if k in ("true", "false") and v is not None
                }
            out[qid] = entry
        elif qtype == "score":
            out[qid] = {
                "type": "score",
                "instructions": instructions,
                "criteria": [str(item) for item in q["criteria"]],
            }
        else:
            raise ValueError(f"Unsupported question type: {qtype!r}")
    return out


def _normalize_gemini_answers(raw_answers: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for qid, ans in (raw_answers or {}).items():
        if not isinstance(ans, dict):
            continue
        atype = ans.get("type")
        if atype == "choice":
            probs = {str(k): round(float(v), 6) for k, v in (ans.get("probabilities") or {}).items()}
            normalized[qid] = {
                "type": "choice",
                "choice": str(ans.get("choice", "")),
                "probabilities": probs,
                "confidence": round(float(ans.get("confidence", 0.0)), 6),
            }
        elif atype == "noul":
            normalized[qid] = {
                "type": "noul",
                "noul": round(float(ans.get("noul", 0.5)), 6),
                "confidence": round(float(ans.get("confidence", 0.0)), 6),
            }
        elif atype == "score":
            probs = {str(k): round(float(v), 6) for k, v in (ans.get("probabilities") or {}).items()}
            entry: dict[str, Any] = {
                "type": "score",
                "score": round(float(ans.get("score", 0.0)), 6),
                "probabilities": probs,
                "confidence": round(float(ans.get("confidence", 0.0)), 6),
            }
            if isinstance(ans.get("legend"), dict):
                entry["legend"] = {str(k): str(v) for k, v in ans["legend"].items()}
            normalized[qid] = entry
        else:
            normalized[qid] = ans
    return normalized


class GeminiCloudDecisionEngine:
    """Calls Google GenAI v1beta `client.decisions.create(model='gemini-decision-1', ...)`."""

    tier = "cloud"
    host = "cloud"

    def __init__(
        self,
        model_id: str = DEFAULT_CLOUD_MODEL,
        *,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        client: Any | None = None,
    ) -> None:
        ensure_ssl_certs()
        self.model_id = model_id
        self.timeout_sec = timeout_sec
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY must be set for cloud tier")
        ensure_ssl_certs()
        from google import genai

        self._client = genai.Client(
            api_key=self._api_key,
            http_options={"api_version": "v1beta"},
        )
        return self._client

    def warmup_stage(self) -> str:
        return "ready"

    def memory_mb(self) -> float:
        return 0.0

    def stop(self) -> None:
        return None

    def decide(self, request: dict[str, Any]) -> dict[str, Any]:
        validate_decide_request(request)
        client = self._get_client()
        gemini_input = _build_gemini_input(request)
        gemini_questions = _build_gemini_questions(request["questions"])

        t0 = time.perf_counter()
        resp = client.decisions.create(
            model=self.model_id,
            input=gemini_input,
            questions=gemini_questions,
            timeout=self.timeout_sec,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        dumped = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        answers = _normalize_gemini_answers(dumped.get("answers") or {})

        return {
            "model": self.model_id,
            "tier": self.tier,
            "latency_ms": latency_ms,
            "prefix_cached": False,
            "answers": answers,
        }
