"""Cloud Tier SystemOne Decision Engine backed by Google GenAI `gemini-decision-1` (v1beta).

Supports all five native input modalities (text, image, video, audio, PDF document),
per-item media resolution control, automatic Files API upload/polling/cleanup for large
media, usage/cost reporting, and explicit safety-block error classification.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from .types import (
    ensure_ssl_certs,
    format_state_text,
    get_cache_root,
    validate_decide_request,
)

DEFAULT_CLOUD_MODEL = "gemini-decision-1"
VALID_RESOLUTIONS = ("low", "medium", "high", "ultra_high")
INLINE_FILES_API_THRESHOLD_BYTES = 18 * 1024 * 1024
DECISION_INPUT_PRICE_PER_MILLION_USD = 0.10

SAFETY_BLOCK_CODES = (
    "image_safety",
    "prohibited_content",
    "content_blocked",
    "blocklist",
    "safety",
)

IMAGE_MIME_BY_EXT: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

VIDEO_MIME_BY_EXT: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/mov",
    ".webm": "video/webm",
    ".avi": "video/avi",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".wmv": "video/wmv",
    ".flv": "video/x-flv",
    ".3gp": "video/3gpp",
    ".3gpp": "video/3gpp",
}

AUDIO_MIME_BY_EXT: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/m4a",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".opus": "audio/opus",
    ".aiff": "audio/aiff",
}

DOCUMENT_MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
}

_EXT_TO_TYPE_AND_MIME: dict[str, tuple[str, str]] = {}
for _ext, _mime in IMAGE_MIME_BY_EXT.items():
    _EXT_TO_TYPE_AND_MIME[_ext] = ("image", _mime)
for _ext, _mime in VIDEO_MIME_BY_EXT.items():
    _EXT_TO_TYPE_AND_MIME[_ext] = ("video", _mime)
for _ext, _mime in AUDIO_MIME_BY_EXT.items():
    _EXT_TO_TYPE_AND_MIME[_ext] = ("audio", _mime)
for _ext, _mime in DOCUMENT_MIME_BY_EXT.items():
    _EXT_TO_TYPE_AND_MIME[_ext] = ("document", _mime)


class DecisionSafetyBlockedError(RuntimeError):
    """Raised when Gemini Decisions API blocks a request with a safety error (HTTP 400)."""

    def __init__(self, message: str, *, code: str = "safety") -> None:
        super().__init__(message)
        self.code = code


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
        if head.startswith(b"BM"):
            return s, "image/bmp"
    except Exception:
        pass
    return s, "image/jpeg"


def infer_media_mime(path: Path | str, block_type: str | None = None) -> tuple[str, str]:
    """Infer `(block_type, mime_type)` from file extension and magic bytes."""
    p = Path(path)
    ext = p.suffix.lower()
    if block_type == "image" and ext in IMAGE_MIME_BY_EXT:
        return "image", IMAGE_MIME_BY_EXT[ext]
    if block_type == "video" and ext in VIDEO_MIME_BY_EXT:
        return "video", VIDEO_MIME_BY_EXT[ext]
    if block_type == "audio":
        if ext in AUDIO_MIME_BY_EXT:
            return "audio", AUDIO_MIME_BY_EXT[ext]
        if ext == ".webm":
            return "audio", "audio/webm"
    if block_type == "document" and ext in DOCUMENT_MIME_BY_EXT:
        return "document", DOCUMENT_MIME_BY_EXT[ext]

    if block_type is None and ext in _EXT_TO_TYPE_AND_MIME:
        return _EXT_TO_TYPE_AND_MIME[ext]

    if p.is_file():
        try:
            head = p.read_bytes()[:32]
            if head.startswith(b"\x89PNG"):
                return block_type or "image", "image/png"
            if head.startswith(b"\xff\xd8\xff"):
                return block_type or "image", "image/jpeg"
            if head.startswith(b"RIFF") and b"WEBP" in head:
                return block_type or "image", "image/webp"
            if head.startswith(b"GIF8"):
                return block_type or "image", "image/gif"
            if head.startswith(b"%PDF"):
                return block_type or "document", "application/pdf"
            if head.startswith(b"RIFF") and b"WAVE" in head:
                return block_type or "audio", "audio/wav"
            if len(head) >= 8 and head[4:8] == b"ftyp":
                return block_type or "video", "video/mp4"
        except OSError:
            pass

    raise ValueError(f"Cannot infer supported Gemini media MIME type for {p} (block_type={block_type!r})")


def estimate_decision_cost_usd(usage: dict[str, Any] | None) -> float:
    """Estimate USD cost for Gemini Decision 1 ($0.10 / 1M input tokens, $0 output)."""
    if not isinstance(usage, dict):
        return 0.0
    tokens = usage.get("total_input_tokens")
    if tokens is None:
        tokens = usage.get("total_tokens", 0)
    try:
        count = max(0, int(tokens))
    except (TypeError, ValueError):
        return 0.0
    return round((count / 1_000_000.0) * DECISION_INPUT_PRICE_PER_MILLION_USD, 8)


def _validate_resolution(block_type: str, resolution: str | None) -> str | None:
    if resolution is None or str(resolution).strip() == "":
        return None
    res = str(resolution).strip().lower()
    if res not in VALID_RESOLUTIONS:
        raise ValueError(f"Unsupported media resolution {resolution!r}; expected one of {VALID_RESOLUTIONS}")
    if block_type in ("audio", "document"):
        return None
    if block_type == "video" and res == "ultra_high":
        raise ValueError("Media resolution 'ultra_high' is supported for image blocks only, not video")
    return res


def _upload_via_files_api(
    client: Any,
    path: Path,
    mime_type: str,
    *,
    poll_timeout_sec: float = 60.0,
) -> tuple[str, str]:
    """Upload a local media file via Gemini Files API and wait until ACTIVE."""
    uploaded = client.files.upload(file=str(path), config={"mime_type": mime_type})
    name = str(getattr(uploaded, "name", "") or "")
    uri = str(getattr(uploaded, "uri", "") or "")

    def _state_name(obj: Any) -> str:
        st = getattr(obj, "state", None)
        if st is None:
            return "ACTIVE"
        return str(getattr(st, "name", st)).upper()

    deadline = time.monotonic() + max(1.0, float(poll_timeout_sec))
    cur = uploaded
    while _state_name(cur) == "PROCESSING":
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for uploaded Gemini file {name or path.name} to become ACTIVE")
        time.sleep(0.5)
        cur = client.files.get(name=name)
        uri = str(getattr(cur, "uri", "") or uri)

    final_state = _state_name(cur)
    if final_state == "FAILED":
        raise RuntimeError(f"Gemini Files API processing failed for {name or path.name}")
    if not uri:
        raise RuntimeError(f"Gemini Files API upload returned empty URI for {path.name}")
    return uri, name


def _build_media_block(
    item: dict[str, Any],
    *,
    client: Any | None = None,
    uploaded_files: list[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"Media/input block must be a dict, got {type(item).__name__}")
    raw_type = str(item.get("type") or "").strip().lower() or None
    if raw_type == "text":
        return {"type": "text", "text": str(item.get("text") or "")}

    path_val = item.get("path")
    uri_val = item.get("uri")
    data_val = item.get("data")
    mime_val = str(item.get("mime_type") or "").strip()

    if mime_val.lower() == "application/octet-stream":
        raise ValueError("Generic mime_type 'application/octet-stream' is rejected by Gemini Decisions API")

    btype = raw_type
    if path_val is not None:
        p = Path(path_val).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Media file not found: {p}")
        inferred_type, inferred_mime = infer_media_mime(p, btype)
        btype = btype or inferred_type
        mime_val = mime_val or inferred_mime
        if btype not in ("image", "video", "audio", "document"):
            raise ValueError(f"Unsupported media block type: {btype!r}")
        use_files = bool(item.get("use_files_api")) or (
            p.stat().st_size > INLINE_FILES_API_THRESHOLD_BYTES and client is not None
        )
        if use_files:
            if client is None:
                raise RuntimeError("Files API upload requires an active Gemini client")
            uri, up_name = _upload_via_files_api(client, p, mime_val)
            if uploaded_files is not None and up_name:
                uploaded_files.append(up_name)
            block: dict[str, Any] = {"type": btype, "uri": uri, "mime_type": mime_val}
        else:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            block = {"type": btype, "data": b64, "mime_type": mime_val}
    elif uri_val is not None:
        uri_str = str(uri_val).strip()
        lower_uri = uri_str.lower()
        if lower_uri.startswith("gs://"):
            raise ValueError("Gemini Decisions API does not support direct gs:// URIs")
        if "youtube.com/" in lower_uri or "youtu.be/" in lower_uri:
            raise ValueError("Gemini Decisions API does not support YouTube URLs")
        if btype is None or not mime_val:
            inferred_type, inferred_mime = infer_media_mime(uri_str.split("?", 1)[0], btype)
            btype = btype or inferred_type
            mime_val = mime_val or inferred_mime
        if btype not in ("image", "video", "audio", "document"):
            raise ValueError(f"Unsupported media block type: {btype!r}")
        block = {"type": btype, "uri": uri_str, "mime_type": mime_val}
    elif data_val is not None:
        raw_data = str(data_val).strip()
        if raw_data.startswith("data:") and "," in raw_data:
            header, payload = raw_data.split(",", 1)
            if not mime_val:
                mime_val = header[5:].split(";", 1)[0].strip()
            raw_data = payload.strip()
        btype = btype or "image"
        if btype == "image" and not mime_val:
            raw_data, mime_val = _detect_image_mime(raw_data)
        if btype not in ("image", "video", "audio", "document"):
            raise ValueError(f"Unsupported media block type: {btype!r}")
        if not mime_val:
            raise ValueError(f"mime_type is required for inline {btype} block")
        block = {"type": btype, "data": raw_data, "mime_type": mime_val}
    else:
        raise ValueError(f"Media block ({btype!r}) must specify 'path', 'uri', or 'data'")

    res = _validate_resolution(btype, item.get("resolution"))
    if res is not None:
        block["resolution"] = res
    return block


def _build_gemini_input(
    request: dict[str, Any],
    *,
    client: Any | None = None,
    uploaded_files: list[str] | None = None,
) -> Any:
    input_blocks = request.get("input_blocks")
    if isinstance(input_blocks, list) and input_blocks:
        blocks = [
            _build_media_block(blk, client=client, uploaded_files=uploaded_files)
            for blk in input_blocks
        ]
        return blocks or "Empty state."

    text = format_state_text(request.get("static_prefix"), request.get("state"))
    images = request.get("images_b64") or []
    media = request.get("media") or []
    if not images and not media:
        return text or "Empty state."

    default_img_res = _validate_resolution("image", request.get("media_resolution"))
    blocks = []
    if text:
        blocks.append({"type": "text", "text": text})
    for img in images:
        if not isinstance(img, str) or not img.strip():
            continue
        data_b64, mime = _detect_image_mime(img)
        img_blk: dict[str, Any] = {"type": "image", "data": data_b64, "mime_type": mime}
        if default_img_res is not None:
            img_blk["resolution"] = default_img_res
        blocks.append(img_blk)
    for item in media:
        blocks.append(_build_media_block(item, client=client, uploaded_files=uploaded_files))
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


def _extract_safety_block_code(exc: Exception) -> str | None:
    parts = [str(exc)]
    for attr in ("code", "message", "details", "body", "response"):
        val = getattr(exc, attr, None)
        if val is not None:
            parts.append(str(val))
    hay = " ".join(parts).lower()
    for code in SAFETY_BLOCK_CODES:
        if code in hay:
            return code
    return None


def _append_usage_ledger(entry: dict[str, Any]) -> None:
    """Append cumulative Decision 1 token/cost telemetry to `<cache>/decision_usage.jsonl`."""
    if os.environ.get("AGY_LOCALPILOT_DISABLE_USAGE_LOG") == "1":
        return
    # During unit tests, write ONLY if caller isolated AGY_LOCALPILOT_CACHE_DIR.
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("AGY_LOCALPILOT_CACHE_DIR"):
        return
    try:
        ledger_path = get_cache_root() / "decision_usage.jsonl"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass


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
        self._client_lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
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
        uploaded_files: list[str] = []
        keep_uploads = bool(request.get("keep_uploaded_files", False))
        timeout_val = float(request.get("timeout_sec", self.timeout_sec))

        try:
            gemini_input = _build_gemini_input(request, client=client, uploaded_files=uploaded_files)
            gemini_questions = _build_gemini_questions(request["questions"])

            t0 = time.perf_counter()
            try:
                resp = client.decisions.create(
                    model=self.model_id,
                    input=gemini_input,
                    questions=gemini_questions,
                    timeout=timeout_val,
                )
            except Exception as exc:
                safety_code = _extract_safety_block_code(exc)
                if safety_code is not None:
                    raise DecisionSafetyBlockedError(str(exc), code=safety_code) from exc
                raise
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            dumped = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            answers = _normalize_gemini_answers(dumped.get("answers") or {})
            usage = dumped.get("usage") if isinstance(dumped.get("usage"), dict) else {}
            cost_usd = estimate_decision_cost_usd(usage)

            modalities = (
                sorted({str(b.get("type") or "text") for b in gemini_input if isinstance(b, dict)})
                if isinstance(gemini_input, list)
                else ["text"]
            )
            in_tokens = int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0)
            _append_usage_ledger(
                {
                    "ts": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "model": self.model_id,
                    "caller": str(request.get("caller") or "decide"),
                    "inputTokens": in_tokens,
                    "estimatedCostUsd": cost_usd,
                    "latencyMs": latency_ms,
                    "questionCount": len(gemini_questions),
                    "modalities": modalities,
                }
            )

            return {
                "model": self.model_id,
                "tier": self.tier,
                "latency_ms": latency_ms,
                "prefix_cached": False,
                "answers": answers,
                "usage": usage,
                "estimated_cost_usd": cost_usd,
            }
        finally:
            if uploaded_files and not keep_uploads and hasattr(client, "files"):
                for fname in uploaded_files:
                    try:
                        client.files.delete(name=fname)
                    except Exception:
                        pass

    def decide_multimodal(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: dict[str, Any],
        timeout_sec: float | None = None,
        keep_uploaded_files: bool = False,
        caller: str = "decide_multimodal",
    ) -> dict[str, Any]:
        """Convenience wrapper for ordered multimodal blocks (text/image/video/audio/document)."""
        payload: dict[str, Any] = {
            "input_blocks": list(input_blocks),
            "questions": questions,
            "keep_uploaded_files": keep_uploaded_files,
            "caller": caller,
        }
        if timeout_sec is not None:
            payload["timeout_sec"] = float(timeout_sec)
        return self.decide(payload)
