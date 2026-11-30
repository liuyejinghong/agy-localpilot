"""SystemOne 3-tier Decision Engine, 30% preflight doctor, and Colab tunnel manager."""

from __future__ import annotations

import os

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except Exception:
    pass

from .preflight import run_preflight
from .types import (
    DEFAULT_HOST,
    DEFAULT_IDLE_TTL_SEC,
    DEFAULT_PORT,
    WARMUP_STAGES,
    DecisionBackend,
    ensure_ssl_certs,
    update_active_run_warmup,
)
from .utility import UtilityDecisionEngine

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_IDLE_TTL_SEC",
    "DEFAULT_PORT",
    "WARMUP_STAGES",
    "DecisionBackend",
    "UtilityDecisionEngine",
    "ensure_ssl_certs",
    "run_preflight",
    "update_active_run_warmup",
]
