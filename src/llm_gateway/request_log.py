"""Structured request log: one JSON line per request on stdout.

Fields are metadata (team, route, target, attempts, tokens, cost, latency,
cache and budget state). Prompt and response previews are included only when
``logging.bodies`` is ``redacted``, and then only after redaction and
truncation. The caller's API key and the Authorization header are never logged.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

LOGGER_NAME = "llm_gateway.requests"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname.lower(),
            "msg": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if isinstance(event, dict):
            payload.update(event)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    logger = logging.getLogger(LOGGER_NAME)
    if any(getattr(h, "_llm_gateway", False) for h in logger.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._llm_gateway = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = True


def log_request(event: dict[str, Any]) -> None:
    logging.getLogger(LOGGER_NAME).info("request", extra={"event": event})
