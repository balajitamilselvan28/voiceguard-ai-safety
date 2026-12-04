"""PII-conscious structured application logging."""

from __future__ import annotations

import json
import logging
from typing import Any

from voiceguard.config import Settings

logger = logging.getLogger("voiceguard")
_ALLOWED_FIELDS = frozenset(
    {
        "request_id",
        "route",
        "status_code",
        "duration_ms",
        "version",
        "log_level",
        "recovered_submissions",
        "schema_version",
        "submission_id",
        "processing_stage",
        "failure_category",
        "deleted_payload_count",
        "retention_seconds",
    }
)


class JsonFormatter(logging.Formatter):
    """Format log records as compact JSON."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        try:
            event_fields = json.loads(message)
        except json.JSONDecodeError:
            event_fields = {"message": message}
        if not isinstance(event_fields, dict):
            event_fields = {"message": message}
        return json.dumps(
            {
                **event_fields,
                "level": record.levelname,
                "logger": record.name,
            },
            sort_keys=True,
        )


def configure_logging(settings: Settings) -> None:
    """Configure the application logger without logging request bodies."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(settings.log_level)
    logger.propagate = False


def log_event(event: str, **fields: Any) -> None:
    """Log an allowlisted event; arbitrary payload fields are discarded."""
    safe_fields = {
        key: value
        for key, value in fields.items()
        if key in _ALLOWED_FIELDS and isinstance(value, (str, int, float, type(None)))
    }
    logger.info(
        json.dumps({"event": event, **safe_fields}, sort_keys=True),
    )
