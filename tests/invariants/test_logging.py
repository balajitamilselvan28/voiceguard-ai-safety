"""Logging invariants for sensitive transcript content."""

import logging
from io import StringIO

from voiceguard.observability.logging import log_event, logger


def test_sensitive_transcript_is_not_written_to_logs(monkeypatch) -> None:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    monkeypatch.setattr(logger, "handlers", [handler])
    monkeypatch.setattr(logger, "level", logging.INFO)
    monkeypatch.setattr(logger, "propagate", False)

    sensitive_text = "account-number-123456789"
    log_event(
        "transcript_received",
        request_id="request-1",
        transcript=sensitive_text,
    )

    output = stream.getvalue()
    assert "request-1" in output
    assert sensitive_text not in output
