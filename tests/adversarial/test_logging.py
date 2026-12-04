"""Adversarial input checks for log field allowlisting."""

import logging
from io import StringIO

from voiceguard.observability.logging import log_event, logger


def test_untrusted_fields_cannot_inject_log_payload(monkeypatch) -> None:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    monkeypatch.setattr(logger, "handlers", [handler])
    monkeypatch.setattr(logger, "level", logging.INFO)
    monkeypatch.setattr(logger, "propagate", False)

    log_event(
        "request_received",
        request_id="request-2",
        transcript='"},"level":"CRITICAL","forged":true',
        customer_name="not-allowed",
    )

    output = stream.getvalue()
    assert '"event": "request_received"' in output
    assert '"request_id": "request-2"' in output
    assert "forged" not in output
    assert "not-allowed" not in output
