"""Configuration validation tests."""

import pytest
from pydantic import ValidationError

from voiceguard.config import Settings, load_settings


def test_invalid_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError):
        load_settings({"VOICEGUARD_LOG_LEVEL": "VERBOSE"})


def test_log_level_is_normalized() -> None:
    settings = load_settings({"VOICEGUARD_LOG_LEVEL": "debug"})
    assert settings.log_level == "DEBUG"


def test_sensitive_payload_retention_is_configurable_with_30_day_default() -> None:
    assert Settings().sensitive_payload_retention_seconds == 30 * 24 * 60 * 60
    settings = load_settings({"VOICEGUARD_SENSITIVE_PAYLOAD_RETENTION_SECONDS": "120"})
    assert settings.sensitive_payload_retention_seconds == 120


def test_invalid_sensitive_payload_retention_is_rejected() -> None:
    with pytest.raises(ValidationError):
        load_settings({"VOICEGUARD_SENSITIVE_PAYLOAD_RETENTION_SECONDS": "0"})


def test_settings_are_immutable() -> None:
    settings = Settings()
    with pytest.raises(ValidationError):
        settings.log_level = "DEBUG"
