"""Configuration edge-case tests."""

import pytest
from pydantic import ValidationError

from voiceguard.config import load_settings


@pytest.mark.parametrize("value", ["", "TRACE", "INFO\ntranscript"])
def test_unrecognized_log_levels_fail_validation(value: str) -> None:
    with pytest.raises(ValidationError):
        load_settings({"VOICEGUARD_LOG_LEVEL": value})
