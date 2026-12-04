"""Centralized application configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voiceguard import __version__

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def project_version() -> str:
    """Return installed package metadata, with a source-tree fallback."""
    try:
        return version("voiceguard-ai-safety")
    except PackageNotFoundError:
        return __version__


class Settings(BaseModel):
    """Validated settings sourced from the process environment."""

    model_config = ConfigDict(frozen=True)

    service_name: str = "VoiceGuard"
    log_level: LogLevel = "INFO"
    version: str = __version__
    database_path: str = "data/voiceguard.sqlite3"
    database_busy_timeout_ms: int = Field(default=250, ge=1, le=30_000)
    database_write_retries: int = Field(default=2, ge=0, le=10)
    sensitive_payload_retention_seconds: int = Field(
        default=2_592_000,
        ge=1,
        le=315_360_000,
    )
    max_processing_attempts: int = Field(default=3, ge=1, le=20)
    processing_lease_seconds: int = Field(default=60, ge=1, le=86_400)
    retry_base_seconds: float = Field(default=1.0, gt=0, le=3_600)
    retry_max_seconds: float = Field(default=30.0, gt=0, le=86_400)

    @field_validator("database_path")
    @classmethod
    def validate_database_path(cls, value: str) -> str:
        if not value.strip() or value == ":memory:":
            raise ValueError(
                "database_path must be a file path; in-memory databases are unsupported"
            )
        return str(Path(value))

    @model_validator(mode="after")
    def validate_retry_bounds(self) -> Settings:
        if self.retry_max_seconds < self.retry_base_seconds:
            raise ValueError(
                "retry_max_seconds must be greater than or equal to retry_base_seconds"
            )
        return self


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Load and validate settings without exposing environment values in errors."""
    values = os.environ if environ is None else environ
    log_level = values.get("VOICEGUARD_LOG_LEVEL", "INFO").upper()
    return Settings(
        service_name="VoiceGuard",
        log_level=log_level,  # Pydantic validates values from the environment.
        version=project_version(),
        database_path=values.get("VOICEGUARD_DATABASE_PATH", "data/voiceguard.sqlite3"),
        database_busy_timeout_ms=values.get("VOICEGUARD_DATABASE_BUSY_TIMEOUT_MS", "250"),
        database_write_retries=values.get("VOICEGUARD_DATABASE_WRITE_RETRIES", "2"),
        sensitive_payload_retention_seconds=values.get(
            "VOICEGUARD_SENSITIVE_PAYLOAD_RETENTION_SECONDS",
            "2592000",
        ),
        max_processing_attempts=values.get("VOICEGUARD_MAX_PROCESSING_ATTEMPTS", "3"),
        processing_lease_seconds=values.get("VOICEGUARD_PROCESSING_LEASE_SECONDS", "60"),
        retry_base_seconds=values.get("VOICEGUARD_RETRY_BASE_SECONDS", "1.0"),
        retry_max_seconds=values.get("VOICEGUARD_RETRY_MAX_SECONDS", "30.0"),
    )
