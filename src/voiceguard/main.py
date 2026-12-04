"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from voiceguard.api.processing import router as processing_router
from voiceguard.api.routes import router
from voiceguard.api.submissions import router as submissions_router
from voiceguard.config import Settings, load_settings
from voiceguard.observability.logging import configure_logging, log_event
from voiceguard.processing.service import SafetyProcessingService
from voiceguard.storage.repository import SQLiteRepository

_RETENTION_SWEEP_INTERVAL_SECONDS = 300
_RETENTION_BATCH_SIZE = 500


def _run_retention_maintenance(
    repository: SQLiteRepository,
    retention_seconds: int,
) -> tuple[int, int]:
    recovered = repository.recover_expired_leases()
    deleted = repository.delete_expired_sensitive_payloads(
        retention_seconds=retention_seconds,
        batch_size=_RETENTION_BATCH_SIZE,
    )
    return recovered, deleted


async def _retention_maintenance_loop(
    repository: SQLiteRepository,
    retention_seconds: int,
) -> None:
    while True:
        await asyncio.sleep(_RETENTION_SWEEP_INTERVAL_SECONDS)
        try:
            recovered, deleted = await asyncio.to_thread(
                _run_retention_maintenance,
                repository,
                retention_seconds,
            )
        except Exception as error:
            log_event(
                "sensitive_payload_retention_failed",
                failure_category=type(error).__name__,
            )
            continue
        if recovered or deleted:
            log_event(
                "sensitive_payload_retention_completed",
                recovered_submissions=recovered,
                deleted_payload_count=deleted,
                retention_seconds=retention_seconds,
            )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the application using validated, immutable configuration."""
    app_settings = settings or load_settings()
    repository = SQLiteRepository(
        app_settings.database_path,
        busy_timeout_ms=app_settings.database_busy_timeout_ms,
        write_retries=app_settings.database_write_retries,
        max_attempts=app_settings.max_processing_attempts,
        lease_seconds=app_settings.processing_lease_seconds,
        retry_base_seconds=app_settings.retry_base_seconds,
        retry_max_seconds=app_settings.retry_max_seconds,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(app_settings)
        schema_version = repository.initialize()
        try:
            recovered_submissions, deleted_payload_count = _run_retention_maintenance(
                repository,
                app_settings.sensitive_payload_retention_seconds,
            )
        except Exception as error:
            log_event(
                "sensitive_payload_retention_failed",
                failure_category=type(error).__name__,
            )
            raise
        log_event(
            "application_starting",
            version=app_settings.version,
            log_level=app_settings.log_level,
            recovered_submissions=recovered_submissions,
            deleted_payload_count=deleted_payload_count,
            retention_seconds=app_settings.sensitive_payload_retention_seconds,
            schema_version=schema_version,
        )
        cleanup_task = asyncio.create_task(
            _retention_maintenance_loop(
                repository,
                app_settings.sensitive_payload_retention_seconds,
            )
        )
        try:
            yield
        finally:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except asyncio.CancelledError:
                pass
            log_event("application_stopping", version=app_settings.version)

    app = FastAPI(
        title=app_settings.service_name,
        version=app_settings.version,
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.repository = repository
    app.state.processing_service = SafetyProcessingService(repository)
    app.include_router(router)
    app.include_router(submissions_router)
    app.include_router(processing_router)
    return app


app = create_app()
