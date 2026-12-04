"""SQLite repository lifecycle and concurrency tests."""

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voiceguard.config import Settings, load_settings
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.main import _retention_maintenance_loop, create_app
from voiceguard.processing.service import PROCESSING_VERSION
from voiceguard.storage.migrations import MIGRATIONS
from voiceguard.storage.models import (
    AttemptOutcome,
    DatabaseBusyError,
    InvalidStateTransition,
    SubmissionState,
)
from voiceguard.storage.repository import SQLiteRepository


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2025, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **delta: int) -> None:
        self.value += timedelta(**delta)


def transcript(text: str = "Hello, this is a fictional sample.") -> dict[str, object]:
    return {
        "conversation_id": "storage-conversation",
        "turns": [
            {
                "turn_id": "turn-1",
                "turn_index": 0,
                "speaker_role": "customer",
                "text": text,
            }
        ],
    }


def make_repository(
    database_path,
    *,
    clock: MutableClock | None = None,
    max_attempts: int = 3,
    lease_seconds: int = 10,
    busy_timeout_ms: int = 50,
    write_retries: int = 1,
) -> SQLiteRepository:
    repository = SQLiteRepository(
        database_path,
        clock=clock,
        max_attempts=max_attempts,
        lease_seconds=lease_seconds,
        retry_base_seconds=1,
        retry_max_seconds=4,
        busy_timeout_ms=busy_timeout_ms,
        write_retries=write_retries,
        sleep=lambda _: None,
    )
    assert repository.initialize() == 4
    return repository


def test_submission_is_idempotent_and_payload_is_separate(tmp_path) -> None:
    repository = make_repository(tmp_path / "store.sqlite3")
    result = ingest_transcript(transcript("Fictional marker 483729"))

    first = repository.create_or_get_submission(result)
    duplicate = repository.create_or_get_submission(result)

    assert first.duplicate is False
    assert duplicate.duplicate is True
    assert duplicate.submission.submission_id == first.submission.submission_id
    assert first.submission.state is SubmissionState.RECEIVED
    assert repository.get_audit_for_submission(first.submission.submission_id) is None
    stored_payload = repository.get_sensitive_payload(first.submission.submission_id)
    assert stored_payload is not None
    assert "Fictional marker 483729" in stored_payload


def test_submission_endpoints_do_not_return_transcript_payload(tmp_path) -> None:
    settings = Settings(database_path=str(tmp_path / "api.sqlite3"))
    text = "Private fictional marker 483729"

    with TestClient(create_app(settings)) as client:
        created = client.post("/v1/submissions", json=transcript(text))
        submission_id = created.json()["submission_id"]
        duplicate = client.post("/v1/submissions", json=transcript(text))
        fetched = client.get(f"/v1/submissions/{submission_id}")

    assert created.status_code == 201
    assert created.json()["state"] == "received"
    assert created.json()["duplicate"] is False
    assert duplicate.status_code == 200
    assert duplicate.json()["duplicate"] is True
    assert fetched.status_code == 200
    for response in (created, duplicate, fetched):
        assert text not in response.text
        assert "payload_json" not in response.text
    assert fetched.json()["audit_id"] is None


def test_default_database_is_file_backed_and_created_at_working_directory(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = load_settings({})

    assert Path(settings.database_path) == Path("data") / "voiceguard.sqlite3"
    assert not Path(settings.database_path).is_absolute()
    assert settings.database_path != ":memory:"

    with TestClient(create_app(settings)):
        database_path = tmp_path / "data" / "voiceguard.sqlite3"
        assert database_path.is_file()
        with sqlite3.connect(database_path) as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute(
                "SELECT MAX(version) FROM schema_migrations"
            ).fetchone()[0] == 4


def test_file_backed_submission_and_duplicate_survive_application_restart(tmp_path) -> None:
    database_path = tmp_path / "persistent.sqlite3"
    settings = Settings(database_path=str(database_path))
    payload = transcript("Restart-persistence fictional marker 483729")

    with TestClient(create_app(settings)) as first_client:
        first_response = first_client.post("/v1/submissions", json=payload)
        first_body = first_response.json()

    assert first_response.status_code == 201
    reopened = make_repository(database_path)
    submission = reopened.get_submission(first_body["submission_id"])
    assert submission is not None
    assert submission.state is SubmissionState.RECEIVED
    assert submission.source_sha256 == first_body["source_sha256"]
    assert submission.normalized_text_sha256 == first_body["normalized_text_sha256"]
    assert reopened.sensitive_payload_available(submission.submission_id)
    assert "Restart-persistence fictional marker 483729" in (
        reopened.get_sensitive_payload(submission.submission_id) or ""
    )

    with TestClient(create_app(settings)) as restarted_client:
        repeated_response = restarted_client.post("/v1/submissions", json=payload)
    assert repeated_response.status_code == 200
    assert repeated_response.json()["duplicate"] is True
    assert repeated_response.json()["submission_id"] == submission.submission_id


def test_payload_deletion_and_retention_record_survive_repository_restart(tmp_path) -> None:
    database_path = tmp_path / "durable-retention.sqlite3"
    repository = make_repository(database_path)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-a",
    )
    assert lease.attempt is not None
    audit = repository.complete_audit(
        created.submission.submission_id,
        lease.attempt.attempt_id,
        final_classification="human_review",
        verification_summary={"status": "unverified"},
        finding_metadata=[{"finding": "fictional"}],
    )
    assert repository.sensitive_payload_available(created.submission.submission_id)
    assert repository.delete_sensitive_payload(
        created.submission.submission_id,
        policy_identifier="retention-test-v1",
    )

    reopened = make_repository(database_path)
    submission = reopened.get_submission(created.submission.submission_id)
    assert submission is not None
    assert submission.state is SubmissionState.COMPLETED
    assert submission.audit_id == audit.audit_id
    assert not reopened.sensitive_payload_available(created.submission.submission_id)
    assert reopened.get_sensitive_payload(created.submission.submission_id) is None
    assert reopened.get_audit(audit.audit_id) == audit
    retention = reopened.get_retention_events(created.submission.submission_id)
    assert len(retention) == 1
    assert retention[0]["deletion_status"] == "deleted"


def test_concurrent_submission_requests_and_restart_are_idempotent(tmp_path) -> None:
    database_path = tmp_path / "concurrent-api.sqlite3"
    settings = Settings(database_path=str(database_path))
    clients = [TestClient(create_app(settings)), TestClient(create_app(settings))]
    barrier = threading.Barrier(2)

    with clients[0], clients[1]:
        for client in clients:
            client.get("/health")

        def submit(client: TestClient):
            barrier.wait()
            return client.post("/v1/submissions", json=transcript())

        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(submit, clients))

    assert sorted(response.status_code for response in responses) == [200, 201]
    assert len({response.json()["submission_id"] for response in responses}) == 1

    with TestClient(create_app(settings)) as restarted_client:
        repeated = restarted_client.post("/v1/submissions", json=transcript())
    assert repeated.status_code == 200
    assert repeated.json()["duplicate"] is True


def test_submission_api_rejects_invalid_transcript(tmp_path) -> None:
    settings = Settings(database_path=str(tmp_path / "invalid-api.sqlite3"))
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/submissions",
            json={"conversation_id": "invalid", "turns": []},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_transcript"


def test_completed_audit_is_atomic_and_append_only(tmp_path) -> None:
    database_path = tmp_path / "audit.sqlite3"
    repository = make_repository(database_path)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-a",
    )
    assert lease.attempt is not None

    audit = repository.complete_audit(
        created.submission.submission_id,
        lease.attempt.attempt_id,
        final_classification="human_review",
        verification_summary={"status": "unverified"},
        finding_metadata=[{"finding": "example"}],
    )

    submission = repository.get_submission(created.submission.submission_id)
    assert submission is not None
    assert submission.state is SubmissionState.COMPLETED
    assert submission.audit_id == audit.audit_id
    assert repository.get_audit_for_submission(created.submission.submission_id) == audit
    assert [event["event_type"] for event in repository.get_audit_events(
        created.submission.submission_id
    )][-2:] == ["processing_attempt_completed", "audit_completed"]
    assert repository.get_processing_attempts(created.submission.submission_id)[0].outcome is (
        AttemptOutcome.COMPLETED
    )

    with sqlite3.connect(database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE audit_records SET final_classification = 'safe' WHERE audit_id = ?",
                (audit.audit_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM audit_records WHERE audit_id = ?", (audit.audit_id,))
    with pytest.raises(InvalidStateTransition):
        repository.complete_audit(
            created.submission.submission_id,
            lease.attempt.attempt_id,
            final_classification="safe",
            verification_summary={},
            finding_metadata=[],
        )


def test_processing_migration_preserves_existing_audit_references(tmp_path) -> None:
    database_path = tmp_path / "v3-migration.sqlite3"
    repository = SQLiteRepository(database_path)
    connection = repository._connect()
    try:
        connection.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        MIGRATIONS[0][1](connection)
        MIGRATIONS[1][1](connection)
        connection.execute(
            """
            INSERT INTO submissions(
                submission_id, submission_key, conversation_id, source_sha256,
                normalized_text_sha256, transcript_schema_version, policy_version_id,
                policy_version_hash, model_version_id, model_version_hash,
                processing_schema_version, state, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'received', ?, ?)
            """,
            (
                "existing-submission",
                "a" * 64,
                "existing-conversation",
                "b" * 64,
                "c" * 64,
                "1",
                "policy-v1",
                "d" * 64,
                "detectors-v1",
                "e" * 64,
                "processing-v1",
                "2025-01-01T00:00:00Z",
                "2025-01-01T00:00:00Z",
            ),
        )
        connection.execute(
            """
            INSERT INTO audit_records(
                audit_id, submission_id, conversation_id, source_sha256,
                normalized_text_sha256, policy_version_id, policy_version_hash,
                model_version_id, model_version_hash, schema_version,
                final_classification, verification_summary_json,
                finding_metadata_json, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "existing-audit",
                "existing-submission",
                "existing-conversation",
                "b" * 64,
                "c" * 64,
                "policy-v1",
                "d" * 64,
                "detectors-v1",
                "e" * 64,
                "1",
                "human_review",
                "{}",
                "[]",
                "2025-01-01T00:00:00Z",
            ),
        )
        connection.execute(
            """
            UPDATE submissions SET state = 'completed', audit_id = ?
            WHERE submission_id = ?
            """,
            ("existing-audit", "existing-submission"),
        )
        connection.execute(
            """
            INSERT INTO audit_events(
                event_id, submission_id, audit_id, event_type, event_data_json, created_at
            ) VALUES (?, ?, ?, 'audit_completed', '{}', ?)
            """,
            (
                "existing-audit-event",
                "existing-submission",
                "existing-audit",
                "2025-01-01T00:00:00Z",
            ),
        )
        connection.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (1, ?)",
            ("2025-01-01T00:00:00Z",),
        )
        connection.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (2, ?)",
            ("2025-01-01T00:00:00Z",),
        )
    finally:
        connection.close()

    assert repository.initialize() == 4
    assert repository.get_audit("existing-audit") is not None
    assert [
        event["event_id"]
        for event in repository.get_audit_events("existing-submission")
    ] == ["existing-audit-event"]
    connection = repository._connect()
    try:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE audit_records SET final_classification = 'safe' WHERE audit_id = ?",
                ("existing-audit",),
            )
    finally:
        connection.close()


def test_audit_completion_rolls_back_all_writes_and_can_be_retried(
    tmp_path,
    monkeypatch,
) -> None:
    repository = make_repository(tmp_path / "rollback.sqlite3")
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-a",
    )
    assert lease.attempt is not None
    original_append = SQLiteRepository._append_event

    def fail_on_audit_event(connection, **kwargs):
        if kwargs["event_type"] == "audit_completed":
            raise RuntimeError("injected audit-event failure")
        return original_append(connection, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(
            SQLiteRepository,
            "_append_event",
            staticmethod(fail_on_audit_event),
        )
        with pytest.raises(RuntimeError, match="injected audit-event failure"):
            repository.complete_audit(
                created.submission.submission_id,
                lease.attempt.attempt_id,
                final_classification="human_review",
                verification_summary={"status": "unverified"},
                finding_metadata=[],
            )

    unchanged = repository.get_submission(created.submission.submission_id)
    assert unchanged is not None
    assert unchanged.state is SubmissionState.PROCESSING
    assert unchanged.audit_id is None
    assert repository.get_audit_for_submission(created.submission.submission_id) is None
    assert not any(
        event["event_type"] in {"processing_attempt_completed", "audit_completed"}
        for event in repository.get_audit_events(created.submission.submission_id)
    )

    audit = repository.complete_audit(
        created.submission.submission_id,
        lease.attempt.attempt_id,
        final_classification="human_review",
        verification_summary={"status": "unverified"},
        finding_metadata=[],
    )
    assert repository.get_submission(created.submission.submission_id).audit_id == audit.audit_id


def test_payload_deletion_appends_retention_event(tmp_path) -> None:
    repository = make_repository(tmp_path / "retention.sqlite3")
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    assert repository.delete_sensitive_payload(
        created.submission.submission_id,
        policy_identifier="test-retention-v1",
    )

    assert repository.get_sensitive_payload(created.submission.submission_id) is None
    events = repository.get_retention_events(created.submission.submission_id)
    assert len(events) == 1
    assert events[0]["deletion_status"] == "deleted"
    assert len(events[0]["payload_hash_before_deletion"]) == 64
    with sqlite3.connect(repository.database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "DELETE FROM retention_events WHERE retention_event_id = ?",
                (events[0]["retention_event_id"],),
            )
    assert repository.delete_sensitive_payload(
        created.submission.submission_id,
        policy_identifier="test-retention-v1",
    ) is False


def test_expired_payload_cleanup_respects_ttl_and_is_idempotent(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(tmp_path / "retention-ttl.sqlite3", clock=clock)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    submission_id = created.submission.submission_id

    clock.advance(seconds=59)
    assert repository.delete_expired_sensitive_payloads(retention_seconds=60) == 0
    assert repository.get_sensitive_payload(submission_id) is not None

    clock.advance(seconds=1)
    assert repository.delete_expired_sensitive_payloads(retention_seconds=60) == 1
    assert repository.get_sensitive_payload(submission_id) is None
    assert repository.delete_expired_sensitive_payloads(retention_seconds=60) == 0
    events = repository.get_retention_events(submission_id)
    assert len(events) == 1
    assert events[0]["policy_identifier"] == "sensitive-payload-retention-v1-60s"


def test_expiry_cleanup_preserves_active_processing_payload(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(
        tmp_path / "retention-active.sqlite3",
        clock=clock,
        lease_seconds=10,
    )
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-active",
    )
    assert lease.attempt is not None

    clock.advance(seconds=5)
    assert repository.delete_expired_sensitive_payloads(retention_seconds=1) == 0
    assert repository.sensitive_payload_available(created.submission.submission_id)

    clock.advance(seconds=6)
    assert repository.delete_expired_sensitive_payloads(retention_seconds=1) == 1
    assert not repository.sensitive_payload_available(created.submission.submission_id)


def test_concurrent_expiry_cleanup_appends_one_retention_event(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(tmp_path / "retention-concurrent.sqlite3", clock=clock)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    clock.advance(seconds=61)
    barrier = threading.Barrier(2)

    def cleanup() -> int:
        barrier.wait()
        return repository.delete_expired_sensitive_payloads(retention_seconds=60)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: cleanup(), range(2)))

    assert sorted(results) == [0, 1]
    assert len(repository.get_retention_events(created.submission.submission_id)) == 1
    assert not repository.sensitive_payload_available(created.submission.submission_id)


def test_expiry_cleanup_rolls_back_event_when_payload_delete_fails(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(tmp_path / "retention-rollback.sqlite3", clock=clock)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    clock.advance(seconds=61)
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            """
            CREATE TRIGGER simulated_retention_delete_failure
            BEFORE DELETE ON sensitive_payloads
            BEGIN
                SELECT RAISE(ABORT, 'simulated deletion failure');
            END
            """
        )

    with pytest.raises(sqlite3.IntegrityError, match="simulated deletion failure"):
        repository.delete_expired_sensitive_payloads(retention_seconds=60)

    assert repository.sensitive_payload_available(created.submission.submission_id)
    assert repository.get_retention_events(created.submission.submission_id) == []


def test_application_startup_expires_payloads_and_reports_unavailable_content(
    tmp_path,
) -> None:
    clock = MutableClock()
    database_path = tmp_path / "runtime-retention.sqlite3"
    app = create_app(
        Settings(
            database_path=str(database_path),
            sensitive_payload_retention_seconds=60,
        )
    )
    repository = app.state.repository
    repository._clock = clock
    assert repository.initialize() == 4
    processing_service = app.state.processing_service
    registry, _, _, _ = processing_service._components()
    pending_transcript = transcript("Pending private marker 483729")
    pending = repository.create_or_get_submission(
        ingest_transcript(pending_transcript),
        policy_version_id=registry.policy_set_version,
        policy_version_hash=registry.sha256,
        model_version_id=processing_service._detector_version,
        model_version_hash=processing_service._detector_sha256,
        processing_schema_version=PROCESSING_VERSION,
    ).submission

    completed_transcript = transcript("Completed private marker 915274")
    completed = repository.create_or_get_submission(
        ingest_transcript(completed_transcript)
    ).submission
    lease = repository.acquire_processing_lease(
        completed.submission_id,
        lease_owner="worker-complete",
    )
    assert lease.attempt is not None
    audit = repository.complete_audit(
        completed.submission_id,
        lease.attempt.attempt_id,
        final_classification="human_review",
        verification_summary={"status": "unverified"},
        finding_metadata=[{"finding": "fictional"}],
    )
    clock.advance(seconds=61)

    with TestClient(app) as client:
        response = client.post("/v1/process", json=pending_transcript)

    assert response.status_code == 503
    assert response.json()["error_code"] == "transcript_payload_unavailable"
    assert "Pending private marker 483729" not in response.text
    assert not repository.sensitive_payload_available(pending.submission_id)
    assert repository.get_audit(audit.audit_id) == audit
    assert len(repository.get_retention_events(completed.submission_id)) == 1


def test_running_application_periodically_deletes_expired_payloads(
    tmp_path,
    monkeypatch,
) -> None:
    clock = MutableClock()
    repository = make_repository(tmp_path / "periodic-retention.sqlite3", clock=clock)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    sleep_calls = 0

    async def advance_clock_then_cancel(_: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 1:
            clock.advance(seconds=61)
            return
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", advance_clock_then_cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_retention_maintenance_loop(repository, retention_seconds=60))

    assert not repository.sensitive_payload_available(created.submission.submission_id)
    assert len(repository.get_retention_events(created.submission.submission_id)) == 1


def test_periodic_cleanup_failure_logs_category_without_transcript_content(
    tmp_path,
    monkeypatch,
) -> None:
    clock = MutableClock()
    repository = make_repository(tmp_path / "periodic-retention-failure.sqlite3", clock=clock)
    private_text = "Cleanup failure private marker 638291"
    created = repository.create_or_get_submission(
        ingest_transcript(transcript(private_text))
    )
    clock.advance(seconds=61)
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            """
            CREATE TRIGGER simulated_periodic_delete_failure
            BEFORE DELETE ON sensitive_payloads
            BEGIN
                SELECT RAISE(ABORT, 'simulated deletion failure');
            END
            """
        )

    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        "voiceguard.main.log_event",
        lambda event, **fields: events.append((event, fields)),
    )
    sleep_calls = 0

    async def advance_clock_then_cancel(_: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 1:
            return
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", advance_clock_then_cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_retention_maintenance_loop(repository, retention_seconds=60))

    assert events == [
        ("sensitive_payload_retention_failed", {"failure_category": "IntegrityError"})
    ]
    assert private_text not in repr(events)
    assert repository.sensitive_payload_available(created.submission.submission_id)
    assert repository.get_retention_events(created.submission.submission_id) == []


def test_stale_lease_is_recovered_and_can_be_retried(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(
        tmp_path / "recovery.sqlite3",
        clock=clock,
        lease_seconds=2,
    )
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-crashed",
    )
    assert lease.attempt is not None

    clock.advance(seconds=3)
    assert repository.recover_expired_leases() == 1
    recovered = repository.get_submission(created.submission.submission_id)
    assert recovered is not None
    assert recovered.state is SubmissionState.LEASE_EXPIRED
    assert recovered.audit_id is None
    assert repository.get_processing_attempts(created.submission.submission_id)[0].outcome is (
        AttemptOutcome.EXPIRED
    )

    clock.advance(seconds=2)
    retry = repository.retry_submission(
        created.submission.submission_id,
        lease_owner="worker-retry",
    )
    assert retry.acquired
    assert retry.attempt is not None
    assert retry.attempt.attempt_sequence == 2


def test_retry_limit_becomes_terminal_without_safe_audit(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(
        tmp_path / "retry.sqlite3",
        clock=clock,
        max_attempts=2,
    )
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    first = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-a",
    )
    assert first.attempt is not None
    retryable = repository.mark_retryable_failure(
        created.submission.submission_id,
        first.attempt.attempt_id,
        failure_category="transient_io",
    )
    assert retryable.state is SubmissionState.RETRYABLE_FAILED
    assert repository.get_audit_for_submission(created.submission.submission_id) is None

    assert not repository.retry_submission(
        created.submission.submission_id,
        lease_owner="too-early",
    ).acquired
    clock.advance(seconds=2)
    second = repository.retry_submission(
        created.submission.submission_id,
        lease_owner="worker-b",
    )
    assert second.attempt is not None
    terminal = repository.mark_retryable_failure(
        created.submission.submission_id,
        second.attempt.attempt_id,
        failure_category="persistent_failure",
    )

    assert terminal.state is SubmissionState.TERMINAL_FAILED
    assert terminal.audit_id is None
    assert repository.get_audit_for_submission(created.submission.submission_id) is None


def test_concurrent_duplicate_submissions_create_one_row(tmp_path) -> None:
    repository = make_repository(tmp_path / "concurrent.sqlite3")
    ingestion = ingest_transcript(transcript())

    with ThreadPoolExecutor(max_workers=8) as executor:
        creations = list(executor.map(
            lambda _: repository.create_or_get_submission(ingestion),
            range(16),
        ))

    assert len({item.submission.submission_id for item in creations}) == 1
    assert sum(not item.duplicate for item in creations) == 1


def test_concurrent_workers_acquire_only_one_lease(tmp_path) -> None:
    repository = make_repository(tmp_path / "lease-race.sqlite3")
    created = repository.create_or_get_submission(ingest_transcript(transcript()))

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(
            lambda index: repository.acquire_processing_lease(
                created.submission.submission_id,
                lease_owner=f"worker-{index}",
            ),
            range(8),
        ))

    assert sum(result.acquired for result in results) == 1
    assert len(repository.get_processing_attempts(created.submission.submission_id)) == 1


def test_database_constraints_reject_duplicate_submission_attempt_and_audit(tmp_path) -> None:
    database_path = tmp_path / "unique-constraints.sqlite3"
    repository = make_repository(database_path)
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-a",
    )
    assert lease.attempt is not None

    with sqlite3.connect(database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
            connection.execute(
                """
                INSERT INTO submissions(
                    submission_id, submission_key, conversation_id, source_sha256,
                    normalized_text_sha256, transcript_schema_version,
                    policy_version_id, policy_version_hash, model_version_id,
                    model_version_hash, processing_schema_version, state,
                    created_at, updated_at
                )
                SELECT ?, submission_key, conversation_id, source_sha256,
                    normalized_text_sha256, transcript_schema_version,
                    policy_version_id, policy_version_hash, model_version_id,
                    model_version_hash, processing_schema_version, 'received',
                    created_at, updated_at
                FROM submissions WHERE submission_id = ?
                """,
                ("duplicate-submission", created.submission.submission_id),
            )
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
            connection.execute(
                """
                INSERT INTO processing_attempts(
                    attempt_id, submission_id, attempt_sequence, started_at,
                    lease_expires_at, outcome
                ) VALUES (?, ?, ?, ?, ?, 'active')
                """,
                (
                    "duplicate-active-attempt",
                    created.submission.submission_id,
                    lease.attempt.attempt_sequence + 1,
                    lease.attempt.started_at,
                    lease.attempt.lease_expires_at,
                ),
            )

    audit = repository.complete_audit(
        created.submission.submission_id,
        lease.attempt.attempt_id,
        final_classification="human_review",
        verification_summary={"status": "unverified"},
        finding_metadata=[],
    )
    with sqlite3.connect(database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
            connection.execute(
                """
                INSERT INTO audit_records(
                    audit_id, submission_id, conversation_id, source_sha256,
                    normalized_text_sha256, policy_version_id, policy_version_hash,
                    model_version_id, model_version_hash, schema_version,
                    final_classification, verification_summary_json,
                    finding_metadata_json, completed_at
                )
                SELECT ?, submission_id, conversation_id, source_sha256,
                    normalized_text_sha256, policy_version_id, policy_version_hash,
                    model_version_id, model_version_hash, schema_version,
                    final_classification, verification_summary_json,
                    finding_metadata_json, completed_at
                FROM audit_records WHERE audit_id = ?
                """,
                ("duplicate-audit", audit.audit_id),
            )


def test_expired_attempt_cannot_complete_audit(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(
        tmp_path / "stale-completion.sqlite3",
        clock=clock,
        lease_seconds=1,
    )
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-stale",
    )
    assert lease.attempt is not None
    clock.advance(seconds=2)

    with pytest.raises(InvalidStateTransition):
        repository.complete_audit(
            created.submission.submission_id,
            lease.attempt.attempt_id,
            final_classification="safe",
            verification_summary={},
            finding_metadata=[],
        )

    assert repository.get_audit_for_submission(created.submission.submission_id) is None
    assert repository.get_submission(created.submission.submission_id).state is (
        SubmissionState.PROCESSING
    )


def test_concurrent_attempts_cannot_complete_same_submission_twice(tmp_path) -> None:
    repository = make_repository(tmp_path / "completion-race.sqlite3")
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    lease = repository.acquire_processing_lease(
        created.submission.submission_id,
        lease_owner="worker-a",
    )
    assert lease.attempt is not None
    barrier = threading.Barrier(2)

    def complete_once() -> str:
        barrier.wait()
        try:
            repository.complete_audit(
                created.submission.submission_id,
                lease.attempt.attempt_id,
                final_classification="human_review",
                verification_summary={"status": "unverified"},
                finding_metadata=[],
            )
        except InvalidStateTransition:
            return "rejected"
        return "completed"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: complete_once(), range(2)))

    assert sorted(outcomes) == ["completed", "rejected"]
    assert repository.get_submission(created.submission.submission_id).state is (
        SubmissionState.COMPLETED
    )
    event_types = [
        event["event_type"]
        for event in repository.get_audit_events(created.submission.submission_id)
    ]
    assert event_types.count("processing_attempt_completed") == 1
    assert event_types.count("audit_completed") == 1


def test_busy_database_fails_after_bounded_wait(tmp_path) -> None:
    database_path = tmp_path / "busy.sqlite3"
    repository = make_repository(
        database_path,
        busy_timeout_ms=1,
        write_retries=1,
    )
    ingestion = ingest_transcript(transcript())
    lock_connection = sqlite3.connect(database_path, isolation_level=None)
    try:
        lock_connection.execute("BEGIN IMMEDIATE")
        with pytest.raises(DatabaseBusyError):
            repository.create_or_get_submission(ingestion)
    finally:
        lock_connection.rollback()
        lock_connection.close()


def test_audit_and_retention_events_reject_mutation(tmp_path) -> None:
    repository = make_repository(tmp_path / "event-trigger.sqlite3")
    created = repository.create_or_get_submission(ingest_transcript(transcript()))
    events = repository.get_audit_events(created.submission.submission_id)
    assert events
    with sqlite3.connect(repository.database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE audit_events SET event_data_json = ? WHERE event_id = ?",
                (json.dumps({"tampered": True}), events[0]["event_id"]),
            )
