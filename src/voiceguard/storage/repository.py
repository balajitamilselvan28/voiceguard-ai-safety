"""SQLite repository for submissions, attempts, audit history, and payloads."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from voiceguard.aggregation.models import (
    AssessmentStatus,
    ConversationAssessment,
    ReviewPriority,
)
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.review.models import (
    IneligibleAssessment,
    InvalidReviewInput,
    InvalidReviewTransition,
    ReviewClaimResult,
    ReviewConflict,
    ReviewDecision,
    ReviewDecisionResult,
    ReviewDecisionType,
    ReviewEvent,
    ReviewEventType,
    ReviewIdempotencyConflict,
    ReviewTask,
    ReviewTaskCreation,
    ReviewTaskNotFound,
    ReviewTaskStatus,
    ReviewVersionConflict,
)
from voiceguard.storage.migrations import LATEST_SCHEMA_VERSION, MIGRATIONS
from voiceguard.storage.models import (
    AttemptOutcome,
    AuditRecord,
    DatabaseBusyError,
    IdempotencyConflict,
    InvalidIdempotencyKey,
    InvalidStateTransition,
    LeaseAcquisition,
    ProcessingAttempt,
    SubmissionCreation,
    SubmissionNotFound,
    SubmissionRecord,
    SubmissionState,
)
from voiceguard.storage.submission_keys import (
    MODEL_VERSION_HASH,
    MODEL_VERSION_ID,
    POLICY_VERSION_HASH,
    POLICY_VERSION_ID,
    PROCESSING_SCHEMA_VERSION,
    generate_submission_key,
)

if TYPE_CHECKING:
    from voiceguard.processing.models import ProcessingAssessmentRecord, ProcessingCompletion

T = TypeVar("T")
_AUDIT_CLASSIFICATIONS = frozenset(
    {
        "safe",
        "confirmed_violation",
        "possible_violation",
        "human_review",
        "no_findings_detected",
    }
)
_EVENT_TYPES = frozenset(
    {
        "verification_event",
        "human_review_event",
    }
)


def _iso_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("repository clock must return timezone-aware datetimes")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


class SQLiteRepository:
    """Short-transaction SQLite storage using one connection per operation."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        busy_timeout_ms: int = 250,
        write_retries: int = 2,
        max_attempts: int = 3,
        lease_seconds: int = 60,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        path = str(database_path)
        if not path.strip() or path == ":memory:":
            raise ValueError("database_path must identify a file-backed SQLite database")
        if busy_timeout_ms < 1 or write_retries < 0:
            raise ValueError("busy timeout must be positive and write retries non-negative")
        if max_attempts < 1 or lease_seconds < 1:
            raise ValueError("attempt and lease limits must be positive")
        if retry_base_seconds <= 0 or retry_max_seconds < retry_base_seconds:
            raise ValueError("retry bounds must be positive and maximum must be >= base")

        self.database_path = Path(path)
        self.busy_timeout_ms = busy_timeout_ms
        self.write_retries = write_retries
        self.max_attempts = max_attempts
        self.lease_seconds = lease_seconds
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self._clock = clock or (lambda: datetime.now(UTC))
        self._sleep = sleep

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            self.database_path,
            timeout=self.busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        return connection

    @staticmethod
    def _is_lock_error(error: sqlite3.OperationalError) -> bool:
        message = str(error).casefold()
        return "locked" in message or "busy" in message

    def _write(
        self,
        operation: Callable[[sqlite3.Connection], T],
        *,
        enforce_foreign_keys: bool = True,
    ) -> T:
        for retry in range(self.write_retries + 1):
            connection = self._connect()
            try:
                if not enforce_foreign_keys:
                    connection.execute("PRAGMA foreign_keys = OFF")
                connection.execute("BEGIN IMMEDIATE")
                result = operation(connection)
                if not enforce_foreign_keys and connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchone():
                    raise sqlite3.IntegrityError(
                        "schema migration introduced a foreign-key violation"
                    )
                connection.commit()
                return result
            except sqlite3.OperationalError as error:
                connection.rollback()
                if not self._is_lock_error(error):
                    raise
                if retry >= self.write_retries:
                    raise DatabaseBusyError(
                        "SQLite remained busy after bounded write retries"
                    ) from error
                self._sleep(min(0.01 * (2**retry), 0.1))
            except Exception:
                connection.rollback()
                raise
            finally:
                if not enforce_foreign_keys:
                    connection.execute("PRAGMA foreign_keys = ON")
                connection.close()
        raise DatabaseBusyError("SQLite remained busy after bounded write retries")

    def _now(self) -> datetime:
        value = self._clock()
        _iso_timestamp(value)
        return value.astimezone(UTC)

    def initialize(self) -> int:
        """Enable WAL and apply all pending versioned migrations."""
        connection = self._connect()
        try:
            journal_mode = connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if str(journal_mode).casefold() != "wal":
                raise RuntimeError("SQLite did not enable WAL journal mode")
        finally:
            connection.close()

        def create_migration_table(connection: sqlite3.Connection) -> None:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )

        self._write(create_migration_table)
        current_version = self._read_schema_version()
        if current_version > LATEST_SCHEMA_VERSION:
            raise RuntimeError(
                f"database schema {current_version} is newer than supported "
                f"schema {LATEST_SCHEMA_VERSION}"
            )

        for version, migration in MIGRATIONS:
            if version <= current_version:
                continue

            def apply(
                connection: sqlite3.Connection,
                *,
                migration_version: int = version,
                migration_function: Callable[[sqlite3.Connection], None] = migration,
            ) -> None:
                migration_function(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (migration_version, _iso_timestamp(self._now())),
                )

            self._write(apply, enforce_foreign_keys=version != 3)
        return self._read_schema_version()

    def _read_schema_version(self) -> int:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
            ).fetchone()
            return int(row["version"])
        finally:
            connection.close()

    @staticmethod
    def _submission(row: sqlite3.Row) -> SubmissionRecord:
        return SubmissionRecord(
            submission_id=row["submission_id"],
            submission_key=row["submission_key"],
            conversation_id=row["conversation_id"],
            source_sha256=row["source_sha256"],
            normalized_text_sha256=row["normalized_text_sha256"],
            transcript_schema_version=row["transcript_schema_version"],
            policy_version_id=row["policy_version_id"],
            policy_version_hash=row["policy_version_hash"],
            model_version_id=row["model_version_id"],
            model_version_hash=row["model_version_hash"],
            processing_schema_version=row["processing_schema_version"],
            state=SubmissionState(row["state"]),
            attempt_count=row["attempt_count"],
            current_attempt_id=row["current_attempt_id"],
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            audit_id=row["audit_id"],
            failure_category=row["failure_category"],
            next_retry_at=row["next_retry_at"],
        )

    @staticmethod
    def _attempt(row: sqlite3.Row) -> ProcessingAttempt:
        return ProcessingAttempt(
            attempt_id=row["attempt_id"],
            submission_id=row["submission_id"],
            attempt_sequence=row["attempt_sequence"],
            started_at=row["started_at"],
            lease_expires_at=row["lease_expires_at"],
            completed_at=row["completed_at"],
            outcome=AttemptOutcome(row["outcome"]),
            failure_category=row["failure_category"],
        )

    @staticmethod
    def _audit(row: sqlite3.Row) -> AuditRecord:
        return AuditRecord(
            audit_id=row["audit_id"],
            submission_id=row["submission_id"],
            conversation_id=row["conversation_id"],
            source_sha256=row["source_sha256"],
            normalized_text_sha256=row["normalized_text_sha256"],
            policy_version_id=row["policy_version_id"],
            policy_version_hash=row["policy_version_hash"],
            model_version_id=row["model_version_id"],
            model_version_hash=row["model_version_hash"],
            schema_version=row["schema_version"],
            final_classification=row["final_classification"],
            risk_score=row["risk_score"],
            verification_summary=row["verification_summary_json"],
            finding_metadata=row["finding_metadata_json"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection,
        *,
        submission_id: str,
        event_type: str,
        created_at: str,
        attempt_id: str | None = None,
        audit_id: str | None = None,
        event_data: Mapping[str, object] | None = None,
    ) -> str:
        event_id = str(uuid.uuid4())
        connection.execute(
            """
            INSERT INTO audit_events(
                event_id, submission_id, attempt_id, audit_id, event_type,
                event_data_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                submission_id,
                attempt_id,
                audit_id,
                event_type,
                _canonical_json(dict(event_data or {})),
                created_at,
            ),
        )
        return event_id

    @staticmethod
    def _canonical_payload(ingestion: TranscriptIngestionResult) -> str:
        transcript = ingestion.validated_transcript
        serialized = transcript.model_dump(mode="json", exclude_none=False)
        turns_by_id = {turn.turn_id: turn.model_dump(mode="json") for turn in transcript.turns}
        serialized["turns"] = [
            turns_by_id[turn_id] for turn_id in ingestion.original_turn_order
        ]
        return _canonical_json(serialized)

    @staticmethod
    def _idempotency_key_hash(idempotency_key: str | None) -> str | None:
        if idempotency_key is None:
            return None
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key.strip()
            or idempotency_key != idempotency_key.strip()
            or len(idempotency_key) > 128
            or any(ord(character) < 32 or ord(character) == 127 for character in idempotency_key)
        ):
            raise InvalidIdempotencyKey("Idempotency-Key must be 1 to 128 safe characters")
        try:
            encoded = idempotency_key.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise InvalidIdempotencyKey("Idempotency-Key must be valid Unicode") from error
        return hashlib.sha256(encoded).hexdigest()

    def create_or_get_submission(
        self,
        ingestion: TranscriptIngestionResult,
        *,
        policy_version_id: str = POLICY_VERSION_ID,
        policy_version_hash: str = POLICY_VERSION_HASH,
        model_version_id: str = MODEL_VERSION_ID,
        model_version_hash: str = MODEL_VERSION_HASH,
        processing_schema_version: str = PROCESSING_SCHEMA_VERSION,
        idempotency_key: str | None = None,
    ) -> SubmissionCreation:
        """Create a received submission once, or return its idempotent duplicate."""
        submission_key = generate_submission_key(
            ingestion,
            policy_version_hash=policy_version_hash,
            model_version_hash=model_version_hash,
            processing_schema_version=processing_schema_version,
        )
        idempotency_key_hash = self._idempotency_key_hash(idempotency_key)
        payload_json = self._canonical_payload(ingestion)
        payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()

        def create(connection: sqlite3.Connection) -> SubmissionCreation:
            if idempotency_key_hash is not None:
                idempotency_row = connection.execute(
                    """
                    SELECT request_sha256, submission_id
                    FROM submission_idempotency_keys
                    WHERE idempotency_key_hash = ?
                    """,
                    (idempotency_key_hash,),
                ).fetchone()
                if idempotency_row is not None:
                    if idempotency_row["request_sha256"] != submission_key:
                        raise IdempotencyConflict(
                            "Idempotency-Key was already used for different input"
                        )
                    existing = connection.execute(
                        "SELECT * FROM submissions WHERE submission_id = ?",
                        (idempotency_row["submission_id"],),
                    ).fetchone()
                    if existing is None:
                        raise RuntimeError("idempotency mapping references a missing submission")
                    return SubmissionCreation(self._submission(existing), duplicate=True)

            existing = connection.execute(
                "SELECT * FROM submissions WHERE submission_key = ?",
                (submission_key,),
            ).fetchone()
            if existing is not None:
                if idempotency_key_hash is not None:
                    connection.execute(
                        """
                        INSERT INTO submission_idempotency_keys(
                            idempotency_key_hash, request_sha256, submission_id, created_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (
                            idempotency_key_hash,
                            submission_key,
                            existing["submission_id"],
                            _iso_timestamp(self._now()),
                        ),
                    )
                return SubmissionCreation(self._submission(existing), duplicate=True)

            now = _iso_timestamp(self._now())
            submission_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO submissions(
                    submission_id, submission_key, conversation_id, source_sha256,
                    normalized_text_sha256, transcript_schema_version,
                    policy_version_id, policy_version_hash, model_version_id,
                    model_version_hash, processing_schema_version, state,
                    attempt_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'received', 0, ?, ?)
                """,
                (
                    submission_id,
                    submission_key,
                    ingestion.validated_transcript.conversation_id,
                    ingestion.source_sha256,
                    ingestion.normalized_text_sha256,
                    ingestion.schema_version,
                    policy_version_id,
                    policy_version_hash,
                    model_version_id,
                    model_version_hash,
                    processing_schema_version,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO sensitive_payloads(
                    payload_id, submission_id, payload_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), submission_id, payload_hash, payload_json, now),
            )
            if idempotency_key_hash is not None:
                connection.execute(
                    """
                    INSERT INTO submission_idempotency_keys(
                        idempotency_key_hash, request_sha256, submission_id, created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (idempotency_key_hash, submission_key, submission_id, now),
                )
            self._append_event(
                connection,
                submission_id=submission_id,
                event_type="submission_received",
                created_at=now,
                event_data={
                    "source_sha256": ingestion.source_sha256,
                    "normalized_text_sha256": ingestion.normalized_text_sha256,
                },
            )
            row = connection.execute(
                "SELECT * FROM submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            return SubmissionCreation(self._submission(row), duplicate=False)

        return self._write(create)

    def get_submission(self, submission_id: str) -> SubmissionRecord | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            return self._submission(row) if row is not None else None
        finally:
            connection.close()

    def get_submission_by_key(self, submission_key: str) -> SubmissionRecord | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM submissions WHERE submission_key = ?",
                (submission_key,),
            ).fetchone()
            return self._submission(row) if row is not None else None
        finally:
            connection.close()

    def get_sensitive_payload(self, submission_id: str) -> str | None:
        """Return the raw stored payload only to trusted repository callers."""
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT payload_json FROM sensitive_payloads WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            return str(row["payload_json"]) if row is not None else None
        finally:
            connection.close()

    def sensitive_payload_available(self, submission_id: str) -> bool:
        connection = self._connect()
        try:
            return (
                connection.execute(
                    "SELECT 1 FROM sensitive_payloads WHERE submission_id = ?",
                    (submission_id,),
                ).fetchone()
                is not None
            )
        finally:
            connection.close()

    def _delete_sensitive_payload_in_transaction(
        self,
        connection: sqlite3.Connection,
        submission_id: str,
        *,
        policy_identifier: str,
        deleted_at: str,
    ) -> bool:
        payload = connection.execute(
            """
            SELECT payload_hash FROM sensitive_payloads WHERE submission_id = ?
            """,
            (submission_id,),
        ).fetchone()
        if payload is None:
            return False
        submission = connection.execute(
            "SELECT audit_id FROM submissions WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
        if submission is None:
            raise RuntimeError("sensitive payload references a missing submission")
        connection.execute(
            """
            INSERT INTO retention_events(
                retention_event_id, submission_id, audit_id, payload_category,
                deleted_at, deletion_status, payload_hash_before_deletion,
                policy_identifier
            ) VALUES (?, ?, ?, 'transcript', ?, 'deleted', ?, ?)
            """,
            (
                str(uuid.uuid4()),
                submission_id,
                submission["audit_id"],
                deleted_at,
                payload["payload_hash"],
                policy_identifier,
            ),
        )
        result = connection.execute(
            "DELETE FROM sensitive_payloads WHERE submission_id = ?",
            (submission_id,),
        )
        if result.rowcount != 1:
            raise RuntimeError("sensitive payload deletion did not remove exactly one row")
        return True

    def delete_sensitive_payload(
        self,
        submission_id: str,
        *,
        policy_identifier: str,
    ) -> bool:
        """Delete a transcript payload and append a retention record atomically."""
        if not policy_identifier.strip() or len(policy_identifier) > 128:
            raise ValueError("policy_identifier must contain 1 to 128 characters")

        def delete(connection: sqlite3.Connection) -> bool:
            return self._delete_sensitive_payload_in_transaction(
                connection,
                submission_id,
                policy_identifier=policy_identifier,
                deleted_at=_iso_timestamp(self._now()),
            )

        return self._write(delete)

    def delete_expired_sensitive_payloads(
        self,
        *,
        retention_seconds: int,
        batch_size: int = 500,
    ) -> int:
        """Delete expired, non-active payloads with their retention events atomically."""
        if (
            isinstance(retention_seconds, bool)
            or not isinstance(retention_seconds, int)
            or retention_seconds < 1
        ):
            raise ValueError("retention_seconds must be a positive integer")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not 1 <= batch_size <= 10_000
        ):
            raise ValueError("batch_size must be between 1 and 10000")

        now = self._now()
        now_value = _iso_timestamp(now)
        cutoff = _iso_timestamp(now - timedelta(seconds=retention_seconds))
        policy_identifier = f"sensitive-payload-retention-v1-{retention_seconds}s"

        def delete_expired(connection: sqlite3.Connection) -> int:
            expired = connection.execute(
                """
                SELECT payload.submission_id
                FROM sensitive_payloads AS payload
                JOIN submissions AS submission
                    ON submission.submission_id = payload.submission_id
                WHERE payload.created_at <= ?
                    AND (
                        submission.state <> 'processing'
                        OR (
                            submission.lease_expires_at IS NOT NULL
                            AND submission.lease_expires_at <= ?
                        )
                    )
                ORDER BY payload.created_at, payload.submission_id
                LIMIT ?
                """,
                (cutoff, now_value, batch_size),
            ).fetchall()
            deleted_at = _iso_timestamp(self._now())
            return sum(
                self._delete_sensitive_payload_in_transaction(
                    connection,
                    str(row["submission_id"]),
                    policy_identifier=policy_identifier,
                    deleted_at=deleted_at,
                )
                for row in expired
            )

        return self._write(delete_expired)

    def _retry_delay(self, attempt_count: int) -> float:
        return min(
            self.retry_base_seconds * (2 ** max(0, attempt_count - 1)),
            self.retry_max_seconds,
        )

    @staticmethod
    def _submission_row(
        connection: sqlite3.Connection,
        submission_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM submissions WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
        if row is None:
            raise SubmissionNotFound(f"submission {submission_id!r} does not exist")
        return row

    def _start_attempt(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        now: datetime,
        lease_owner: str,
    ) -> LeaseAcquisition:
        attempt_sequence = int(row["attempt_count"]) + 1
        if attempt_sequence > self.max_attempts:
            raise InvalidStateTransition("submission exceeded the configured retry limit")
        started_at = _iso_timestamp(now)
        lease_expires_at = _iso_timestamp(now + timedelta(seconds=self.lease_seconds))
        attempt_id = str(uuid.uuid4())
        connection.execute(
            """
            INSERT INTO processing_attempts(
                attempt_id, submission_id, attempt_sequence, started_at,
                lease_expires_at, outcome
            ) VALUES (?, ?, ?, ?, ?, 'active')
            """,
            (
                attempt_id,
                row["submission_id"],
                attempt_sequence,
                started_at,
                lease_expires_at,
            ),
        )
        connection.execute(
            """
            UPDATE submissions SET state = 'processing', attempt_count = ?,
                current_attempt_id = ?, lease_owner = ?, lease_expires_at = ?,
                updated_at = ?, failure_category = NULL, next_retry_at = NULL
            WHERE submission_id = ?
            """,
            (
                attempt_sequence,
                attempt_id,
                lease_owner,
                lease_expires_at,
                started_at,
                row["submission_id"],
            ),
        )
        event_type = "processing_started" if attempt_sequence == 1 else "retry_started"
        self._append_event(
            connection,
            submission_id=row["submission_id"],
            attempt_id=attempt_id,
            event_type=event_type,
            created_at=started_at,
            event_data={"attempt_sequence": attempt_sequence},
        )
        submission = self._submission_row(connection, row["submission_id"])
        attempt = connection.execute(
            "SELECT * FROM processing_attempts WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        return LeaseAcquisition(
            submission=self._submission(submission),
            attempt=self._attempt(attempt),
            acquired=True,
        )

    def _expire_processing_row(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        now: datetime,
    ) -> bool:
        """Expire a stale lease or mark a processing row with no active attempt orphaned."""
        now_value = _iso_timestamp(now)
        attempt = None
        if row["current_attempt_id"] is not None:
            attempt = connection.execute(
                """
                SELECT * FROM processing_attempts
                WHERE attempt_id = ? AND submission_id = ? AND outcome = 'active'
                """,
                (row["current_attempt_id"], row["submission_id"]),
            ).fetchone()

        referenced_attempt_exists = attempt is not None
        if attempt is None:
            attempt = connection.execute(
                """
                SELECT * FROM processing_attempts
                WHERE submission_id = ? AND outcome = 'active'
                """,
                (row["submission_id"],),
            ).fetchone()

        lease_expired = referenced_attempt_exists and attempt is not None and (
            row["lease_expires_at"] is None
            or attempt["lease_expires_at"] is None
            or _parse_timestamp(row["lease_expires_at"]) <= now
            or _parse_timestamp(attempt["lease_expires_at"]) <= now
        )
        if lease_expired:
            connection.execute(
                """
                UPDATE processing_attempts SET outcome = 'expired',
                    completed_at = ?, failure_category = 'lease_expired'
                WHERE attempt_id = ? AND outcome = 'active'
                """,
                (now_value, attempt["attempt_id"]),
            )
            event_type = "processing_lease_expired"
            new_state = (
                "terminal_failed"
                if row["attempt_count"] >= self.max_attempts
                else "lease_expired"
            )
            failure_category = "lease_expired"
        else:
            if attempt is not None:
                connection.execute(
                    """
                    UPDATE processing_attempts SET outcome = 'expired',
                        completed_at = ?, failure_category = 'orphaned'
                    WHERE attempt_id = ? AND outcome = 'active'
                    """,
                    (now_value, attempt["attempt_id"]),
                )
            event_type = "submission_orphaned"
            new_state = (
                "terminal_failed"
                if row["attempt_count"] >= self.max_attempts
                else "orphaned"
            )
            failure_category = "orphaned"

        next_retry_at = None
        if new_state != "terminal_failed":
            next_retry_at = _iso_timestamp(
                now + timedelta(seconds=self._retry_delay(int(row["attempt_count"])))
            )
        connection.execute(
            """
            UPDATE submissions SET state = ?, current_attempt_id = NULL,
                lease_owner = NULL, lease_expires_at = NULL, updated_at = ?,
                failure_category = ?, next_retry_at = ?
            WHERE submission_id = ?
            """,
            (
                new_state,
                now_value,
                failure_category,
                next_retry_at,
                row["submission_id"],
            ),
        )
        self._append_event(
            connection,
            submission_id=row["submission_id"],
            attempt_id=attempt["attempt_id"] if attempt is not None else None,
            event_type=event_type,
            created_at=now_value,
            event_data={"state": new_state},
        )
        return True

    @staticmethod
    def _processing_lease_is_stale(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        now: datetime,
    ) -> bool:
        if row["lease_expires_at"] is None or _parse_timestamp(row["lease_expires_at"]) <= now:
            return True
        attempt = connection.execute(
            """
            SELECT lease_expires_at FROM processing_attempts
            WHERE attempt_id = ? AND submission_id = ? AND outcome = 'active'
            """,
            (row["current_attempt_id"], row["submission_id"]),
        ).fetchone()
        return (
            attempt is None
            or attempt["lease_expires_at"] is None
            or _parse_timestamp(attempt["lease_expires_at"]) <= now
        )

    def recover_expired_leases(self) -> int:
        """Mark expired or orphaned processing rows during startup recovery."""
        now = self._now()

        def recover(connection: sqlite3.Connection) -> int:
            now_value = _iso_timestamp(now)
            rows = connection.execute(
                """
                SELECT s.* FROM submissions AS s
                LEFT JOIN processing_attempts AS a
                    ON a.attempt_id = s.current_attempt_id
                    AND a.submission_id = s.submission_id
                    AND a.outcome = 'active'
                WHERE s.state = 'processing'
                    AND (
                        s.current_attempt_id IS NULL
                        OR s.lease_expires_at IS NULL
                        OR s.lease_expires_at <= ?
                        OR a.attempt_id IS NULL
                        OR a.lease_expires_at <= ?
                    )
                """,
                (now_value, now_value),
            ).fetchall()
            return sum(
                self._expire_processing_row(connection, row, now=now)
                for row in rows
            )

        return self._write(recover)

    def acquire_processing_lease(
        self,
        submission_id: str,
        *,
        lease_owner: str,
    ) -> LeaseAcquisition:
        """Atomically acquire the initial lease for a received submission."""
        if not lease_owner.strip() or len(lease_owner) > 128:
            raise ValueError("lease_owner must contain 1 to 128 characters")
        now = self._now()

        def acquire(connection: sqlite3.Connection) -> LeaseAcquisition:
            row = self._submission_row(connection, submission_id)
            if row["state"] == "processing":
                if self._processing_lease_is_stale(connection, row, now):
                    self._expire_processing_row(connection, row, now=now)
                    row = self._submission_row(connection, submission_id)
                else:
                    return LeaseAcquisition(self._submission(row), None, False)
            if row["state"] != "received":
                return LeaseAcquisition(self._submission(row), None, False)
            return self._start_attempt(connection, row, now=now, lease_owner=lease_owner)

        return self._write(acquire)

    def renew_processing_lease(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        lease_owner: str,
    ) -> ProcessingAttempt:
        """Renew a lease only while its attempt still owns a valid lease."""
        now = self._now()
        now_value = _iso_timestamp(now)
        new_expiry = _iso_timestamp(now + timedelta(seconds=self.lease_seconds))

        def renew(connection: sqlite3.Connection) -> ProcessingAttempt:
            row = self._submission_row(connection, submission_id)
            if (
                row["state"] != "processing"
                or row["current_attempt_id"] != attempt_id
                or row["lease_owner"] != lease_owner
                or row["lease_expires_at"] is None
                or _parse_timestamp(row["lease_expires_at"]) <= now
            ):
                raise InvalidStateTransition("processing lease is not owned or has expired")
            attempt = connection.execute(
                """
                SELECT lease_expires_at FROM processing_attempts
                WHERE attempt_id = ? AND submission_id = ? AND outcome = 'active'
                """,
                (attempt_id, submission_id),
            ).fetchone()
            if attempt is None or _parse_timestamp(attempt["lease_expires_at"]) <= now:
                raise InvalidStateTransition("processing attempt lease has expired")
            connection.execute(
                """
                UPDATE processing_attempts SET lease_expires_at = ?
                WHERE attempt_id = ? AND submission_id = ? AND outcome = 'active'
                """,
                (new_expiry, attempt_id, submission_id),
            )
            connection.execute(
                """
                UPDATE submissions SET lease_expires_at = ?, updated_at = ?
                WHERE submission_id = ?
                """,
                (new_expiry, now_value, submission_id),
            )
            self._append_event(
                connection,
                submission_id=submission_id,
                attempt_id=attempt_id,
                event_type="processing_lease_renewed",
                created_at=now_value,
            )
            updated = connection.execute(
                "SELECT * FROM processing_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            return self._attempt(updated)

        return self._write(renew)

    def _current_attempt(
        self,
        connection: sqlite3.Connection,
        submission_id: str,
        attempt_id: str,
        now: datetime,
    ) -> sqlite3.Row:
        row = self._submission_row(connection, submission_id)
        if (
            row["state"] != "processing"
            or row["current_attempt_id"] != attempt_id
            or row["lease_expires_at"] is None
            or _parse_timestamp(row["lease_expires_at"]) <= now
        ):
            raise InvalidStateTransition("attempt is stale or does not own the active lease")
        attempt = connection.execute(
            """
            SELECT * FROM processing_attempts
            WHERE attempt_id = ? AND submission_id = ? AND outcome = 'active'
            """,
            (attempt_id, submission_id),
        ).fetchone()
        if attempt is None:
            raise InvalidStateTransition("active processing attempt does not exist")
        if _parse_timestamp(attempt["lease_expires_at"]) <= now:
            raise InvalidStateTransition("processing attempt lease has expired")
        return attempt

    def _mark_retryable_failure_in_transaction(
        self,
        connection: sqlite3.Connection,
        submission_id: str,
        attempt_id: str,
        *,
        failure_category: str,
        now: datetime,
        additional_event_data: Mapping[str, object] | None = None,
    ) -> SubmissionRecord:
        """Finish an attempt with retry backoff inside its caller's transaction."""
        if not failure_category.strip() or len(failure_category) > 64:
            raise ValueError("failure_category must contain 1 to 64 characters")
        now_value = _iso_timestamp(now)
        attempt = self._current_attempt(connection, submission_id, attempt_id, now)
        terminal = attempt["attempt_sequence"] >= self.max_attempts
        state = "terminal_failed" if terminal else "retryable_failed"
        outcome = "terminal_failed" if terminal else "retryable_failed"
        next_retry_at = None
        if not terminal:
            next_retry_at = _iso_timestamp(
                now
                + timedelta(
                    seconds=self._retry_delay(int(attempt["attempt_sequence"]))
                )
            )
        connection.execute(
            """
            UPDATE processing_attempts SET outcome = ?, completed_at = ?,
                failure_category = ?
            WHERE attempt_id = ? AND outcome = 'active'
            """,
            (outcome, now_value, failure_category, attempt_id),
        )
        connection.execute(
            """
            UPDATE submissions SET state = ?, current_attempt_id = NULL,
                lease_owner = NULL, lease_expires_at = NULL, updated_at = ?,
                failure_category = ?, next_retry_at = ?
            WHERE submission_id = ?
            """,
            (state, now_value, failure_category, next_retry_at, submission_id),
        )
        event_data: dict[str, object] = {
            "failure_category": failure_category,
            "retryable": not terminal,
        }
        event_data.update(additional_event_data or {})
        self._append_event(
            connection,
            submission_id=submission_id,
            attempt_id=attempt_id,
            event_type="processing_failed",
            created_at=now_value,
            event_data=event_data,
        )
        return self._submission_row_result(connection, submission_id)

    def mark_retryable_failure(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        failure_category: str,
    ) -> SubmissionRecord:
        """Finish an attempt with retry backoff, or terminalize at the limit."""
        now = self._now()

        def fail(connection: sqlite3.Connection) -> SubmissionRecord:
            return self._mark_retryable_failure_in_transaction(
                connection,
                submission_id,
                attempt_id,
                failure_category=failure_category,
                now=now,
            )

        return self._write(fail)

    def mark_terminal_failure(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        failure_category: str,
    ) -> SubmissionRecord:
        """Finish the active attempt permanently without creating an audit."""
        if not failure_category.strip() or len(failure_category) > 64:
            raise ValueError("failure_category must contain 1 to 64 characters")
        now = self._now()
        now_value = _iso_timestamp(now)

        def fail(connection: sqlite3.Connection) -> SubmissionRecord:
            self._current_attempt(connection, submission_id, attempt_id, now)
            connection.execute(
                """
                UPDATE processing_attempts SET outcome = 'terminal_failed',
                    completed_at = ?, failure_category = ?
                WHERE attempt_id = ? AND outcome = 'active'
                """,
                (now_value, failure_category, attempt_id),
            )
            connection.execute(
                """
                UPDATE submissions SET state = 'terminal_failed',
                    current_attempt_id = NULL, lease_owner = NULL,
                    lease_expires_at = NULL, updated_at = ?, failure_category = ?,
                    next_retry_at = NULL
                WHERE submission_id = ?
                """,
                (now_value, failure_category, submission_id),
            )
            self._append_event(
                connection,
                submission_id=submission_id,
                attempt_id=attempt_id,
                event_type="processing_failed",
                created_at=now_value,
                event_data={"failure_category": failure_category, "retryable": False},
            )
            return self._submission_row_result(connection, submission_id)

        return self._write(fail)

    def _submission_row_result(
        self,
        connection: sqlite3.Connection,
        submission_id: str,
    ) -> SubmissionRecord:
        return self._submission(self._submission_row(connection, submission_id))

    def retry_submission(
        self,
        submission_id: str,
        *,
        lease_owner: str,
    ) -> LeaseAcquisition:
        """Acquire the next attempt only after backoff and when eligible."""
        if not lease_owner.strip() or len(lease_owner) > 128:
            raise ValueError("lease_owner must contain 1 to 128 characters")
        now = self._now()

        def retry(connection: sqlite3.Connection) -> LeaseAcquisition:
            row = self._submission_row(connection, submission_id)
            if row["state"] == "processing":
                if self._processing_lease_is_stale(connection, row, now):
                    self._expire_processing_row(connection, row, now=now)
                    row = self._submission_row(connection, submission_id)
                else:
                    return LeaseAcquisition(self._submission(row), None, False)
            if row["state"] not in {"retryable_failed", "lease_expired", "orphaned"}:
                return LeaseAcquisition(self._submission(row), None, False)
            if row["next_retry_at"] is not None and _parse_timestamp(row["next_retry_at"]) > now:
                return LeaseAcquisition(self._submission(row), None, False)
            if row["attempt_count"] >= self.max_attempts:
                return LeaseAcquisition(self._submission(row), None, False)
            return self._start_attempt(connection, row, now=now, lease_owner=lease_owner)

        return self._write(retry)

    def _complete_audit_in_transaction(
        self,
        connection: sqlite3.Connection,
        submission_id: str,
        attempt_id: str,
        *,
        final_classification: str,
        verification_json: str,
        findings_json: str,
        risk_score: float | None,
        now: datetime,
    ) -> AuditRecord:
        self._current_attempt(connection, submission_id, attempt_id, now)
        submission = self._submission_row(connection, submission_id)
        audit_id = str(uuid.uuid4())
        now_value = _iso_timestamp(now)
        connection.execute(
            """
            INSERT INTO audit_records(
                audit_id, submission_id, conversation_id, source_sha256,
                normalized_text_sha256, policy_version_id, policy_version_hash,
                model_version_id, model_version_hash, schema_version,
                final_classification, risk_score, verification_summary_json,
                finding_metadata_json, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_id,
                submission_id,
                submission["conversation_id"],
                submission["source_sha256"],
                submission["normalized_text_sha256"],
                submission["policy_version_id"],
                submission["policy_version_hash"],
                submission["model_version_id"],
                submission["model_version_hash"],
                submission["transcript_schema_version"],
                final_classification,
                risk_score,
                verification_json,
                findings_json,
                now_value,
            ),
        )
        connection.execute(
            """
            UPDATE processing_attempts SET outcome = 'completed', completed_at = ?
            WHERE attempt_id = ? AND outcome = 'active'
            """,
            (now_value, attempt_id),
        )
        connection.execute(
            """
            UPDATE submissions SET state = 'completed', current_attempt_id = NULL,
                lease_owner = NULL, lease_expires_at = NULL, updated_at = ?,
                audit_id = ?, failure_category = NULL, next_retry_at = NULL
            WHERE submission_id = ?
            """,
            (now_value, audit_id, submission_id),
        )
        self._append_event(
            connection,
            submission_id=submission_id,
            attempt_id=attempt_id,
            event_type="processing_attempt_completed",
            created_at=now_value,
            event_data={"completion": "attempt_completed"},
        )
        self._append_event(
            connection,
            submission_id=submission_id,
            attempt_id=attempt_id,
            audit_id=audit_id,
            event_type="audit_completed",
            created_at=now_value,
            event_data={"final_classification": final_classification},
        )
        row = connection.execute(
            "SELECT * FROM audit_records WHERE audit_id = ?",
            (audit_id,),
        ).fetchone()
        return self._audit(row)

    def complete_audit(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        final_classification: str,
        verification_summary: Mapping[str, object],
        finding_metadata: object,
        risk_score: float | None = None,
    ) -> AuditRecord:
        """Insert one completed audit and lifecycle events in one transaction."""
        if final_classification not in _AUDIT_CLASSIFICATIONS:
            raise ValueError("final_classification is not a completed audit classification")
        if risk_score is not None and (
            not math.isfinite(risk_score) or not 0 <= risk_score <= 100
        ):
            raise ValueError("risk_score must be finite and between 0 and 100")
        verification_json = _canonical_json(dict(verification_summary))
        findings_json = _canonical_json(finding_metadata)
        now = self._now()

        def complete(connection: sqlite3.Connection) -> AuditRecord:
            return self._complete_audit_in_transaction(
                connection,
                submission_id,
                attempt_id,
                final_classification=final_classification,
                verification_json=verification_json,
                findings_json=findings_json,
                risk_score=risk_score,
                now=now,
            )

        return self._write(complete)

    @staticmethod
    def _processing_assessment(row: sqlite3.Row) -> ProcessingAssessmentRecord:
        from voiceguard.aggregation.models import AssessmentStatus, ConversationAssessment
        from voiceguard.processing.models import ProcessingAssessmentRecord

        return ProcessingAssessmentRecord(
            processing_assessment_id=row["processing_assessment_id"],
            submission_id=row["submission_id"],
            attempt_id=row["attempt_id"],
            assessment_id=row["assessment_id"],
            assessment_status=AssessmentStatus(row["assessment_status"]),
            assessment=ConversationAssessment.model_validate_json(row["assessment_json"]),
            transcript_sha256=row["transcript_sha256"],
            policy_set_version=row["policy_set_version"],
            policy_set_sha256=row["policy_set_sha256"],
            detector_version=row["detector_version"],
            detector_sha256=row["detector_sha256"],
            processing_version=row["processing_version"],
            created_at=row["created_at"],
        )

    def _insert_processing_assessment(
        self,
        connection: sqlite3.Connection,
        *,
        submission_id: str,
        attempt_id: str,
        assessment: ConversationAssessment,
        detector_version: str,
        detector_sha256: str,
        processing_version: str,
        created_at: str,
    ) -> ProcessingAssessmentRecord:
        processing_assessment_id = f"processing_assessment_{uuid.uuid4().hex}"
        assessment_json = _canonical_json(assessment.model_dump(mode="json"))
        connection.execute(
            """
            INSERT INTO processing_assessments(
                processing_assessment_id, submission_id, attempt_id, assessment_id,
                assessment_status, assessment_json, transcript_sha256,
                policy_set_version, policy_set_sha256, detector_version,
                detector_sha256, processing_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                processing_assessment_id,
                submission_id,
                attempt_id,
                assessment.assessment_id,
                assessment.status.value,
                assessment_json,
                assessment.transcript_sha256,
                assessment.policy_set_version,
                assessment.policy_set_sha256,
                detector_version,
                detector_sha256,
                processing_version,
                created_at,
            ),
        )
        row = connection.execute(
            "SELECT * FROM processing_assessments WHERE processing_assessment_id = ?",
            (processing_assessment_id,),
        ).fetchone()
        return self._processing_assessment(row)

    @staticmethod
    def _validate_assessment_for_submission(
        submission: sqlite3.Row,
        assessment: ConversationAssessment,
        *,
        policy_set_version: str,
        policy_set_sha256: str,
        detector_version: str,
        detector_sha256: str,
        processing_version: str,
    ) -> None:
        if (
            assessment.conversation_id != submission["conversation_id"]
            or assessment.transcript_sha256 != submission["normalized_text_sha256"]
            or assessment.policy_set_version != policy_set_version
            or assessment.policy_set_sha256 != policy_set_sha256
            or submission["policy_version_id"] != policy_set_version
            or submission["policy_version_hash"] != policy_set_sha256
            or submission["model_version_id"] != detector_version
            or submission["model_version_hash"] != detector_sha256
            or submission["processing_schema_version"] != processing_version
        ):
            raise InvalidStateTransition("processing result provenance does not match submission")

    def complete_processing(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        assessment: ConversationAssessment,
        policy_set_version: str,
        policy_set_sha256: str,
        detector_version: str,
        detector_sha256: str,
        processing_version: str,
        verification_summary: Mapping[str, object],
    ) -> ProcessingCompletion:
        """Persist the assessment, audit completion, and optional review task atomically."""
        from voiceguard.aggregation.models import AssessmentStatus
        from voiceguard.processing.models import ProcessingCompletion

        if not isinstance(assessment, ConversationAssessment) or assessment.status not in {
            AssessmentStatus.REVIEW_REQUIRED,
            AssessmentStatus.NO_FINDINGS_DETECTED,
        }:
            raise InvalidStateTransition("only complete assessments can finish processing")
        if not policy_set_version or not processing_version or not detector_version:
            raise ValueError("processing and policy versions must be non-empty")
        now = self._now()
        now_value = _iso_timestamp(now)
        verification_json = _canonical_json(dict(verification_summary))
        finding_metadata = {
            "assessment_id": assessment.assessment_id,
            "assessment_status": assessment.status.value,
            "finding_count": assessment.finding_count,
            "source_finding_count": assessment.source_finding_count,
            "processing_version": processing_version,
        }
        prepared_review: tuple[ConversationAssessment, tuple[str, ...], str, str] | None = None
        if assessment.status is AssessmentStatus.REVIEW_REQUIRED:
            prepared_review = self._prepare_review_assessment(assessment)

        def complete(connection: sqlite3.Connection) -> ProcessingCompletion:
            self._current_attempt(connection, submission_id, attempt_id, now)
            submission = self._submission_row(connection, submission_id)
            self._validate_assessment_for_submission(
                submission,
                assessment,
                policy_set_version=policy_set_version,
                policy_set_sha256=policy_set_sha256,
                detector_version=detector_version,
                detector_sha256=detector_sha256,
                processing_version=processing_version,
            )
            processing_assessment = self._insert_processing_assessment(
                connection,
                submission_id=submission_id,
                attempt_id=attempt_id,
                assessment=assessment,
                detector_version=detector_version,
                detector_sha256=detector_sha256,
                processing_version=processing_version,
                created_at=now_value,
            )
            final_classification = (
                "human_review"
                if assessment.status is AssessmentStatus.REVIEW_REQUIRED
                else "no_findings_detected"
            )
            audit = self._complete_audit_in_transaction(
                connection,
                submission_id,
                attempt_id,
                final_classification=final_classification,
                verification_json=verification_json,
                findings_json=_canonical_json(
                    {
                        **finding_metadata,
                        "processing_assessment_id": (
                            processing_assessment.processing_assessment_id
                        ),
                    }
                ),
                risk_score=None,
                now=now,
            )
            review_task = None
            if prepared_review is not None:
                (
                    review_assessment,
                    finding_ids,
                    assessment_json,
                    assessment_sha256,
                ) = prepared_review
                review_task = self._create_review_task_in_transaction(
                    connection,
                    assessment=review_assessment,
                    finding_ids=finding_ids,
                    assessment_json=assessment_json,
                    assessment_sha256=assessment_sha256,
                    now=now_value,
                ).task
            return ProcessingCompletion(
                audit=audit,
                assessment_record=processing_assessment,
                review_task=review_task,
            )

        return self._write(complete)

    def fail_processing_with_assessment(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        assessment: ConversationAssessment,
        policy_set_version: str,
        policy_set_sha256: str,
        detector_version: str,
        detector_sha256: str,
        processing_version: str,
        failure_category: str,
    ) -> tuple[ProcessingAssessmentRecord, SubmissionRecord]:
        """Persist a processing_error assessment and failure state in one transaction."""
        from voiceguard.aggregation.models import AssessmentStatus

        if (
            not isinstance(assessment, ConversationAssessment)
            or assessment.status is not AssessmentStatus.PROCESSING_ERROR
        ):
            raise InvalidStateTransition("only processing_error assessments can fail processing")
        now = self._now()
        now_value = _iso_timestamp(now)

        def fail(
            connection: sqlite3.Connection,
        ) -> tuple[ProcessingAssessmentRecord, SubmissionRecord]:
            self._current_attempt(connection, submission_id, attempt_id, now)
            submission = self._submission_row(connection, submission_id)
            self._validate_assessment_for_submission(
                submission,
                assessment,
                policy_set_version=policy_set_version,
                policy_set_sha256=policy_set_sha256,
                detector_version=detector_version,
                detector_sha256=detector_sha256,
                processing_version=processing_version,
            )
            record = self._insert_processing_assessment(
                connection,
                submission_id=submission_id,
                attempt_id=attempt_id,
                assessment=assessment,
                detector_version=detector_version,
                detector_sha256=detector_sha256,
                processing_version=processing_version,
                created_at=now_value,
            )
            updated_submission = self._mark_retryable_failure_in_transaction(
                connection,
                submission_id,
                attempt_id,
                failure_category=failure_category,
                now=now,
                additional_event_data={
                    "assessment_id": assessment.assessment_id,
                    "processing_assessment_id": record.processing_assessment_id,
                    "assessment_status": assessment.status.value,
                },
            )
            return record, updated_submission

        return self._write(fail)

    def get_processing_assessment_for_submission(
        self,
        submission_id: str,
    ) -> ProcessingAssessmentRecord | None:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT * FROM processing_assessments
                WHERE submission_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (submission_id,),
            ).fetchone()
            return self._processing_assessment(row) if row is not None else None
        finally:
            connection.close()

    def get_audit(self, audit_id: str) -> AuditRecord | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM audit_records WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
            return self._audit(row) if row is not None else None
        finally:
            connection.close()

    def get_audit_for_submission(self, submission_id: str) -> AuditRecord | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM audit_records WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            return self._audit(row) if row is not None else None
        finally:
            connection.close()

    def append_audit_event(
        self,
        submission_id: str,
        event_type: str,
        *,
        event_data: Mapping[str, object] | None = None,
        attempt_id: str | None = None,
    ) -> str:
        """Append a future verification/review event without updating audits."""
        if event_type not in _EVENT_TYPES:
            raise ValueError("only verification and human-review events may be appended here")
        now = _iso_timestamp(self._now())

        def append(connection: sqlite3.Connection) -> str:
            row = self._submission_row(connection, submission_id)
            audit_id = row["audit_id"]
            return self._append_event(
                connection,
                submission_id=submission_id,
                attempt_id=attempt_id,
                audit_id=audit_id,
                event_type=event_type,
                created_at=now,
                event_data=event_data,
            )

        return self._write(append)

    def get_audit_events(self, submission_id: str) -> list[dict[str, object]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT event_id, submission_id, attempt_id, audit_id, event_type,
                    event_data_json, created_at
                FROM audit_events WHERE submission_id = ? ORDER BY created_at, rowid
                """,
                (submission_id,),
            ).fetchall()
            return [
                {
                    "event_id": row["event_id"],
                    "submission_id": row["submission_id"],
                    "attempt_id": row["attempt_id"],
                    "audit_id": row["audit_id"],
                    "event_type": row["event_type"],
                    "event_data": json.loads(row["event_data_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]
        finally:
            connection.close()

    def get_processing_attempts(self, submission_id: str) -> list[ProcessingAttempt]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM processing_attempts
                WHERE submission_id = ? ORDER BY attempt_sequence
                """,
                (submission_id,),
            ).fetchall()
            return [self._attempt(row) for row in rows]
        finally:
            connection.close()

    def get_retention_events(self, submission_id: str) -> list[dict[str, object]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM retention_events
                WHERE submission_id = ? ORDER BY deleted_at, retention_event_id
                """,
                (submission_id,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    @staticmethod
    def _review_task(row: sqlite3.Row) -> ReviewTask:
        finding_ids = json.loads(row["finding_ids_json"])
        if not isinstance(finding_ids, list) or any(
            not isinstance(finding_id, str) for finding_id in finding_ids
        ):
            raise RuntimeError("stored review task finding references are malformed")
        return ReviewTask(
            task_id=row["task_id"],
            assessment_id=row["assessment_id"],
            conversation_id=row["conversation_id"],
            transcript_sha256=row["transcript_sha256"],
            policy_set_version=row["policy_set_version"],
            policy_set_sha256=row["policy_set_sha256"],
            assessment_policy_set_version=row["assessment_policy_set_version"],
            assessment_policy_set_sha256=row["assessment_policy_set_sha256"],
            assessment_sha256=row["assessment_sha256"],
            priority=ReviewPriority(row["priority"]),
            status=ReviewTaskStatus(row["status"]),
            assigned_reviewer=row["assigned_reviewer"],
            claim_expires_at=row["claim_expires_at"],
            review_version=row["review_version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
            current_decision_id=row["current_decision_id"],
            finding_ids=tuple(finding_ids),
            assessment=ConversationAssessment.model_validate_json(row["assessment_json"]),
        )

    @staticmethod
    def _review_decision(row: sqlite3.Row) -> ReviewDecision:
        finding_ids = json.loads(row["finding_ids_json"])
        if not isinstance(finding_ids, list) or any(
            not isinstance(finding_id, str) for finding_id in finding_ids
        ):
            raise RuntimeError("stored review decision finding references are malformed")
        return ReviewDecision(
            decision_id=row["decision_id"],
            task_id=row["task_id"],
            reviewer_identity=row["reviewer_identity"],
            decision_type=ReviewDecisionType(row["decision_type"]),
            finding_ids=tuple(finding_ids),
            rationale=row["rationale"],
            created_at=row["created_at"],
            assessment_id=row["assessment_id"],
            transcript_sha256=row["transcript_sha256"],
            policy_set_version=row["policy_set_version"],
            policy_set_sha256=row["policy_set_sha256"],
            review_version=row["review_version"],
            idempotency_key=row["idempotency_key"],
            request_sha256=row["request_sha256"],
            supersedes_decision_id=row["supersedes_decision_id"],
        )

    @staticmethod
    def _review_event(row: sqlite3.Row) -> ReviewEvent:
        return ReviewEvent(
            event_id=row["event_id"],
            task_id=row["task_id"],
            event_type=ReviewEventType(row["event_type"]),
            reviewer_identity=row["reviewer_identity"],
            decision_id=row["decision_id"],
            previous_decision_id=row["previous_decision_id"],
            review_version=row["review_version"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _review_task_row(
        connection: sqlite3.Connection,
        task_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM review_tasks WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        if row is None:
            raise ReviewTaskNotFound(f"review task {task_id!r} does not exist")
        return row

    @staticmethod
    def _append_review_event(
        connection: sqlite3.Connection,
        *,
        task_id: str,
        event_type: ReviewEventType,
        review_version: int,
        created_at: str,
        reviewer_identity: str | None = None,
        decision_id: str | None = None,
        previous_decision_id: str | None = None,
    ) -> str:
        event_id = f"review_event_{uuid.uuid4().hex}"
        connection.execute(
            """
            INSERT INTO review_events(
                event_id, task_id, event_type, reviewer_identity, decision_id,
                previous_decision_id, review_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                task_id,
                event_type.value,
                reviewer_identity,
                decision_id,
                previous_decision_id,
                review_version,
                created_at,
            ),
        )
        return event_id

    @staticmethod
    def _validate_reviewer_identity(reviewer_identity: str) -> None:
        if (
            not isinstance(reviewer_identity, str)
            or not reviewer_identity.strip()
            or reviewer_identity != reviewer_identity.strip()
            or len(reviewer_identity) > 128
            or any(ord(character) < 32 or ord(character) == 127 for character in reviewer_identity)
        ):
            raise InvalidReviewInput("reviewer identity is malformed")

    @staticmethod
    def _expire_review_claim(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        now: datetime,
    ) -> bool:
        if (
            row["status"] != ReviewTaskStatus.CLAIMED.value
            or row["claim_expires_at"] is None
            or _parse_timestamp(row["claim_expires_at"]) > now
        ):
            return False
        updated_at = _iso_timestamp(now)
        review_version = int(row["review_version"]) + 1
        connection.execute(
            """
            UPDATE review_tasks SET status = 'pending', assigned_reviewer = NULL,
                claim_expires_at = NULL, review_version = ?, updated_at = ?
            WHERE task_id = ? AND review_version = ?
            """,
            (review_version, updated_at, row["task_id"], row["review_version"]),
        )
        SQLiteRepository._append_review_event(
            connection,
            task_id=row["task_id"],
            event_type=ReviewEventType.CLAIM_EXPIRED,
            reviewer_identity=row["assigned_reviewer"],
            review_version=review_version,
            created_at=updated_at,
        )
        return True

    @staticmethod
    def _prepare_review_assessment(
        assessment: ConversationAssessment,
    ) -> tuple[ConversationAssessment, tuple[str, ...], str, str]:
        if not isinstance(assessment, ConversationAssessment):
            raise IneligibleAssessment("a typed conversation assessment is required")
        assessment = ConversationAssessment.model_validate_json(assessment.model_dump_json())
        if assessment.status is not AssessmentStatus.REVIEW_REQUIRED:
            raise IneligibleAssessment(
                "ordinary review tasks require an assessment with review_required status"
            )
        if (
            assessment.conversation_id is None
            or assessment.transcript_sha256 is None
            or assessment.policy_set_version is None
            or assessment.policy_set_sha256 is None
        ):
            raise IneligibleAssessment("assessment provenance is incomplete")

        finding_ids = tuple(
            sorted({reference.finding_id for reference in assessment.finding_references})
        )
        if not finding_ids:
            raise IneligibleAssessment("review-required assessment has no finding references")
        assessment_data = assessment.model_dump(mode="json")
        assessment_json = _canonical_json(assessment_data)
        assessment_sha256 = hashlib.sha256(assessment_json.encode("utf-8")).hexdigest()
        return assessment, finding_ids, assessment_json, assessment_sha256

    def _create_review_task_in_transaction(
        self,
        connection: sqlite3.Connection,
        *,
        assessment: ConversationAssessment,
        finding_ids: tuple[str, ...],
        assessment_json: str,
        assessment_sha256: str,
        now: str,
    ) -> ReviewTaskCreation:
        existing = connection.execute(
            "SELECT * FROM review_tasks WHERE assessment_id = ?",
            (assessment.assessment_id,),
        ).fetchone()
        if existing is not None:
            if existing["assessment_sha256"] != assessment_sha256:
                raise ReviewConflict(
                    "assessment ID already exists with different assessment content"
                )
            return ReviewTaskCreation(self._review_task(existing), duplicate=True)

        task_id = f"review_task_{uuid.uuid4().hex}"
        connection.execute(
            """
            INSERT INTO review_tasks(
                task_id, assessment_id, conversation_id, transcript_sha256,
                policy_set_version, policy_set_sha256,
                assessment_policy_set_version, assessment_policy_set_sha256,
                assessment_sha256, assessment_json, finding_ids_json, priority,
                status, review_version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 1, ?, ?)
            """,
            (
                task_id,
                assessment.assessment_id,
                assessment.conversation_id,
                assessment.transcript_sha256,
                assessment.policy_set_version,
                assessment.policy_set_sha256,
                assessment.assessment_policy_set_version,
                assessment.assessment_policy_set_sha256,
                assessment_sha256,
                assessment_json,
                _canonical_json(list(finding_ids)),
                assessment.review_priority.value,
                now,
                now,
            ),
        )
        self._append_review_event(
            connection,
            task_id=task_id,
            event_type=ReviewEventType.TASK_CREATED,
            review_version=1,
            created_at=now,
        )
        row = self._review_task_row(connection, task_id)
        return ReviewTaskCreation(self._review_task(row), duplicate=False)

    def create_review_task(
        self,
        assessment: ConversationAssessment,
    ) -> ReviewTaskCreation:
        """Create at most one ordinary review task for a review-required assessment."""
        assessment, finding_ids, assessment_json, assessment_sha256 = (
            self._prepare_review_assessment(assessment)
        )

        def create(connection: sqlite3.Connection) -> ReviewTaskCreation:
            return self._create_review_task_in_transaction(
                connection,
                assessment=assessment,
                finding_ids=finding_ids,
                assessment_json=assessment_json,
                assessment_sha256=assessment_sha256,
                now=_iso_timestamp(self._now()),
            )

        return self._write(create)

    def get_review_task(self, task_id: str) -> ReviewTask:
        """Return safe assessment metadata, expiring an abandoned claim if needed."""
        now = self._now()

        def get(connection: sqlite3.Connection) -> ReviewTask:
            row = self._review_task_row(connection, task_id)
            self._expire_review_claim(connection, row, now=now)
            return self._review_task(self._review_task_row(connection, task_id))

        return self._write(get)

    def get_review_task_for_assessment(
        self,
        assessment_id: str,
    ) -> ReviewTask | None:
        now = self._now()

        def get(connection: sqlite3.Connection) -> ReviewTask | None:
            row = connection.execute(
                "SELECT * FROM review_tasks WHERE assessment_id = ?",
                (assessment_id,),
            ).fetchone()
            if row is None:
                return None
            self._expire_review_claim(connection, row, now=now)
            updated = self._review_task_row(connection, row["task_id"])
            return self._review_task(updated)

        return self._write(get)

    def claim_review_task(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        expected_review_version: int,
        lease_seconds: int = 900,
    ) -> ReviewClaimResult:
        """Claim a pending task under a finite lease and optimistic version."""
        self._validate_reviewer_identity(reviewer_identity)
        if (
            isinstance(expected_review_version, bool)
            or not isinstance(expected_review_version, int)
            or expected_review_version < 1
        ):
            raise InvalidReviewInput("expected_review_version must be a positive integer")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, int)
            or not 1 <= lease_seconds <= 86_400
        ):
            raise InvalidReviewInput("lease_seconds must be between 1 and 86400")
        now = self._now()
        now_value = _iso_timestamp(now)

        def claim(connection: sqlite3.Connection) -> ReviewClaimResult:
            row = self._review_task_row(connection, task_id)
            if self._expire_review_claim(connection, row, now=now):
                updated = self._review_task_row(connection, task_id)
                return ReviewClaimResult(
                    task=self._review_task(updated),
                    claimed=False,
                    claim_expired=True,
                )
            if (
                row["status"] == ReviewTaskStatus.CLAIMED.value
                and row["assigned_reviewer"] == reviewer_identity
            ):
                return ReviewClaimResult(self._review_task(row), claimed=False)
            if row["review_version"] != expected_review_version:
                raise ReviewVersionConflict("review task version is stale")
            if row["status"] != ReviewTaskStatus.PENDING.value:
                return ReviewClaimResult(self._review_task(row), claimed=False)

            expires_at = _iso_timestamp(now + timedelta(seconds=lease_seconds))
            next_version = expected_review_version + 1
            connection.execute(
                """
                UPDATE review_tasks SET status = 'claimed', assigned_reviewer = ?,
                    claim_expires_at = ?, review_version = ?, updated_at = ?
                WHERE task_id = ? AND review_version = ? AND status = 'pending'
                """,
                (
                    reviewer_identity,
                    expires_at,
                    next_version,
                    now_value,
                    task_id,
                    expected_review_version,
                ),
            )
            self._append_review_event(
                connection,
                task_id=task_id,
                event_type=ReviewEventType.TASK_CLAIMED,
                reviewer_identity=reviewer_identity,
                review_version=next_version,
                created_at=now_value,
            )
            updated = self._review_task_row(connection, task_id)
            return ReviewClaimResult(self._review_task(updated), claimed=True)

        return self._write(claim)

    def release_review_claim(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        expected_review_version: int,
    ) -> ReviewTask:
        self._validate_reviewer_identity(reviewer_identity)
        if (
            isinstance(expected_review_version, bool)
            or not isinstance(expected_review_version, int)
            or expected_review_version < 1
        ):
            raise InvalidReviewInput("expected_review_version must be a positive integer")
        now = self._now()
        now_value = _iso_timestamp(now)

        def release(connection: sqlite3.Connection) -> tuple[ReviewTask | None, bool]:
            row = self._review_task_row(connection, task_id)
            if self._expire_review_claim(connection, row, now=now):
                return self._review_task(self._review_task_row(connection, task_id)), True
            if row["review_version"] != expected_review_version:
                raise ReviewVersionConflict("review task version is stale")
            if (
                row["status"] != ReviewTaskStatus.CLAIMED.value
                or row["assigned_reviewer"] != reviewer_identity
            ):
                raise InvalidReviewTransition("reviewer does not own the active task claim")

            next_version = expected_review_version + 1
            connection.execute(
                """
                UPDATE review_tasks SET status = 'pending', assigned_reviewer = NULL,
                    claim_expires_at = NULL, review_version = ?, updated_at = ?
                WHERE task_id = ? AND review_version = ? AND status = 'claimed'
                """,
                (next_version, now_value, task_id, expected_review_version),
            )
            self._append_review_event(
                connection,
                task_id=task_id,
                event_type=ReviewEventType.CLAIM_RELEASED,
                reviewer_identity=reviewer_identity,
                review_version=next_version,
                created_at=now_value,
            )
            return self._review_task(self._review_task_row(connection, task_id)), False

        task, claim_expired = self._write(release)
        if claim_expired or task is None:
            raise InvalidReviewTransition("review claim has expired")
        return task

    @staticmethod
    def _validate_decision_request(
        *,
        reviewer_identity: str,
        decision_type: ReviewDecisionType,
        finding_ids: Sequence[str],
        rationale: str,
        expected_review_version: int,
        idempotency_key: str,
        supersedes_decision_id: str | None,
    ) -> tuple[ReviewDecisionType, tuple[str, ...], str]:
        SQLiteRepository._validate_reviewer_identity(reviewer_identity)
        if not isinstance(decision_type, ReviewDecisionType):
            try:
                decision_type = ReviewDecisionType(decision_type)
            except (TypeError, ValueError) as error:
                raise InvalidReviewInput("decision_type is not supported") from error
        if (
            isinstance(expected_review_version, bool)
            or not isinstance(expected_review_version, int)
            or expected_review_version < 1
        ):
            raise InvalidReviewInput("expected_review_version must be a positive integer")
        if (
            not isinstance(rationale, str)
            or not rationale.strip()
            or rationale != rationale.strip()
        ):
            raise InvalidReviewInput("rationale must be non-empty without surrounding whitespace")
        if len(rationale) > 4000 or any(
            ord(character) < 32 or ord(character) == 127 for character in rationale
        ):
            raise InvalidReviewInput("rationale is too long or contains control characters")
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key.strip()
            or idempotency_key != idempotency_key.strip()
            or len(idempotency_key) > 128
            or any(ord(character) < 32 or ord(character) == 127 for character in idempotency_key)
        ):
            raise InvalidReviewInput("idempotency_key is malformed")
        if isinstance(finding_ids, (str, bytes)):
            raise InvalidReviewInput("finding_ids must be a non-empty sequence")
        normalized_ids = tuple(finding_ids)
        if (
            not normalized_ids
            or any(
                not isinstance(finding_id, str)
                or re.fullmatch(r"finding_[0-9a-f]{32}", finding_id) is None
                for finding_id in normalized_ids
            )
            or len(normalized_ids) != len(set(normalized_ids))
        ):
            raise InvalidReviewInput("finding_ids must contain unique valid finding IDs")
        if supersedes_decision_id is not None and re.fullmatch(
            r"review_decision_[0-9a-f]{32}",
            supersedes_decision_id,
        ) is None:
            raise InvalidReviewInput("supersedes_decision_id is malformed")
        request = {
            "reviewer_identity": reviewer_identity,
            "decision_type": decision_type.value,
            "finding_ids": sorted(normalized_ids),
            "rationale": rationale,
            "expected_review_version": expected_review_version,
            "supersedes_decision_id": supersedes_decision_id,
        }
        request_sha256 = hashlib.sha256(_canonical_json(request).encode("utf-8")).hexdigest()
        return decision_type, tuple(sorted(normalized_ids)), request_sha256

    def record_review_decision(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        decision_type: ReviewDecisionType,
        finding_ids: Sequence[str],
        rationale: str,
        expected_review_version: int,
        idempotency_key: str,
    ) -> ReviewDecisionResult:
        """Record one decision and complete the task atomically."""
        return self._write_review_decision(
            task_id,
            reviewer_identity=reviewer_identity,
            decision_type=decision_type,
            finding_ids=finding_ids,
            rationale=rationale,
            expected_review_version=expected_review_version,
            idempotency_key=idempotency_key,
            supersedes_decision_id=None,
        )

    def correct_review_decision(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        decision_type: ReviewDecisionType,
        finding_ids: Sequence[str],
        rationale: str,
        expected_review_version: int,
        idempotency_key: str,
        supersedes_decision_id: str,
    ) -> ReviewDecisionResult:
        """Append a correction that explicitly supersedes the current decision."""
        return self._write_review_decision(
            task_id,
            reviewer_identity=reviewer_identity,
            decision_type=decision_type,
            finding_ids=finding_ids,
            rationale=rationale,
            expected_review_version=expected_review_version,
            idempotency_key=idempotency_key,
            supersedes_decision_id=supersedes_decision_id,
        )

    def _write_review_decision(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        decision_type: ReviewDecisionType,
        finding_ids: Sequence[str],
        rationale: str,
        expected_review_version: int,
        idempotency_key: str,
        supersedes_decision_id: str | None,
    ) -> ReviewDecisionResult:
        (
            decision_type,
            finding_ids,
            request_sha256,
        ) = self._validate_decision_request(
            reviewer_identity=reviewer_identity,
            decision_type=decision_type,
            finding_ids=finding_ids,
            rationale=rationale,
            expected_review_version=expected_review_version,
            idempotency_key=idempotency_key,
            supersedes_decision_id=supersedes_decision_id,
        )
        now = self._now()
        now_value = _iso_timestamp(now)

        def write(
            connection: sqlite3.Connection,
        ) -> tuple[ReviewDecisionResult | None, bool]:
            existing = connection.execute(
                """
                SELECT * FROM review_decisions
                WHERE task_id = ? AND idempotency_key = ?
                """,
                (task_id, idempotency_key),
            ).fetchone()
            if existing is not None:
                if existing["request_sha256"] != request_sha256:
                    raise ReviewIdempotencyConflict(
                        "idempotency key was already used for different decision content"
                    )
                task_row = self._review_task_row(connection, task_id)
                return (
                    ReviewDecisionResult(
                        task=self._review_task(task_row),
                        decision=self._review_decision(existing),
                        duplicate=True,
                    ),
                    False,
                )

            task_row = self._review_task_row(connection, task_id)
            if (
                supersedes_decision_id is None
                and self._expire_review_claim(connection, task_row, now=now)
            ):
                return None, True
            task_row = self._review_task_row(connection, task_id)
            known_findings = set(json.loads(task_row["finding_ids_json"]))
            if not set(finding_ids).issubset(known_findings):
                raise InvalidReviewInput(
                    "decision references a finding outside the assessment"
                )
            if task_row["review_version"] != expected_review_version:
                raise ReviewVersionConflict("review task version is stale")
            if supersedes_decision_id is None:
                if task_row["status"] != ReviewTaskStatus.CLAIMED.value:
                    raise InvalidReviewTransition(
                        "task must be claimed before recording a decision"
                    )
                if task_row["assigned_reviewer"] != reviewer_identity:
                    raise InvalidReviewTransition("decision reviewer does not own the task claim")
            else:
                if task_row["status"] != ReviewTaskStatus.COMPLETED.value:
                    raise InvalidReviewTransition("only a completed decision can be corrected")
                if task_row["current_decision_id"] != supersedes_decision_id:
                    raise InvalidReviewTransition(
                        "correction must reference the current decision"
                    )

            next_version = int(task_row["review_version"]) + 1
            decision_id = f"review_decision_{uuid.uuid4().hex}"
            connection.execute(
                """
                INSERT INTO review_decisions(
                    decision_id, task_id, reviewer_identity, decision_type,
                    finding_ids_json, rationale, created_at, assessment_id,
                    transcript_sha256, policy_set_version, policy_set_sha256,
                    review_version, idempotency_key, request_sha256,
                    supersedes_decision_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision_id,
                    task_id,
                    reviewer_identity,
                    decision_type.value,
                    _canonical_json(list(finding_ids)),
                    rationale,
                    now_value,
                    task_row["assessment_id"],
                    task_row["transcript_sha256"],
                    task_row["policy_set_version"],
                    task_row["policy_set_sha256"],
                    next_version,
                    idempotency_key,
                    request_sha256,
                    supersedes_decision_id,
                ),
            )
            if supersedes_decision_id is None:
                connection.execute(
                    """
                    UPDATE review_tasks SET status = 'completed',
                        claim_expires_at = NULL, completed_at = ?,
                        current_decision_id = ?, review_version = ?, updated_at = ?
                    WHERE task_id = ? AND review_version = ? AND status = 'claimed'
                    """,
                    (
                        now_value,
                        decision_id,
                        next_version,
                        now_value,
                        task_id,
                        expected_review_version,
                    ),
                )
                event_type = ReviewEventType.DECISION_RECORDED
            else:
                connection.execute(
                    """
                    UPDATE review_tasks SET current_decision_id = ?,
                        review_version = ?, updated_at = ?
                    WHERE task_id = ? AND review_version = ? AND status = 'completed'
                    """,
                    (
                        decision_id,
                        next_version,
                        now_value,
                        task_id,
                        expected_review_version,
                    ),
                )
                event_type = ReviewEventType.DECISION_CORRECTED

            self._append_review_event(
                connection,
                task_id=task_id,
                event_type=event_type,
                reviewer_identity=reviewer_identity,
                decision_id=decision_id,
                previous_decision_id=supersedes_decision_id,
                review_version=next_version,
                created_at=now_value,
            )
            decision_row = connection.execute(
                "SELECT * FROM review_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            updated_task = self._review_task_row(connection, task_id)
            return (
                ReviewDecisionResult(
                    task=self._review_task(updated_task),
                    decision=self._review_decision(decision_row),
                    duplicate=False,
                ),
                False,
            )

        result, claim_expired = self._write(write)
        if claim_expired or result is None:
            raise InvalidReviewTransition("review claim expired before decision commit")
        return result

    def expire_review_claims(self) -> int:
        """Return all expired claimed tasks to pending and append expiry events."""
        now = self._now()

        def expire(connection: sqlite3.Connection) -> int:
            rows = connection.execute(
                """
                SELECT * FROM review_tasks
                WHERE status = 'claimed' AND claim_expires_at <= ?
                """,
                (_iso_timestamp(now),),
            ).fetchall()
            return sum(
                self._expire_review_claim(connection, row, now=now)
                for row in rows
            )

        return self._write(expire)

    def get_review_events(self, task_id: str) -> list[ReviewEvent]:
        connection = self._connect()
        try:
            self._review_task_row(connection, task_id)
            rows = connection.execute(
                """
                SELECT * FROM review_events
                WHERE task_id = ? ORDER BY review_version
                """,
                (task_id,),
            ).fetchall()
            return [self._review_event(row) for row in rows]
        finally:
            connection.close()

    def get_review_decisions(self, task_id: str) -> list[ReviewDecision]:
        connection = self._connect()
        try:
            self._review_task_row(connection, task_id)
            rows = connection.execute(
                """
                SELECT * FROM review_decisions
                WHERE task_id = ? ORDER BY review_version
                """,
                (task_id,),
            ).fetchall()
            return [self._review_decision(row) for row in rows]
        finally:
            connection.close()
