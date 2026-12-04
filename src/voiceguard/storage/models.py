"""Typed persistence records and lifecycle outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SubmissionState(StrEnum):
    RECEIVED = "received"
    PROCESSING = "processing"
    RETRYABLE_FAILED = "retryable_failed"
    TERMINAL_FAILED = "terminal_failed"
    COMPLETED = "completed"
    LEASE_EXPIRED = "lease_expired"
    ORPHANED = "orphaned"


class AttemptOutcome(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    RETRYABLE_FAILED = "retryable_failed"
    TERMINAL_FAILED = "terminal_failed"
    EXPIRED = "expired"


class InvalidStateTransition(RuntimeError):
    """Raised when a repository operation is invalid for the current state."""


class SubmissionNotFound(LookupError):
    """Raised when a submission identifier does not exist."""


class DatabaseBusyError(RuntimeError):
    """Raised when a SQLite lock remains busy after bounded retries."""


class IdempotencyConflict(RuntimeError):
    """Raised when one idempotency key is reused for different processing input."""


class InvalidIdempotencyKey(ValueError):
    """Raised when an external idempotency key is malformed."""


@dataclass(frozen=True)
class SubmissionRecord:
    submission_id: str
    submission_key: str
    conversation_id: str
    source_sha256: str
    normalized_text_sha256: str
    transcript_schema_version: str
    policy_version_id: str
    policy_version_hash: str
    model_version_id: str
    model_version_hash: str
    processing_schema_version: str
    state: SubmissionState
    attempt_count: int
    current_attempt_id: str | None
    lease_owner: str | None
    lease_expires_at: str | None
    created_at: str
    updated_at: str
    audit_id: str | None
    failure_category: str | None
    next_retry_at: str | None


@dataclass(frozen=True)
class SubmissionCreation:
    submission: SubmissionRecord
    duplicate: bool


@dataclass(frozen=True)
class ProcessingAttempt:
    attempt_id: str
    submission_id: str
    attempt_sequence: int
    started_at: str
    lease_expires_at: str
    completed_at: str | None
    outcome: AttemptOutcome
    failure_category: str | None


@dataclass(frozen=True)
class LeaseAcquisition:
    submission: SubmissionRecord
    attempt: ProcessingAttempt | None
    acquired: bool


@dataclass(frozen=True)
class AuditRecord:
    audit_id: str
    submission_id: str
    conversation_id: str
    source_sha256: str
    normalized_text_sha256: str
    policy_version_id: str
    policy_version_hash: str
    model_version_id: str
    model_version_hash: str
    schema_version: str
    final_classification: str
    risk_score: float | None
    verification_summary: str
    finding_metadata: str
    completed_at: str
