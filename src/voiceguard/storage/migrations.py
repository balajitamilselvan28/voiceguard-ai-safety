"""Versioned SQLite schema migrations."""

from collections.abc import Callable
from sqlite3 import Connection

Migration = Callable[[Connection], None]


def _migration_1(connection: Connection) -> None:
    statements = (
        """
        CREATE TABLE submissions (
            submission_id TEXT PRIMARY KEY,
            submission_key TEXT NOT NULL UNIQUE
                CHECK(length(submission_key) = 64 AND submission_key NOT GLOB '*[^0-9a-f]*'),
            conversation_id TEXT NOT NULL CHECK(length(conversation_id) BETWEEN 1 AND 128),
            source_sha256 TEXT NOT NULL
                CHECK(length(source_sha256) = 64 AND source_sha256 NOT GLOB '*[^0-9a-f]*'),
            normalized_text_sha256 TEXT NOT NULL
                CHECK(length(normalized_text_sha256) = 64
                    AND normalized_text_sha256 NOT GLOB '*[^0-9a-f]*'),
            transcript_schema_version TEXT NOT NULL,
            policy_version_id TEXT NOT NULL,
            policy_version_hash TEXT NOT NULL
                CHECK(length(policy_version_hash) = 64
                    AND policy_version_hash NOT GLOB '*[^0-9a-f]*'),
            model_version_id TEXT NOT NULL,
            model_version_hash TEXT NOT NULL
                CHECK(length(model_version_hash) = 64
                    AND model_version_hash NOT GLOB '*[^0-9a-f]*'),
            processing_schema_version TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN (
                'received', 'processing', 'retryable_failed', 'terminal_failed',
                'completed', 'lease_expired', 'orphaned'
            )),
            attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0),
            current_attempt_id TEXT,
            lease_owner TEXT,
            lease_expires_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            audit_id TEXT UNIQUE REFERENCES audit_records(audit_id),
            failure_category TEXT,
            next_retry_at TEXT,
            CHECK (
                state != 'processing'
                OR (
                    current_attempt_id IS NOT NULL
                    AND lease_owner IS NOT NULL
                    AND lease_expires_at IS NOT NULL
                )
            ),
            CHECK(state != 'completed' OR audit_id IS NOT NULL),
            CHECK(state = 'completed' OR audit_id IS NULL)
        )
        """,
        """
        CREATE TABLE processing_attempts (
            attempt_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
            attempt_sequence INTEGER NOT NULL CHECK(attempt_sequence > 0),
            started_at TEXT NOT NULL,
            lease_expires_at TEXT NOT NULL,
            completed_at TEXT,
            outcome TEXT NOT NULL CHECK(outcome IN (
                'active', 'completed', 'retryable_failed', 'terminal_failed', 'expired'
            )),
            failure_category TEXT,
            UNIQUE(submission_id, attempt_sequence),
            CHECK(
                (outcome = 'active' AND completed_at IS NULL)
                OR (outcome != 'active' AND completed_at IS NOT NULL)
            )
        )
        """,
        """
        CREATE UNIQUE INDEX one_active_attempt_per_submission
        ON processing_attempts(submission_id)
        WHERE outcome = 'active'
        """,
        """
        CREATE TABLE audit_records (
            audit_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL UNIQUE REFERENCES submissions(submission_id),
            conversation_id TEXT NOT NULL,
            source_sha256 TEXT NOT NULL
                CHECK(length(source_sha256) = 64 AND source_sha256 NOT GLOB '*[^0-9a-f]*'),
            normalized_text_sha256 TEXT NOT NULL
                CHECK(length(normalized_text_sha256) = 64
                    AND normalized_text_sha256 NOT GLOB '*[^0-9a-f]*'),
            policy_version_id TEXT NOT NULL,
            policy_version_hash TEXT NOT NULL
                CHECK(length(policy_version_hash) = 64
                    AND policy_version_hash NOT GLOB '*[^0-9a-f]*'),
            model_version_id TEXT NOT NULL,
            model_version_hash TEXT NOT NULL
                CHECK(length(model_version_hash) = 64
                    AND model_version_hash NOT GLOB '*[^0-9a-f]*'),
            schema_version TEXT NOT NULL,
            final_classification TEXT NOT NULL CHECK(final_classification IN (
                'safe', 'confirmed_violation', 'possible_violation', 'human_review'
            )),
            risk_score REAL CHECK(risk_score IS NULL OR risk_score BETWEEN 0 AND 100),
            verification_summary_json TEXT NOT NULL
                CHECK(json_valid(verification_summary_json)),
            finding_metadata_json TEXT NOT NULL
                CHECK(json_valid(finding_metadata_json)),
            completed_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE audit_events (
            event_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
            attempt_id TEXT REFERENCES processing_attempts(attempt_id),
            audit_id TEXT REFERENCES audit_records(audit_id),
            event_type TEXT NOT NULL CHECK(event_type IN (
                'submission_received', 'processing_started', 'processing_lease_renewed',
                'processing_lease_expired', 'processing_failed', 'retry_started',
                'processing_attempt_completed', 'audit_completed',
                'verification_event', 'human_review_event',
                'submission_orphaned'
            )),
            event_data_json TEXT NOT NULL DEFAULT '{}'
                CHECK(json_valid(event_data_json)),
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE retention_events (
            retention_event_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
            audit_id TEXT REFERENCES audit_records(audit_id),
            payload_category TEXT NOT NULL CHECK(payload_category IN ('transcript')),
            deleted_at TEXT NOT NULL,
            deletion_status TEXT NOT NULL CHECK(deletion_status = 'deleted'),
            payload_hash_before_deletion TEXT NOT NULL
                CHECK(length(payload_hash_before_deletion) = 64
                    AND payload_hash_before_deletion NOT GLOB '*[^0-9a-f]*'),
            policy_identifier TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE sensitive_payloads (
            payload_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL UNIQUE REFERENCES submissions(submission_id),
            payload_hash TEXT NOT NULL
                CHECK(length(payload_hash) = 64 AND payload_hash NOT GLOB '*[^0-9a-f]*'),
            payload_json TEXT NOT NULL CHECK(json_valid(payload_json)),
            created_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX submissions_state_retry_idx ON submissions(state, next_retry_at)",
        "CREATE INDEX submissions_processing_lease_idx ON submissions(state, lease_expires_at)",
        "CREATE INDEX audit_events_submission_idx ON audit_events(submission_id, created_at)",
        """
        CREATE TRIGGER audit_records_no_update
        BEFORE UPDATE ON audit_records
        BEGIN
            SELECT RAISE(ABORT, 'audit_records are append-only');
        END
        """,
        """
        CREATE TRIGGER audit_records_no_delete
        BEFORE DELETE ON audit_records
        BEGIN
            SELECT RAISE(ABORT, 'audit_records are append-only');
        END
        """,
        """
        CREATE TRIGGER audit_events_no_update
        BEFORE UPDATE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'audit_events are append-only');
        END
        """,
        """
        CREATE TRIGGER audit_events_no_delete
        BEFORE DELETE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'audit_events are append-only');
        END
        """,
        """
        CREATE TRIGGER retention_events_no_update
        BEFORE UPDATE ON retention_events
        BEGIN
            SELECT RAISE(ABORT, 'retention_events are append-only');
        END
        """,
        """
        CREATE TRIGGER retention_events_no_delete
        BEFORE DELETE ON retention_events
        BEGIN
            SELECT RAISE(ABORT, 'retention_events are append-only');
        END
        """,
    )
    for statement in statements:
        connection.execute(statement)


def _migration_2(connection: Connection) -> None:
    statements = (
        """
        CREATE TABLE review_tasks (
            task_id TEXT PRIMARY KEY,
            assessment_id TEXT NOT NULL UNIQUE,
            conversation_id TEXT NOT NULL,
            transcript_sha256 TEXT NOT NULL
                CHECK(length(transcript_sha256) = 64
                    AND transcript_sha256 NOT GLOB '*[^0-9a-f]*'),
            policy_set_version TEXT NOT NULL,
            policy_set_sha256 TEXT NOT NULL
                CHECK(length(policy_set_sha256) = 64
                    AND policy_set_sha256 NOT GLOB '*[^0-9a-f]*'),
            assessment_policy_set_version TEXT NOT NULL,
            assessment_policy_set_sha256 TEXT NOT NULL
                CHECK(length(assessment_policy_set_sha256) = 64
                    AND assessment_policy_set_sha256 NOT GLOB '*[^0-9a-f]*'),
            assessment_sha256 TEXT NOT NULL
                CHECK(length(assessment_sha256) = 64
                    AND assessment_sha256 NOT GLOB '*[^0-9a-f]*'),
            assessment_json TEXT NOT NULL
                CHECK(json_valid(assessment_json) AND json_type(assessment_json) = 'object'),
            finding_ids_json TEXT NOT NULL
                CHECK(json_valid(finding_ids_json) AND json_type(finding_ids_json) = 'array'),
            priority TEXT NOT NULL
                CHECK(priority IN ('low', 'normal', 'high', 'urgent')),
            status TEXT NOT NULL CHECK(status IN ('pending', 'claimed', 'completed')),
            assigned_reviewer TEXT,
            claim_expires_at TEXT,
            review_version INTEGER NOT NULL CHECK(review_version >= 1),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT,
            current_decision_id TEXT,
            CHECK(
                (status = 'pending' AND assigned_reviewer IS NULL
                    AND claim_expires_at IS NULL AND completed_at IS NULL
                    AND current_decision_id IS NULL)
                OR
                (status = 'claimed' AND assigned_reviewer IS NOT NULL
                    AND length(trim(assigned_reviewer)) > 0
                    AND claim_expires_at IS NOT NULL AND completed_at IS NULL
                    AND current_decision_id IS NULL)
                OR
                (status = 'completed' AND assigned_reviewer IS NOT NULL
                    AND length(trim(assigned_reviewer)) > 0
                    AND claim_expires_at IS NULL AND completed_at IS NOT NULL
                    AND current_decision_id IS NOT NULL)
            ),
            FOREIGN KEY(task_id, current_decision_id)
                REFERENCES review_decisions(task_id, decision_id)
        )
        """,
        """
        CREATE TABLE review_decisions (
            decision_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL REFERENCES review_tasks(task_id),
            reviewer_identity TEXT NOT NULL
                CHECK(length(reviewer_identity) BETWEEN 1 AND 128
                    AND length(trim(reviewer_identity)) > 0
                    AND reviewer_identity = trim(reviewer_identity)),
            decision_type TEXT NOT NULL CHECK(decision_type IN (
                'confirmed_violation', 'dismissed', 'insufficient_evidence', 'escalated'
            )),
            finding_ids_json TEXT NOT NULL
                CHECK(json_valid(finding_ids_json) AND json_type(finding_ids_json) = 'array'),
            rationale TEXT NOT NULL
                CHECK(length(trim(rationale)) BETWEEN 1 AND 4000),
            created_at TEXT NOT NULL,
            assessment_id TEXT NOT NULL,
            transcript_sha256 TEXT NOT NULL
                CHECK(length(transcript_sha256) = 64
                    AND transcript_sha256 NOT GLOB '*[^0-9a-f]*'),
            policy_set_version TEXT NOT NULL,
            policy_set_sha256 TEXT NOT NULL
                CHECK(length(policy_set_sha256) = 64
                    AND policy_set_sha256 NOT GLOB '*[^0-9a-f]*'),
            review_version INTEGER NOT NULL CHECK(review_version >= 2),
            idempotency_key TEXT NOT NULL
                CHECK(length(idempotency_key) BETWEEN 1 AND 128),
            request_sha256 TEXT NOT NULL
                CHECK(length(request_sha256) = 64
                    AND request_sha256 NOT GLOB '*[^0-9a-f]*'),
            supersedes_decision_id TEXT,
            UNIQUE(task_id, idempotency_key),
            UNIQUE(task_id, review_version),
            UNIQUE(task_id, decision_id),
            FOREIGN KEY(task_id, supersedes_decision_id)
                REFERENCES review_decisions(task_id, decision_id)
        )
        """,
        """
        CREATE TABLE review_events (
            event_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL REFERENCES review_tasks(task_id),
            event_type TEXT NOT NULL CHECK(event_type IN (
                'task_created', 'task_claimed', 'claim_released', 'claim_expired',
                'decision_recorded', 'decision_corrected'
            )),
            reviewer_identity TEXT,
            decision_id TEXT,
            previous_decision_id TEXT,
            review_version INTEGER NOT NULL CHECK(review_version >= 1),
            created_at TEXT NOT NULL,
            UNIQUE(task_id, review_version),
            FOREIGN KEY(task_id, decision_id)
                REFERENCES review_decisions(task_id, decision_id),
            FOREIGN KEY(task_id, previous_decision_id)
                REFERENCES review_decisions(task_id, decision_id)
        )
        """,
        "CREATE INDEX review_tasks_claim_idx ON review_tasks(status, claim_expires_at)",
        "CREATE INDEX review_decisions_task_idx ON review_decisions(task_id, review_version)",
        "CREATE INDEX review_events_task_idx ON review_events(task_id, review_version)",
        """
        CREATE TRIGGER review_tasks_provenance_no_update
        BEFORE UPDATE OF task_id, assessment_id, conversation_id, transcript_sha256,
            policy_set_version, policy_set_sha256, assessment_policy_set_version,
            assessment_policy_set_sha256, assessment_sha256, assessment_json,
            finding_ids_json, priority, created_at
        ON review_tasks
        BEGIN
            SELECT RAISE(ABORT, 'review task provenance is immutable');
        END
        """,
        """
        CREATE TRIGGER review_tasks_state_transition
        BEFORE UPDATE ON review_tasks
        WHEN NEW.review_version != OLD.review_version + 1
            OR NOT (
                (OLD.status = 'pending' AND NEW.status = 'claimed')
                OR (OLD.status = 'claimed' AND NEW.status IN ('pending', 'completed'))
                OR (OLD.status = 'completed' AND NEW.status = 'completed')
            )
        BEGIN
            SELECT RAISE(ABORT, 'invalid review task transition');
        END
        """,
        """
        CREATE TRIGGER review_tasks_no_delete
        BEFORE DELETE ON review_tasks
        BEGIN
            SELECT RAISE(ABORT, 'review tasks are retained');
        END
        """,
        """
        CREATE TRIGGER review_decisions_no_update
        BEFORE UPDATE ON review_decisions
        BEGIN
            SELECT RAISE(ABORT, 'review decisions are append-only');
        END
        """,
        """
        CREATE TRIGGER review_decisions_no_delete
        BEFORE DELETE ON review_decisions
        BEGIN
            SELECT RAISE(ABORT, 'review decisions are append-only');
        END
        """,
        """
        CREATE TRIGGER review_events_no_update
        BEFORE UPDATE ON review_events
        BEGIN
            SELECT RAISE(ABORT, 'review events are append-only');
        END
        """,
        """
        CREATE TRIGGER review_events_no_delete
        BEFORE DELETE ON review_events
        BEGIN
            SELECT RAISE(ABORT, 'review events are append-only');
        END
        """,
    )
    for statement in statements:
        connection.execute(statement)


def _migration_3(connection: Connection) -> None:
    connection.execute(
        """
        CREATE TABLE audit_records_v3 (
            audit_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL UNIQUE REFERENCES submissions(submission_id),
            conversation_id TEXT NOT NULL,
            source_sha256 TEXT NOT NULL
                CHECK(length(source_sha256) = 64 AND source_sha256 NOT GLOB '*[^0-9a-f]*'),
            normalized_text_sha256 TEXT NOT NULL
                CHECK(length(normalized_text_sha256) = 64
                    AND normalized_text_sha256 NOT GLOB '*[^0-9a-f]*'),
            policy_version_id TEXT NOT NULL,
            policy_version_hash TEXT NOT NULL
                CHECK(length(policy_version_hash) = 64
                    AND policy_version_hash NOT GLOB '*[^0-9a-f]*'),
            model_version_id TEXT NOT NULL,
            model_version_hash TEXT NOT NULL
                CHECK(length(model_version_hash) = 64
                    AND model_version_hash NOT GLOB '*[^0-9a-f]*'),
            schema_version TEXT NOT NULL,
            final_classification TEXT NOT NULL CHECK(final_classification IN (
                'safe', 'confirmed_violation', 'possible_violation', 'human_review',
                'no_findings_detected'
            )),
            risk_score REAL CHECK(risk_score IS NULL OR risk_score BETWEEN 0 AND 100),
            verification_summary_json TEXT NOT NULL
                CHECK(json_valid(verification_summary_json)),
            finding_metadata_json TEXT NOT NULL
                CHECK(json_valid(finding_metadata_json)),
            completed_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        INSERT INTO audit_records_v3
        SELECT audit_id, submission_id, conversation_id, source_sha256,
            normalized_text_sha256, policy_version_id, policy_version_hash,
            model_version_id, model_version_hash, schema_version, final_classification,
            risk_score, verification_summary_json, finding_metadata_json, completed_at
        FROM audit_records
        """
    )
    connection.execute("DROP TABLE audit_records")
    connection.execute("ALTER TABLE audit_records_v3 RENAME TO audit_records")
    connection.execute(
        """
        CREATE TRIGGER audit_records_no_update
        BEFORE UPDATE ON audit_records
        BEGIN
            SELECT RAISE(ABORT, 'audit_records are append-only');
        END
        """
    )
    connection.execute(
        """
        CREATE TRIGGER audit_records_no_delete
        BEFORE DELETE ON audit_records
        BEGIN
            SELECT RAISE(ABORT, 'audit_records are append-only');
        END
        """
    )
    connection.execute(
        """
        CREATE TABLE submission_idempotency_keys (
            idempotency_key_hash TEXT PRIMARY KEY
                CHECK(length(idempotency_key_hash) = 64
                    AND idempotency_key_hash NOT GLOB '*[^0-9a-f]*'),
            request_sha256 TEXT NOT NULL
                CHECK(length(request_sha256) = 64 AND request_sha256 NOT GLOB '*[^0-9a-f]*'),
            submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX submission_idempotency_submission_idx "
        "ON submission_idempotency_keys(submission_id)"
    )
    connection.execute(
        """
        CREATE TRIGGER submission_idempotency_keys_no_update
        BEFORE UPDATE ON submission_idempotency_keys
        BEGIN
            SELECT RAISE(ABORT, 'submission idempotency keys are append-only');
        END
        """
    )
    connection.execute(
        """
        CREATE TRIGGER submission_idempotency_keys_no_delete
        BEFORE DELETE ON submission_idempotency_keys
        BEGIN
            SELECT RAISE(ABORT, 'submission idempotency keys are append-only');
        END
        """
    )
    connection.execute(
        """
        CREATE TABLE processing_assessments (
            processing_assessment_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
            attempt_id TEXT NOT NULL UNIQUE REFERENCES processing_attempts(attempt_id),
            assessment_id TEXT NOT NULL,
            assessment_status TEXT NOT NULL
                CHECK(assessment_status IN (
                    'review_required', 'no_findings_detected', 'processing_error'
                )),
            assessment_json TEXT NOT NULL
                CHECK(json_valid(assessment_json) AND json_type(assessment_json) = 'object'),
            transcript_sha256 TEXT NOT NULL
                CHECK(length(transcript_sha256) = 64 AND transcript_sha256 NOT GLOB '*[^0-9a-f]*'),
            policy_set_version TEXT NOT NULL,
            policy_set_sha256 TEXT NOT NULL
                CHECK(length(policy_set_sha256) = 64
                    AND policy_set_sha256 NOT GLOB '*[^0-9a-f]*'),
            detector_version TEXT NOT NULL,
            detector_sha256 TEXT NOT NULL
                CHECK(length(detector_sha256) = 64
                    AND detector_sha256 NOT GLOB '*[^0-9a-f]*'),
            processing_version TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX processing_assessments_submission_idx "
        "ON processing_assessments(submission_id, created_at)"
    )
    connection.execute(
        """
        CREATE TRIGGER processing_assessments_no_update
        BEFORE UPDATE ON processing_assessments
        BEGIN
            SELECT RAISE(ABORT, 'processing assessments are append-only');
        END
        """
    )
    connection.execute(
        """
        CREATE TRIGGER processing_assessments_no_delete
        BEFORE DELETE ON processing_assessments
        BEGIN
            SELECT RAISE(ABORT, 'processing assessments are append-only');
        END
        """
    )


def _migration_4(connection: Connection) -> None:
    connection.execute(
        "CREATE INDEX sensitive_payloads_created_idx "
        "ON sensitive_payloads(created_at, submission_id)"
    )


MIGRATIONS: tuple[tuple[int, Migration], ...] = (
    (1, _migration_1),
    (2, _migration_2),
    (3, _migration_3),
    (4, _migration_4),
)
LATEST_SCHEMA_VERSION = MIGRATIONS[-1][0]
