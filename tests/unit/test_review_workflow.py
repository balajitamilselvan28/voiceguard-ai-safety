"""Human-review task, decision, privacy, and concurrency invariants."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from voiceguard.aggregation.models import AssessmentStatus, ConversationAssessment
from voiceguard.aggregation.service import ConversationAssessmentService
from voiceguard.config import Settings
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.main import create_app
from voiceguard.review.models import (
    IneligibleAssessment,
    InvalidReviewInput,
    InvalidReviewTransition,
    ReviewConflict,
    ReviewDecisionType,
    ReviewEventType,
    ReviewIdempotencyConflict,
    ReviewVersionConflict,
)
from voiceguard.review.service import ReviewWorkflowService
from voiceguard.storage.migrations import MIGRATIONS
from voiceguard.storage.repository import SQLiteRepository


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2025, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **delta: int) -> None:
        self.value += timedelta(**delta)


def build_assessment(
    text: str = "I guarantee your loan will be approved.",
) -> ConversationAssessment:
    ingestion = ingest_transcript(
        {
            "conversation_id": "review-conversation",
            "turns": [
                {
                    "turn_id": "turn-1",
                    "turn_index": 0,
                    "speaker_role": "agent",
                    "text": text,
                }
            ],
        }
    )
    detection = DeterministicDetectionService().detect(ingestion)
    return ConversationAssessmentService().assess(detection)


def make_repository(database_path, *, clock: MutableClock | None = None) -> SQLiteRepository:
    repository = SQLiteRepository(
        database_path,
        clock=clock,
        busy_timeout_ms=500,
        write_retries=2,
        sleep=lambda _: None,
    )
    assert repository.initialize() == 4
    return repository


def create_task(service: ReviewWorkflowService):
    created = service.create_task(build_assessment())
    assert created.task.status.value == "pending"
    return created.task


def test_only_review_required_assessments_create_tasks(tmp_path) -> None:
    repository = make_repository(tmp_path / "reviews.sqlite3")
    service = ReviewWorkflowService(repository)
    no_findings = build_assessment("Thank you for explaining the terms.")
    processing_error = ConversationAssessmentService().assess([])

    assert no_findings.status is AssessmentStatus.NO_FINDINGS_DETECTED
    assert processing_error.status is AssessmentStatus.PROCESSING_ERROR
    with pytest.raises(IneligibleAssessment):
        service.create_task(no_findings)
    with pytest.raises(IneligibleAssessment):
        service.create_task(processing_error)
    assert service.create_task(build_assessment()).duplicate is False


def test_review_migration_upgrades_existing_schema_without_losing_submissions(
    tmp_path,
    monkeypatch,
) -> None:
    database_path = tmp_path / "upgrade.sqlite3"
    repository = SQLiteRepository(database_path)
    connection = repository._connect()
    try:
        connection.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        MIGRATIONS[0][1](connection)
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
                "submission-before-review-migration",
                "a" * 64,
                "existing-conversation",
                "b" * 64,
                "c" * 64,
                "1",
                "policy-v1",
                "d" * 64,
                "model-v1",
                "e" * 64,
                "1",
                "2025-01-01T00:00:00Z",
                "2025-01-01T00:00:00Z",
            ),
        )
        connection.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (1, ?)",
            ("2025-01-01T00:00:00Z",),
        )
    finally:
        connection.close()

    def fail_review_migration(connection) -> None:
        connection.execute("CREATE TABLE migration_rollback_probe (id INTEGER PRIMARY KEY)")
        raise RuntimeError("injected migration failure")

    monkeypatch.setattr(
        "voiceguard.storage.repository.MIGRATIONS",
        ((1, MIGRATIONS[0][1]), (2, fail_review_migration)),
    )
    with pytest.raises(RuntimeError, match="injected migration failure"):
        repository.initialize()
    connection = repository._connect()
    try:
        assert connection.execute(
            "SELECT MAX(version) FROM schema_migrations"
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'migration_rollback_probe'"
        ).fetchone()[0] == 0
    finally:
        connection.close()

    monkeypatch.setattr(
        "voiceguard.storage.repository.MIGRATIONS",
        MIGRATIONS,
    )
    assert repository.initialize() == 4
    connection = repository._connect()
    try:
        assert connection.execute(
            "SELECT conversation_id FROM submissions WHERE submission_id = ?",
            ("submission-before-review-migration",),
        ).fetchone()[0] == "existing-conversation"
        assert connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'review_tasks'"
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_task_creation_is_idempotent_and_assessment_conflicts_are_rejected(tmp_path) -> None:
    repository = make_repository(tmp_path / "idempotent.sqlite3")
    service = ReviewWorkflowService(repository)
    assessment = build_assessment()
    original_assessment = assessment.model_dump(mode="json")

    first = service.create_task(assessment)
    duplicate = service.create_task(assessment)

    assert first.duplicate is False
    assert duplicate.duplicate is True
    assert duplicate.task.task_id == first.task.task_id
    assert assessment.model_dump(mode="json") == original_assessment
    assert first.task.assessment.model_dump(mode="json") == original_assessment
    conflicting = assessment.model_copy(update={"policy_set_version": "different-policy-set"})
    with pytest.raises(ReviewConflict, match="different assessment content"):
        service.create_task(conflicting)
    assert len(service.get_events(first.task.task_id)) == 1


def test_concurrent_reviewers_cannot_claim_one_task(tmp_path) -> None:
    database_path = tmp_path / "claim-race.sqlite3"
    repository = make_repository(database_path)
    other_repository = SQLiteRepository(database_path, busy_timeout_ms=500, write_retries=2)
    service = ReviewWorkflowService(repository)
    task = create_task(service)
    barrier = threading.Barrier(2)

    def claim(repository: SQLiteRepository, reviewer: str):
        barrier.wait()
        try:
            return repository.claim_review_task(
                task.task_id,
                reviewer_identity=reviewer,
                expected_review_version=1,
            )
        except ReviewVersionConflict:
            return "stale"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda item: claim(*item),
                [(repository, "reviewer-a"), (other_repository, "reviewer-b")],
            )
        )

    successful = [result for result in results if result != "stale" and result.claimed]
    assert len(successful) == 1
    assert sum(result == "stale" for result in results) == 1
    persisted = service.get_task_metadata(task.task_id)
    assert persisted.status.value == "claimed"
    assert persisted.assigned_reviewer in {"reviewer-a", "reviewer-b"}
    assert len(service.get_events(task.task_id)) == 2


def test_decision_is_idempotent_append_only_and_correction_links_history(tmp_path) -> None:
    database_path = tmp_path / "decisions.sqlite3"
    repository = make_repository(database_path)
    service = ReviewWorkflowService(repository)
    task = create_task(service)
    claimed = service.claim(
        task.task_id,
        reviewer_identity="reviewer-a",
        expected_review_version=1,
    ).task
    finding_id = task.finding_ids[0]
    request = {
        "reviewer_identity": "reviewer-a",
        "decision_type": ReviewDecisionType.DISMISSED,
        "finding_ids": [finding_id],
        "rationale": "The cited utterance is not supported by the surrounding context.",
        "expected_review_version": claimed.review_version,
        "idempotency_key": "decision-request-1",
    }

    first = service.decide(task.task_id, **request)
    retried = service.decide(task.task_id, **request)

    assert first.duplicate is False
    assert retried.duplicate is True
    assert first.decision.decision_id == retried.decision.decision_id
    assert first.task.status.value == "completed"
    with pytest.raises(ReviewIdempotencyConflict):
        service.decide(
            task.task_id,
            **{
                **request,
                "decision_type": ReviewDecisionType.CONFIRMED_VIOLATION,
            },
        )
    with pytest.raises(InvalidReviewTransition):
        service.decide(
            task.task_id,
            **{
                **request,
                "idempotency_key": "decision-request-conflict",
                "decision_type": ReviewDecisionType.CONFIRMED_VIOLATION,
                "expected_review_version": first.task.review_version,
            },
        )

    corrected = service.correct_decision(
        task.task_id,
        reviewer_identity="reviewer-b",
        decision_type=ReviewDecisionType.INSUFFICIENT_EVIDENCE,
        finding_ids=[finding_id],
        rationale="A correction after reviewing the complete available record.",
        expected_review_version=first.task.review_version,
        idempotency_key="decision-correction-1",
        supersedes_decision_id=first.decision.decision_id,
    )
    history = service.get_decisions(task.task_id)
    events = service.get_events(task.task_id)

    assert len(history) == 2
    assert history[0].decision_type is ReviewDecisionType.DISMISSED
    assert history[1].supersedes_decision_id == history[0].decision_id
    assert history[1].assessment_id == task.assessment_id
    assert history[1].transcript_sha256 == task.transcript_sha256
    assert history[1].policy_set_version == task.policy_set_version
    assert history[1].policy_set_sha256 == task.policy_set_sha256
    assert [event.event_type for event in events] == [
        ReviewEventType.TASK_CREATED,
        ReviewEventType.TASK_CLAIMED,
        ReviewEventType.DECISION_RECORDED,
        ReviewEventType.DECISION_CORRECTED,
    ]
    assert corrected.task.current_decision_id == history[1].decision_id
    with sqlite3.connect(database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE review_decisions SET rationale = 'rewritten' WHERE decision_id = ?",
                (history[0].decision_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "DELETE FROM review_events WHERE task_id = ?",
                (task.task_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="provenance is immutable"):
            connection.execute(
                """
                UPDATE review_tasks
                SET transcript_sha256 = ?, review_version = review_version + 1
                WHERE task_id = ?
                """,
                ("f" * 64, task.task_id),
            )


def test_concurrent_decisions_cannot_complete_task_twice(tmp_path) -> None:
    database_path = tmp_path / "decision-race.sqlite3"
    repository = make_repository(database_path)
    service = ReviewWorkflowService(repository)
    task = create_task(service)
    claimed = service.claim(
        task.task_id,
        reviewer_identity="reviewer-a",
        expected_review_version=1,
    ).task
    barrier = threading.Barrier(2)

    def decide(reviewer: str, decision_type: ReviewDecisionType, key: str):
        barrier.wait()
        try:
            return repository.record_review_decision(
                task.task_id,
                reviewer_identity=reviewer,
                decision_type=decision_type,
                finding_ids=[task.finding_ids[0]],
                rationale="Review decision based on the available finding metadata.",
                expected_review_version=claimed.review_version,
                idempotency_key=key,
            )
        except (InvalidReviewTransition, ReviewVersionConflict):
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda item: decide(*item),
                [
                    ("reviewer-a", ReviewDecisionType.DISMISSED, "race-a"),
                    ("reviewer-b", ReviewDecisionType.ESCALATED, "race-b"),
                ],
            )
        )

    assert sum(result != "conflict" for result in results) == 1
    assert sum(result == "conflict" for result in results) == 1
    assert len(service.get_decisions(task.task_id)) == 1
    assert service.get_task_metadata(task.task_id).status.value == "completed"


def test_stale_claim_expiry_and_release_are_explicit_events(tmp_path) -> None:
    clock = MutableClock()
    repository = make_repository(tmp_path / "claim-expiry.sqlite3", clock=clock)
    service = ReviewWorkflowService(repository)
    task = create_task(service)
    claimed = service.claim(
        task.task_id,
        reviewer_identity="reviewer-a",
        expected_review_version=1,
        lease_seconds=5,
    ).task
    with pytest.raises(ReviewVersionConflict):
        service.release(
            task.task_id,
            reviewer_identity="reviewer-a",
            expected_review_version=1,
        )

    clock.advance(seconds=6)
    result = service.claim(
        task.task_id,
        reviewer_identity="reviewer-b",
        expected_review_version=claimed.review_version,
    )
    assert result.claim_expired is True
    assert result.claimed is False
    assert result.task.status.value == "pending"
    assert service.get_events(task.task_id)[-1].event_type is ReviewEventType.CLAIM_EXPIRED

    reclaimed = service.claim(
        task.task_id,
        reviewer_identity="reviewer-b",
        expected_review_version=result.task.review_version,
    ).task
    released = service.release(
        task.task_id,
        reviewer_identity="reviewer-b",
        expected_review_version=reclaimed.review_version,
    )
    assert released.status.value == "pending"
    assert service.get_events(task.task_id)[-1].event_type is ReviewEventType.CLAIM_RELEASED


def test_transaction_failure_leaves_no_partial_task_or_decision(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "rollback.sqlite3"
    repository = make_repository(database_path)
    service = ReviewWorkflowService(repository)
    assessment = build_assessment()
    original_append = SQLiteRepository._append_review_event

    def fail_creation(connection, **kwargs):
        raise RuntimeError("injected review event failure")

    monkeypatch.setattr(
        SQLiteRepository,
        "_append_review_event",
        staticmethod(fail_creation),
    )
    with pytest.raises(RuntimeError, match="injected"):
        service.create_task(assessment)
    assert repository.get_review_task_for_assessment(assessment.assessment_id) is None

    monkeypatch.setattr(
        SQLiteRepository,
        "_append_review_event",
        staticmethod(original_append),
    )
    task = create_task(service)
    claimed = service.claim(
        task.task_id,
        reviewer_identity="reviewer-a",
        expected_review_version=1,
    ).task
    monkeypatch.setattr(
        SQLiteRepository,
        "_append_review_event",
        staticmethod(fail_creation),
    )
    with pytest.raises(RuntimeError, match="injected"):
        service.decide(
            task.task_id,
            reviewer_identity="reviewer-a",
            decision_type=ReviewDecisionType.CONFIRMED_VIOLATION,
            finding_ids=[task.finding_ids[0]],
            rationale="The evidence supports this reviewer decision.",
            expected_review_version=claimed.review_version,
            idempotency_key="rollback-decision",
        )

    assert repository.get_review_decisions(task.task_id) == []
    unchanged = repository.get_review_task(task.task_id)
    assert unchanged.status.value == "claimed"
    assert unchanged.review_version == claimed.review_version


def test_invalid_identity_unknown_findings_and_sensitive_rationale_are_rejected(tmp_path) -> None:
    repository = make_repository(tmp_path / "input-validation.sqlite3")
    service = ReviewWorkflowService(repository)
    task = create_task(service)
    with pytest.raises(InvalidReviewInput):
        service.claim(
            task.task_id,
            reviewer_identity=" ",
            expected_review_version=1,
        )
    claimed = service.claim(
        task.task_id,
        reviewer_identity="reviewer-a",
        expected_review_version=1,
    ).task
    with pytest.raises(InvalidReviewInput, match="outside the assessment"):
        service.decide(
            task.task_id,
            reviewer_identity="reviewer-a",
            decision_type=ReviewDecisionType.DISMISSED,
            finding_ids=["finding_" + ("0" * 32)],
            rationale="A valid but unrelated finding was supplied.",
            expected_review_version=claimed.review_version,
            idempotency_key="unknown-finding",
        )

    pii_assessment = build_assessment("My phone number is 202-555-0182.")
    pii_task = service.create_task(pii_assessment).task
    pii_claim = service.claim(
        pii_task.task_id,
        reviewer_identity="reviewer-b",
        expected_review_version=1,
    ).task
    assert "202-555-0182" not in pii_task.model_dump_json()
    with pytest.raises(ValueError, match="recognized sensitive values"):
        service.decide(
            pii_task.task_id,
            reviewer_identity="reviewer-b",
            decision_type=ReviewDecisionType.INSUFFICIENT_EVIDENCE,
            finding_ids=[pii_task.finding_ids[0]],
            rationale="The customer supplied 202-555-0182.",
            expected_review_version=pii_claim.review_version,
            idempotency_key="pii-rationale",
        )


def test_review_does_not_create_audit_records_or_expose_review_api(tmp_path) -> None:
    repository = make_repository(tmp_path / "boundary.sqlite3")
    service = ReviewWorkflowService(repository)
    submission = repository.create_or_get_submission(
        ingest_transcript(
            {
                "conversation_id": "unprocessed-review-submission",
                "turns": [
                    {
                        "turn_id": "turn-1",
                        "turn_index": 0,
                        "speaker_role": "customer",
                        "text": "A fictional submission not connected to this assessment.",
                    }
                ],
            }
        )
    )
    task = create_task(service)
    assert task.assessment.status is AssessmentStatus.REVIEW_REQUIRED
    assert "I guarantee your loan will be approved." not in task.model_dump_json()
    assert repository.get_review_events(task.task_id)[0].event_type is (
        ReviewEventType.TASK_CREATED
    )
    with sqlite3.connect(repository.database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM audit_records").fetchone()[0] == 0
    stored_submission = repository.get_submission(submission.submission.submission_id)
    assert stored_submission is not None
    assert stored_submission.state.value == "received"
    assert stored_submission.audit_id is None

    app = create_app(Settings(database_path=str(tmp_path / "api-boundary.sqlite3")))
    with TestClient(app) as client:
        response = client.post("/v1/reviews/tasks", json={})
    assert response.status_code == 404
