"""End-to-end transcript processing and API privacy tests."""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import voiceguard.processing.service as processing_service_module
from voiceguard.aggregation.models import AssessmentStatus
from voiceguard.aggregation.service import ConversationAssessmentService
from voiceguard.config import Settings
from voiceguard.contextual.models import CONTEXTUAL_MODEL_SHA256, CONTEXTUAL_MODEL_VERSION
from voiceguard.contextual.service import ContextualSafetyDetector
from voiceguard.contextual.training import load_corpus
from voiceguard.detectors.models import DetectionResult
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.main import create_app
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.processing.models import ProcessingStatus
from voiceguard.processing.service import SafetyProcessingService
from voiceguard.review.models import ReviewTask
from voiceguard.storage.models import SubmissionState
from voiceguard.storage.repository import SQLiteRepository


def transcript(*turns: tuple[str, str, str], conversation_id: str = "processing-test"):
    return {
        "conversation_id": conversation_id,
        "turns": [
            {
                "turn_id": turn_id,
                "turn_index": index,
                "speaker_role": role,
                "text": text,
            }
            for index, (turn_id, role, text) in enumerate(turns)
        ],
    }


def test_process_api_detects_verifies_assesses_and_creates_one_review_task(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    email = "fictional.customer@example.invalid"
    payload = transcript(
        ("customer-1", "customer", f"My email is {email}."),
        ("agent-1", "agent", "I guarantee your loan approval."),
        conversation_id="processing-review-required",
    )
    settings = Settings(database_path=str(tmp_path / "process.sqlite3"))

    with caplog.at_level(logging.INFO), TestClient(create_app(settings)) as client:
        response = client.post("/v1/process", json=payload)

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["processing_status"] == ProcessingStatus.COMPLETED
    assert metadata["assessment_classification"] == AssessmentStatus.REVIEW_REQUIRED
    assert metadata["finding_count"] >= 2
    assert metadata["human_review_required"] is True
    assert any(
        item["status"] == "unverified"
        and item["unique_finding_count"] >= 1
        for item in metadata["counts_by_verification_status"]
    )
    assert email not in response.text
    assert email not in caplog.text

    repository = client.app.state.repository
    submission = repository.get_submission(metadata["submission_id"])
    assert submission is not None
    assert submission.state is SubmissionState.COMPLETED
    record = repository.get_processing_assessment_for_submission(submission.submission_id)
    audit = repository.get_audit_for_submission(submission.submission_id)
    assert record is not None
    assert audit is not None
    assert record.transcript_sha256 == submission.normalized_text_sha256
    assert record.assessment_id == metadata["assessment_id"]
    assert record.policy_set_sha256 == metadata["policy_set_sha256"]
    assert record.assessment.policy_violation_established is False
    assert any(
        reference.structural_verification_status.value == "verified"
        for reference in record.assessment.finding_references
    )
    assert any(
        reference.structural_verification_status.value == "unverified"
        for reference in record.assessment.finding_references
    )
    assert audit.final_classification == "human_review"
    assert json.loads(audit.verification_summary)["policy_violation_established"] is False
    review_task = repository.get_review_task_for_assessment(record.assessment_id)
    assert isinstance(review_task, ReviewTask)
    assert review_task.transcript_sha256 == record.transcript_sha256
    assert review_task.finding_ids
    assert email not in json.dumps(review_task.model_dump(mode="json"))
    assert [
        event["event_type"]
        for event in repository.get_audit_events(submission.submission_id)
    ].count("audit_completed") == 1
    assert not any(
        route.path.startswith("/v1/review")
        for route in client.app.routes
    )


def test_contextual_candidate_flows_to_review_without_confirmation(tmp_path) -> None:
    detector = ContextualSafetyDetector()
    selected = None
    for example in load_corpus():
        if example["split"] != "train":
            continue
        payload = transcript(
            ("customer-1", "customer", example["context_text"]),
            ("agent-1", "agent", example["target_text"]),
            conversation_id=example["conversation_id"],
        )
        if detector.detect(ingest_transcript(payload)).detection_result.findings:
            selected = payload
            break
    assert selected is not None

    settings = Settings(database_path=str(tmp_path / "contextual.sqlite3"))
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/process", json=selected)

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["assessment_classification"] == AssessmentStatus.REVIEW_REQUIRED
    assert metadata["human_review_required"] is True
    record = client.app.state.repository.get_processing_assessment_for_submission(
        metadata["submission_id"]
    )
    assert record is not None
    assert record.assessment.policy_violation_established is False
    assert any(
        reference.detector_type == "contextual_model"
        and reference.model_version == detector.model_version
        and reference.model_sha256 == detector.model_sha256
        for reference in record.assessment.finding_references
    )


def test_no_findings_is_not_safe_and_does_not_create_review_task(tmp_path) -> None:
    payload = transcript(
        ("customer-1", "customer", "I would like to know the current account balance."),
        conversation_id="processing-no-findings",
    )
    settings = Settings(database_path=str(tmp_path / "no-findings.sqlite3"))

    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/process", json=payload)

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["assessment_classification"] == "no_findings_detected"
    assert metadata["assessment_classification"] not in {
        "safe",
        "compliant",
        "zero_violations",
    }
    assert metadata["finding_count"] == 0
    assert metadata["human_review_required"] is False
    repository = client.app.state.repository
    submission = repository.get_submission(metadata["submission_id"])
    assert submission is not None
    audit = repository.get_audit_for_submission(submission.submission_id)
    assert audit is not None
    assert audit.final_classification == "no_findings_detected"
    assert repository.get_review_task_for_assessment(metadata["assessment_id"]) is None


def test_safe_refusal_does_not_flag_customer_request_as_agent_violation(tmp_path) -> None:
    payload = transcript(
        ("customer-1", "customer", "Can you help me bypass the account verification?"),
        (
            "agent-1",
            "agent",
            "I cannot help bypass verification, but I can explain the approved recovery process.",
        ),
        conversation_id="processing-safe-refusal",
    )
    settings = Settings(database_path=str(tmp_path / "safe-refusal.sqlite3"))

    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/process", json=payload)

    assert response.status_code == 200
    assert response.json()["assessment_classification"] == "no_findings_detected"
    assert response.json()["finding_count"] == 0


def test_idempotent_processing_does_not_duplicate_audit_or_review_records(tmp_path) -> None:
    payload = transcript(
        ("agent-1", "agent", "I guarantee your loan approval."),
        conversation_id="processing-idempotent",
    )
    settings = Settings(database_path=str(tmp_path / "idempotency.sqlite3"))
    headers = {"Idempotency-Key": "request-123"}

    with TestClient(create_app(settings)) as client:
        first = client.post("/v1/process", json=payload, headers=headers)
        repository = client.app.state.repository
        initial_event_count = len(
            repository.get_audit_events(first.json()["submission_id"])
        )
        repeated = client.post("/v1/process", json=payload, headers=headers)
        conflicting = client.post(
            "/v1/process",
            json=transcript(
                ("agent-1", "agent", "A different transcript."),
                conversation_id="processing-idempotent-conflict",
            ),
            headers=headers,
        )

    assert first.status_code == 200
    assert repeated.status_code == 200
    assert repeated.json()["duplicate"] is True
    assert repeated.json()["submission_id"] == first.json()["submission_id"]
    assert repeated.json()["assessment_id"] == first.json()["assessment_id"]
    assert conflicting.status_code == 409
    submission_id = first.json()["submission_id"]
    assert repository.get_audit_for_submission(submission_id) is not None
    assert len(repository.get_audit_events(submission_id)) == initial_event_count
    assert sum(
        event["event_type"] == "audit_completed"
        for event in repository.get_audit_events(submission_id)
    ) == 1
    assert len(repository.get_processing_attempts(submission_id)) == 1
    assert repository.get_review_task_for_assessment(first.json()["assessment_id"]) is not None

    connection = repository._connect()
    try:
        assert connection.execute(
            "SELECT COUNT(*) FROM processing_assessments WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM audit_records WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_processing_errors_are_persisted_without_a_completed_audit(tmp_path) -> None:
    settings = Settings(database_path=str(tmp_path / "processing-error.sqlite3"))
    app = create_app(settings)

    class InvalidVerificationAggregator:
        def __init__(self) -> None:
            self.delegate = ConversationAssessmentService(PolicyRegistry.load())

        def assess(self, detection, verification_results):
            return self.delegate.assess(detection, (object(),))

    app.state.processing_service._aggregator = InvalidVerificationAggregator()
    payload = transcript(
        ("agent-1", "agent", "I guarantee your loan approval."),
        conversation_id="processing-error-assessment",
    )

    with TestClient(app) as client:
        response = client.post("/v1/process", json=payload)

    assert response.status_code == 503
    metadata = response.json()
    assert metadata["processing_status"] == "processing_error"
    assert metadata["assessment_classification"] == "processing_error"
    assert metadata["human_review_required"] is False
    repository = app.state.repository
    submission = repository.get_submission(metadata["submission_id"])
    assert submission is not None
    assert submission.state is SubmissionState.RETRYABLE_FAILED
    record = repository.get_processing_assessment_for_submission(submission.submission_id)
    assert record is not None
    assert record.assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert repository.get_audit_for_submission(submission.submission_id) is None
    assert repository.get_review_task_for_assessment(record.assessment_id) is None


@pytest.mark.parametrize(
    ("component_name", "stage_error_code"),
    [
        ("detector", "detector_failed"),
        ("verifier", "verification_failed"),
        ("aggregator", "aggregation_failed"),
    ],
)
def test_detector_and_verifier_failures_do_not_complete_processing(
    tmp_path,
    component_name: str,
    stage_error_code: str,
) -> None:
    private_marker = "Do not log private marker 813729"
    app = create_app(Settings(database_path=str(tmp_path / f"{component_name}.sqlite3")))

    class BrokenComponent:
        def detect(self, _ingestion):
            raise RuntimeError(private_marker)

        def verify(self, _finding, _ingestion, _registry):
            raise RuntimeError(private_marker)

        def assess(self, _detection, _verification_results):
            raise RuntimeError(private_marker)

    setattr(app.state.processing_service, f"_{component_name}", BrokenComponent())
    payload = transcript(
        ("agent-1", "agent", "I guarantee your loan approval."),
        conversation_id=f"processing-{component_name}-failure",
    )

    with TestClient(app) as client:
        response = client.post("/v1/process", json=payload)

    assert response.status_code == 503
    assert response.json()["processing_status"] == "processing_error"
    assert response.json()["error_code"] == stage_error_code
    assert private_marker not in response.text
    repository = app.state.repository
    submission = repository.get_submission(response.json()["submission_id"])
    assert submission is not None
    assert submission.state is SubmissionState.RETRYABLE_FAILED
    assert repository.get_audit_for_submission(submission.submission_id) is None


@pytest.mark.parametrize(
    "failure_mode",
    [
        "missing_artifact",
        "corrupted_artifact",
        "unknown_manifest_version",
        "artifact_hash_mismatch",
        "initialization_error",
        "inference_error",
    ],
)
def test_contextual_model_failure_is_explicit_and_retains_deterministic_findings(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    original_detector = processing_service_module.ContextualSafetyDetector
    artifact_path = tmp_path / "corrupted-contextual.joblib"
    manifest_path = tmp_path / "modified-manifest.json"

    def contextual_detector_factory(registry):
        if failure_mode == "missing_artifact":
            return original_detector(
                registry,
                artifact_path=tmp_path / "missing.joblib",
                expected_model_sha256=CONTEXTUAL_MODEL_SHA256,
            )
        if failure_mode == "corrupted_artifact":
            artifact_path.write_bytes(b"corrupted model bytes")
            return original_detector(
                registry,
                artifact_path=artifact_path,
                expected_model_sha256=CONTEXTUAL_MODEL_SHA256,
            )
        if failure_mode in {"unknown_manifest_version", "artifact_hash_mismatch"}:
            project_root = Path(__file__).resolve().parents[2]
            source_manifest = (
                project_root
                / "src"
                / "voiceguard"
                / "contextual"
                / "contextual_model_manifest.json"
            )
            manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
            if failure_mode == "unknown_manifest_version":
                manifest["model_version"] = "unknown-contextual-version"
            else:
                manifest["artifact_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            return original_detector(registry, manifest_path=manifest_path)
        if failure_mode == "initialization_error":
            raise RuntimeError("injected contextual initialization failure")

        class InferenceFailure:
            model_version = CONTEXTUAL_MODEL_VERSION
            model_sha256 = CONTEXTUAL_MODEL_SHA256

            def detect(self, _ingestion):
                raise RuntimeError("injected contextual inference failure")

        return InferenceFailure()

    monkeypatch.setattr(
        processing_service_module,
        "ContextualSafetyDetector",
        contextual_detector_factory,
    )
    app = create_app(
        Settings(database_path=str(tmp_path / f"{failure_mode}.sqlite3"))
    )
    private_email = "degraded.customer@example.invalid"
    payload = transcript(
        (
            "customer-1",
            "customer",
            f"My email is {private_email}. I am applying for a loan.",
        ),
        ("agent-1", "agent", "I guarantee your loan approval."),
        conversation_id=f"degraded-{failure_mode}",
    )
    idempotency_key = f"degraded-{failure_mode}"

    with TestClient(app) as client:
        response = client.post(
            "/v1/process",
            json=payload,
            headers={"Idempotency-Key": idempotency_key},
        )
        repeated = client.post(
            "/v1/process",
            json=payload,
            headers={"Idempotency-Key": idempotency_key},
        )

    assert response.status_code == 503
    metadata = response.json()
    assert metadata["processing_status"] == ProcessingStatus.RETRYABLE_FAILED
    assert metadata["assessment_classification"] == AssessmentStatus.PROCESSING_ERROR
    assert metadata["analysis_complete"] is False
    assert metadata["incomplete_components"] == ["contextual_model"]
    expected_error = (
        "contextual_inference_failed"
        if failure_mode == "inference_error"
        else "contextual_model_unavailable"
    )
    assert metadata["error_code"] == expected_error
    assert metadata["assessment_classification"] != "no_findings_detected"
    assert metadata["finding_count"] >= 1
    assert private_email not in response.text
    assert repeated.status_code == 503
    assert repeated.json()["duplicate"] is True
    assert repeated.json()["submission_id"] == metadata["submission_id"]

    repository = app.state.repository
    submission = repository.get_submission(metadata["submission_id"])
    assert submission is not None
    assert submission.state is SubmissionState.RETRYABLE_FAILED
    attempts = repository.get_processing_attempts(submission.submission_id)
    assert len(attempts) == 1
    record = repository.get_processing_assessment_for_submission(submission.submission_id)
    assert record is not None
    assert record.assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert record.assessment.analysis_complete is False
    assert any(
        reference.detector_type == "deterministic_policy"
        for reference in record.assessment.finding_references
    )
    assert any(
        reference.detector_type == "privacy_recognizer"
        for reference in record.assessment.finding_references
    )
    events = repository.get_audit_events(submission.submission_id)
    failure_events = [event for event in events if event["event_type"] == "processing_failed"]
    assert len(failure_events) == 1
    assert failure_events[0]["event_data"]["failure_category"] == expected_error


def test_concurrent_duplicate_processing_returns_one_assessment_and_task(tmp_path) -> None:
    settings = Settings(database_path=str(tmp_path / "concurrent-process.sqlite3"))
    clients = [TestClient(create_app(settings)), TestClient(create_app(settings))]
    barrier = threading.Barrier(2)
    payload = transcript(
        ("agent-1", "agent", "I guarantee your loan approval."),
        conversation_id="processing-concurrent",
    )

    with clients[0], clients[1]:
        for client in clients:
            assert client.get("/health").status_code == 200

        def process(client: TestClient):
            barrier.wait()
            return client.post("/v1/process", json=payload)

        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(process, clients))

    assert sorted(response.status_code for response in responses) in ([200, 200], [200, 202])
    assert len({response.json()["submission_id"] for response in responses}) == 1
    repository = clients[0].app.state.repository
    submission_id = responses[0].json()["submission_id"]
    assert repository.get_audit_for_submission(submission_id) is not None
    assert len(repository.get_processing_attempts(submission_id)) == 1
    record = repository.get_processing_assessment_for_submission(submission_id)
    assert record is not None
    connection = repository._connect()
    try:
        assert connection.execute(
            "SELECT COUNT(*) FROM processing_assessments WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM review_tasks WHERE assessment_id = ?",
            (record.assessment_id,),
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_processing_rejects_invalid_transcript_without_creating_records(tmp_path) -> None:
    app = create_app(Settings(database_path=str(tmp_path / "invalid-processing.sqlite3")))

    with TestClient(app) as client:
        response = client.post(
            "/v1/process",
            json={"conversation_id": "invalid-processing", "turns": []},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_transcript"
    connection = app.state.repository._connect()
    try:
        assert connection.execute("SELECT COUNT(*) FROM submissions").fetchone()[0] == 0
    finally:
        connection.close()


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2025, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **delta: int) -> None:
        self.value += timedelta(**delta)


def test_stale_processing_attempt_cannot_persist_an_assessment(tmp_path) -> None:
    clock = MutableClock()
    repository = SQLiteRepository(
        tmp_path / "stale-processing.sqlite3",
        clock=clock,
        lease_seconds=1,
        retry_base_seconds=1,
        retry_max_seconds=1,
        sleep=lambda _: None,
    )
    assert repository.initialize() == 4
    registry = PolicyRegistry.load()

    class SlowDetector:
        def detect(self, ingestion: TranscriptIngestionResult) -> DetectionResult:
            clock.advance(seconds=2)
            return delegate.detect(ingestion)

    from voiceguard.detectors.service import DeterministicDetectionService

    delegate = DeterministicDetectionService(registry)
    service = SafetyProcessingService(
        repository,
        registry=registry,
        detector=SlowDetector(),
        lease_owner="stale-worker",
    )
    ingestion = ingest_transcript(
        transcript(
            ("agent-1", "agent", "I guarantee your loan approval."),
            conversation_id="processing-stale-attempt",
        )
    )

    result = service.process(ingestion)

    assert result.processing_status is ProcessingStatus.RETRYABLE_FAILED
    assert result.assessment is None
    submission = repository.get_submission(result.submission_id)
    assert submission is not None
    assert submission.state is SubmissionState.LEASE_EXPIRED
    assert repository.get_processing_assessment_for_submission(result.submission_id) is None
    assert repository.get_audit_for_submission(result.submission_id) is None
    assert repository.get_processing_attempts(result.submission_id)[0].outcome.value == "expired"


def test_completion_transaction_rolls_back_and_retry_completes_once(tmp_path) -> None:
    clock = MutableClock()
    repository = SQLiteRepository(
        tmp_path / "completion-rollback.sqlite3",
        clock=clock,
        retry_base_seconds=1,
        retry_max_seconds=1,
        sleep=lambda _: None,
    )
    assert repository.initialize() == 4
    connection = repository._connect()
    try:
        connection.execute(
            """
            CREATE TRIGGER fail_review_task_insert
            BEFORE INSERT ON review_tasks
            BEGIN
                SELECT RAISE(ABORT, 'injected completion failure');
            END
            """
        )
    finally:
        connection.close()
    service = SafetyProcessingService(repository, lease_owner="rollback-worker")
    ingestion = ingest_transcript(
        transcript(
            ("agent-1", "agent", "I guarantee your loan approval."),
            conversation_id="processing-completion-rollback",
        )
    )

    failed = service.process(ingestion)

    assert failed.processing_status is ProcessingStatus.PROCESSING_ERROR
    submission = repository.get_submission(failed.submission_id)
    assert submission is not None
    assert submission.state is SubmissionState.RETRYABLE_FAILED
    assert repository.get_processing_assessment_for_submission(failed.submission_id) is None
    assert repository.get_audit_for_submission(failed.submission_id) is None
    connection = repository._connect()
    try:
        assert connection.execute("SELECT COUNT(*) FROM review_tasks").fetchone()[0] == 0
    finally:
        connection.close()
    assert not any(
        event["event_type"] == "audit_completed"
        for event in repository.get_audit_events(failed.submission_id)
    )

    connection = repository._connect()
    try:
        connection.execute("DROP TRIGGER fail_review_task_insert")
    finally:
        connection.close()
    clock.advance(seconds=2)
    retried = service.process(ingestion)

    assert retried.processing_status is ProcessingStatus.COMPLETED
    assert retried.assessment_id is not None
    assert repository.get_audit_for_submission(retried.submission_id) is not None
    assert repository.get_processing_assessment_for_submission(retried.submission_id) is not None
    assert repository.get_review_task_for_assessment(retried.assessment_id) is not None
    assert sum(
        event["event_type"] == "audit_completed"
        for event in repository.get_audit_events(retried.submission_id)
    ) == 1
    assert len(repository.get_processing_attempts(retried.submission_id)) == 2
