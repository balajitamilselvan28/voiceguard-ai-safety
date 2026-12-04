"""Lease-aware end-to-end transcript safety processing."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from typing import Protocol, TypeVar

from voiceguard.aggregation.models import AssessmentStatus
from voiceguard.aggregation.service import ConversationAssessmentService
from voiceguard.contextual.models import (
    CONTEXTUAL_MODEL_SHA256,
    CONTEXTUAL_MODEL_VERSION,
    ContextualDetectionOutput,
)
from voiceguard.contextual.service import ContextualModelUnavailable, ContextualSafetyDetector
from voiceguard.detectors.models import DetectionResult
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.observability.logging import log_event
from voiceguard.policies.registry import PolicyRegistry, PolicyRegistryError
from voiceguard.processing.models import (
    ProcessingAssessmentRecord,
    ProcessingResult,
    ProcessingStatus,
)
from voiceguard.review.models import ReviewTask
from voiceguard.storage.models import (
    DatabaseBusyError,
    InvalidStateTransition,
    LeaseAcquisition,
    SubmissionRecord,
    SubmissionState,
)
from voiceguard.storage.repository import SQLiteRepository
from voiceguard.verification.service import EvidenceVerificationService

PROCESSING_VERSION = "transcript-safety-processing-v2"
DETECTOR_VERSION = "deterministic-policy-privacy-v1"
DETECTOR_SHA256 = hashlib.sha256(
    b"voiceguard:deterministic-policy-privacy:v1"
).hexdigest()

T = TypeVar("T")


class PolicySetUnavailable(RuntimeError):
    """Raised when the configured, versioned policy set cannot be loaded."""


class TranscriptPayloadUnavailable(RuntimeError):
    """Raised when a stored transcript has expired or is otherwise unavailable."""


class DeterministicDetector(Protocol):
    """Structural detector interface for the orchestrator and test doubles."""

    def detect(self, ingestion: TranscriptIngestionResult) -> DetectionResult:
        """Return deterministic detector findings for normalized input."""


class SafetyProcessingService:
    """Coordinate deterministic detection through persisted assessment and review."""

    def __init__(
        self,
        repository: SQLiteRepository,
        *,
        registry: PolicyRegistry | None = None,
        detector: DeterministicDetector | None = None,
        contextual_detector: ContextualSafetyDetector | None = None,
        verifier: EvidenceVerificationService | None = None,
        aggregator: ConversationAssessmentService | None = None,
        lease_owner: str | None = None,
    ) -> None:
        self.repository = repository
        self._registry = registry
        self._detector = detector
        self._contextual_detector = contextual_detector
        self._verifier = verifier
        self._aggregator = aggregator
        self._lease_owner = lease_owner or f"api-{uuid.uuid4().hex}"
        self._detector_version = f"{DETECTOR_VERSION}+{CONTEXTUAL_MODEL_VERSION}"
        self._detector_sha256 = hashlib.sha256(
            f"{DETECTOR_SHA256}:{CONTEXTUAL_MODEL_SHA256}".encode("ascii")
        ).hexdigest()

    def _components(
        self,
    ) -> tuple[
        PolicyRegistry,
        DeterministicDetector,
        EvidenceVerificationService,
        ConversationAssessmentService,
    ]:
        if self._registry is None:
            try:
                self._registry = PolicyRegistry.load()
            except PolicyRegistryError as error:
                raise PolicySetUnavailable("configured policy set is unavailable") from error
        if self._detector is None:
            self._detector = DeterministicDetectionService(self._registry)
        if self._verifier is None:
            self._verifier = EvidenceVerificationService()
        if self._aggregator is None:
            self._aggregator = ConversationAssessmentService(self._registry)
        return (
            self._registry,
            self._detector,
            self._verifier,
            self._aggregator,
        )

    def process(
        self,
        ingestion: TranscriptIngestionResult,
        *,
        idempotency_key: str | None = None,
    ) -> ProcessingResult:
        """Create/find the versioned submission and process it under a lease."""
        registry, detector, verifier, aggregator = self._components()
        creation = self.repository.create_or_get_submission(
            ingestion,
            policy_version_id=registry.policy_set_version,
            policy_version_hash=registry.sha256,
            model_version_id=self._detector_version,
            model_version_hash=self._detector_sha256,
            processing_schema_version=PROCESSING_VERSION,
            idempotency_key=idempotency_key,
        )
        submission = creation.submission
        if submission.state is SubmissionState.COMPLETED:
            return self._completed_result(
                submission,
                duplicate=True,
                registry=registry,
            )

        lease = self._acquire_or_retry(submission)
        if not lease.acquired or lease.attempt is None:
            if lease.submission.state is SubmissionState.COMPLETED:
                return self._completed_result(
                    lease.submission,
                    duplicate=True,
                    registry=registry,
                )
            return self._state_result(
                lease.submission,
                duplicate=creation.duplicate,
                registry=registry,
            )

        submission = lease.submission
        attempt = lease.attempt

        stage_result = self._run_stage(
            lambda: self._load_canonical_transcript(submission),
            stage="transcript_load",
            failure_category="transcript_load_failed",
            submission=submission,
            attempt_id=attempt.attempt_id,
            registry=registry,
            duplicate=creation.duplicate,
        )
        if isinstance(stage_result, ProcessingResult):
            return stage_result
        normalized_ingestion = stage_result

        stage_result = self._run_stage(
            lambda: detector.detect(normalized_ingestion),
            stage="deterministic_detection",
            failure_category="detector_failed",
            submission=submission,
            attempt_id=attempt.attempt_id,
            registry=registry,
            duplicate=creation.duplicate,
        )
        if isinstance(stage_result, ProcessingResult):
            return stage_result
        detection = stage_result

        try:
            contextual_detector = self._contextual_detector or ContextualSafetyDetector(registry)
            if (
                contextual_detector.model_version != CONTEXTUAL_MODEL_VERSION
                or contextual_detector.model_sha256 != CONTEXTUAL_MODEL_SHA256
            ):
                raise ContextualModelUnavailable(
                    "contextual model does not match the pinned model identity"
                )
        except Exception as error:
            return self._persist_contextual_failure(
                detection,
                normalized_ingestion,
                verifier,
                aggregator,
                submission=submission,
                attempt_id=attempt.attempt_id,
                registry=registry,
                duplicate=creation.duplicate,
                failure_category="contextual_model_unavailable",
                error=error,
            )
        try:
            contextual_detection = contextual_detector.detect(normalized_ingestion)
            if (
                not isinstance(contextual_detection, ContextualDetectionOutput)
                or contextual_detection.model_version != CONTEXTUAL_MODEL_VERSION
                or contextual_detection.model_sha256 != CONTEXTUAL_MODEL_SHA256
                or contextual_detection.conversation_id
                != normalized_ingestion.normalized_transcript.conversation_id
                or contextual_detection.transcript_sha256
                != normalized_ingestion.normalized_text_sha256
            ):
                raise TypeError("contextual detector returned an invalid result")
        except Exception as error:
            return self._persist_contextual_failure(
                detection,
                normalized_ingestion,
                verifier,
                aggregator,
                submission=submission,
                attempt_id=attempt.attempt_id,
                registry=registry,
                duplicate=creation.duplicate,
                failure_category="contextual_inference_failed",
                error=error,
            )

        detection_results = (detection, contextual_detection.detection_result)

        stage_result = self._run_stage(
            lambda: tuple(
                verifier.verify(
                    finding,
                    normalized_ingestion,
                    registry,
                    contextual_detector=contextual_detector,
                )
                for result in detection_results
                for finding in result.findings
            ),
            stage="evidence_verification",
            failure_category="verification_failed",
            submission=submission,
            attempt_id=attempt.attempt_id,
            registry=registry,
            duplicate=creation.duplicate,
        )
        if isinstance(stage_result, ProcessingResult):
            return stage_result
        verification_results = stage_result

        stage_result = self._run_stage(
            lambda: aggregator.assess(detection_results, verification_results),
            stage="conversation_assessment",
            failure_category="aggregation_failed",
            submission=submission,
            attempt_id=attempt.attempt_id,
            registry=registry,
            duplicate=creation.duplicate,
        )
        if isinstance(stage_result, ProcessingResult):
            return stage_result
        assessment = stage_result

        if assessment.status is AssessmentStatus.PROCESSING_ERROR:
            try:
                record, failed_submission = self.repository.fail_processing_with_assessment(
                    submission.submission_id,
                    attempt.attempt_id,
                    assessment=assessment,
                    policy_set_version=registry.policy_set_version,
                    policy_set_sha256=registry.sha256,
                    detector_version=self._detector_version,
                    detector_sha256=self._detector_sha256,
                    processing_version=PROCESSING_VERSION,
                    failure_category="assessment_processing_error",
                )
            except InvalidStateTransition:
                return self._lease_lost_result(
                    submission.submission_id,
                    registry,
                    creation.duplicate,
                )
            return self._assessment_result(
                failed_submission,
                record,
                processing_status=ProcessingStatus.PROCESSING_ERROR,
                duplicate=creation.duplicate,
                error_code="assessment_processing_error",
                registry=registry,
                review_task=None,
            )

        self._contextual_detector = contextual_detector
        try:
            completion = self.repository.complete_processing(
                submission.submission_id,
                attempt.attempt_id,
                assessment=assessment,
                policy_set_version=registry.policy_set_version,
                policy_set_sha256=registry.sha256,
                detector_version=self._detector_version,
                detector_sha256=self._detector_sha256,
                processing_version=PROCESSING_VERSION,
                verification_summary=self._verification_summary(verification_results),
            )
        except InvalidStateTransition:
            return self._lease_lost_result(submission.submission_id, registry, creation.duplicate)
        except DatabaseBusyError:
            raise
        except Exception:
            result = self._record_stage_failure(
                submission,
                attempt.attempt_id,
                stage="result_persistence",
                failure_category="persistence_failed",
                registry=registry,
                duplicate=creation.duplicate,
            )
            return result
        completed_submission = self.repository.get_submission(submission.submission_id)
        if completed_submission is None:
            raise RuntimeError("completed submission disappeared after persistence")
        return self._assessment_result(
            completed_submission,
            completion.assessment_record,
            processing_status=ProcessingStatus.COMPLETED,
            duplicate=creation.duplicate,
            error_code=None,
            registry=registry,
            review_task=completion.review_task,
        )

    def _persist_contextual_failure(
        self,
        detection: DetectionResult,
        ingestion: TranscriptIngestionResult,
        verifier: EvidenceVerificationService,
        aggregator: ConversationAssessmentService,
        *,
        submission: SubmissionRecord,
        attempt_id: str,
        registry: PolicyRegistry,
        duplicate: bool,
        failure_category: str,
        error: Exception,
    ) -> ProcessingResult:
        log_event(
            "processing_stage_failed",
            submission_id=submission.submission_id,
            processing_stage="contextual_detection",
            failure_category=failure_category,
            error_type=type(error).__name__,
        )
        try:
            self.repository.renew_processing_lease(
                submission.submission_id,
                attempt_id,
                lease_owner=self._lease_owner,
            )
        except InvalidStateTransition:
            return self._lease_lost_result(submission.submission_id, registry, duplicate)

        verification_result = self._run_stage(
            lambda: tuple(
                verifier.verify(finding, ingestion, registry)
                for finding in detection.findings
            ),
            stage="evidence_verification",
            failure_category="verification_failed",
            submission=submission,
            attempt_id=attempt_id,
            registry=registry,
            duplicate=duplicate,
        )
        if isinstance(verification_result, ProcessingResult):
            return verification_result

        assessment_result = self._run_stage(
            lambda: aggregator.assess(
                (detection,),
                verification_result,
                incomplete_components=("contextual_model",),
            ),
            stage="conversation_assessment",
            failure_category="aggregation_failed",
            submission=submission,
            attempt_id=attempt_id,
            registry=registry,
            duplicate=duplicate,
        )
        if isinstance(assessment_result, ProcessingResult):
            return assessment_result
        if assessment_result.status is not AssessmentStatus.PROCESSING_ERROR:
            raise RuntimeError("incomplete contextual processing must produce a processing error")

        record, failed_submission = self.repository.fail_processing_with_assessment(
            submission.submission_id,
            attempt_id,
            assessment=assessment_result,
            policy_set_version=registry.policy_set_version,
            policy_set_sha256=registry.sha256,
            detector_version=self._detector_version,
            detector_sha256=self._detector_sha256,
            processing_version=PROCESSING_VERSION,
            failure_category=failure_category,
        )
        processing_status = (
            ProcessingStatus.TERMINAL_FAILED
            if failed_submission.state is SubmissionState.TERMINAL_FAILED
            else ProcessingStatus.RETRYABLE_FAILED
        )
        return self._assessment_result(
            failed_submission,
            record,
            processing_status=processing_status,
            duplicate=duplicate,
            error_code=failure_category,
            registry=registry,
            review_task=None,
        )

    def _acquire_or_retry(self, submission: SubmissionRecord) -> LeaseAcquisition:
        if submission.state in {
            SubmissionState.RETRYABLE_FAILED,
            SubmissionState.LEASE_EXPIRED,
            SubmissionState.ORPHANED,
        }:
            return self.repository.retry_submission(
                submission.submission_id,
                lease_owner=self._lease_owner,
            )
        return self.repository.acquire_processing_lease(
            submission.submission_id,
            lease_owner=self._lease_owner,
        )

    def _load_canonical_transcript(
        self,
        submission: SubmissionRecord,
    ) -> TranscriptIngestionResult:
        payload_json = self.repository.get_sensitive_payload(submission.submission_id)
        if payload_json is None:
            raise TranscriptPayloadUnavailable(
                "stored transcript payload is unavailable or expired"
            )
        payload = json.loads(payload_json)
        ingestion = ingest_transcript(payload)
        if (
            ingestion.validated_transcript.conversation_id != submission.conversation_id
            or ingestion.source_sha256 != submission.source_sha256
            or ingestion.normalized_text_sha256 != submission.normalized_text_sha256
        ):
            raise ValueError("stored transcript provenance does not match submission metadata")
        return ingestion

    def _run_stage(
        self,
        operation: Callable[[], T],
        *,
        stage: str,
        failure_category: str,
        submission: SubmissionRecord,
        attempt_id: str,
        registry: PolicyRegistry,
        duplicate: bool,
    ) -> T | ProcessingResult:
        try:
            result = operation()
        except TranscriptPayloadUnavailable:
            return self._record_stage_failure(
                submission,
                attempt_id,
                stage=stage,
                failure_category="transcript_payload_unavailable",
                registry=registry,
                duplicate=duplicate,
            )
        except Exception:
            return self._record_stage_failure(
                submission,
                attempt_id,
                stage=stage,
                failure_category=failure_category,
                registry=registry,
                duplicate=duplicate,
            )
        try:
            self.repository.renew_processing_lease(
                submission.submission_id,
                attempt_id,
                lease_owner=self._lease_owner,
            )
        except InvalidStateTransition:
            return self._lease_lost_result(submission.submission_id, registry, duplicate)
        return result

    def _record_stage_failure(
        self,
        submission: SubmissionRecord,
        attempt_id: str,
        *,
        stage: str,
        failure_category: str,
        registry: PolicyRegistry,
        duplicate: bool,
    ) -> ProcessingResult:
        log_event(
            "processing_stage_failed",
            submission_id=submission.submission_id,
            processing_stage=stage,
            failure_category=failure_category,
        )
        try:
            failed_submission = self.repository.mark_retryable_failure(
                submission.submission_id,
                attempt_id,
                failure_category=failure_category,
            )
        except InvalidStateTransition:
            return self._lease_lost_result(submission.submission_id, registry, duplicate)
        status = (
            ProcessingStatus.TERMINAL_FAILED
            if failed_submission.state is SubmissionState.TERMINAL_FAILED
            else ProcessingStatus.PROCESSING_ERROR
        )
        return self._empty_result(
            failed_submission,
            processing_status=status,
            duplicate=duplicate,
            registry=registry,
            error_code=failure_category,
            assessment_classification=AssessmentStatus.PROCESSING_ERROR,
        )

    def _lease_lost_result(
        self,
        submission_id: str,
        registry: PolicyRegistry,
        duplicate: bool,
    ) -> ProcessingResult:
        lease = self.repository.acquire_processing_lease(
            submission_id,
            lease_owner=self._lease_owner,
        )
        return self._state_result(
            lease.submission,
            duplicate=duplicate,
            registry=registry,
            error_code="processing_lease_lost",
        )

    def _completed_result(
        self,
        submission: SubmissionRecord,
        *,
        duplicate: bool,
        registry: PolicyRegistry,
    ) -> ProcessingResult:
        record = self.repository.get_processing_assessment_for_submission(
            submission.submission_id
        )
        if record is None:
            return self._empty_result(
                submission,
                processing_status=ProcessingStatus.PROCESSING_ERROR,
                duplicate=duplicate,
                registry=registry,
                error_code="persisted_assessment_unavailable",
                assessment_classification=AssessmentStatus.PROCESSING_ERROR,
            )
        review_task = None
        if record.assessment_status is AssessmentStatus.REVIEW_REQUIRED:
            review_task = self.repository.get_review_task_for_assessment(record.assessment_id)
        return self._assessment_result(
            submission,
            record,
            processing_status=ProcessingStatus.COMPLETED,
            duplicate=duplicate,
            error_code=None,
            registry=registry,
            review_task=review_task,
        )

    def _state_result(
        self,
        submission: SubmissionRecord,
        *,
        duplicate: bool,
        registry: PolicyRegistry,
        error_code: str | None = None,
    ) -> ProcessingResult:
        if submission.state is SubmissionState.PROCESSING:
            status = ProcessingStatus.PROCESSING
        elif submission.state is SubmissionState.COMPLETED:
            return self._completed_result(
                submission,
                duplicate=duplicate,
                registry=registry,
            )
        elif submission.state is SubmissionState.TERMINAL_FAILED:
            status = ProcessingStatus.TERMINAL_FAILED
        elif submission.state is SubmissionState.RECEIVED:
            status = ProcessingStatus.PROCESSING
        else:
            status = ProcessingStatus.RETRYABLE_FAILED
        record = self.repository.get_processing_assessment_for_submission(
            submission.submission_id
        )
        attempts = self.repository.get_processing_attempts(submission.submission_id)
        if (
            submission.state is not SubmissionState.PROCESSING
            and attempts
            and record is not None
            and record.attempt_id == attempts[-1].attempt_id
            and record.assessment_status is AssessmentStatus.PROCESSING_ERROR
        ):
            return self._assessment_result(
                submission,
                record,
                processing_status=ProcessingStatus.PROCESSING_ERROR,
                duplicate=duplicate,
                error_code=error_code or "assessment_processing_error",
                registry=registry,
                review_task=None,
            )
        return self._empty_result(
            submission,
            processing_status=status,
            duplicate=duplicate,
            registry=registry,
            error_code=error_code or submission.failure_category,
            assessment_classification=(
                AssessmentStatus.PROCESSING_ERROR
                if status in {
                    ProcessingStatus.RETRYABLE_FAILED,
                    ProcessingStatus.TERMINAL_FAILED,
                }
                else None
            ),
        )

    def _assessment_result(
        self,
        submission: SubmissionRecord,
        record: ProcessingAssessmentRecord,
        *,
        processing_status: ProcessingStatus,
        duplicate: bool,
        error_code: str | None,
        registry: PolicyRegistry,
        review_task: ReviewTask | None,
    ) -> ProcessingResult:
        assessment = record.assessment
        return ProcessingResult(
            submission_id=submission.submission_id,
            assessment_id=assessment.assessment_id,
            processing_status=processing_status,
            assessment_classification=assessment.status,
            finding_count=assessment.finding_count,
            counts_by_severity=assessment.severity_counts,
            counts_by_verification_status=assessment.verification_status_counts,
            highest_applicable_severity=assessment.highest_applicable_severity,
            human_review_required=assessment.status is AssessmentStatus.REVIEW_REQUIRED,
            policy_set_version=registry.policy_set_version,
            policy_set_sha256=registry.sha256,
            detector_version=record.detector_version,
            detector_sha256=record.detector_sha256,
            processing_version=record.processing_version,
            duplicate=duplicate,
            error_code=error_code,
            analysis_complete=assessment.analysis_complete,
            incomplete_components=assessment.incomplete_components,
            submission=submission,
            assessment=assessment,
            review_task=review_task,
        )

    def _empty_result(
        self,
        submission: SubmissionRecord,
        *,
        processing_status: ProcessingStatus,
        duplicate: bool,
        registry: PolicyRegistry,
        error_code: str | None,
        assessment_classification: AssessmentStatus | None,
    ) -> ProcessingResult:
        from voiceguard.aggregation.models import SeverityCount, VerificationStatusCount
        from voiceguard.detectors.models import VerificationStatus
        from voiceguard.policies.models import Severity

        return ProcessingResult(
            submission_id=submission.submission_id,
            assessment_id=None,
            processing_status=processing_status,
            assessment_classification=assessment_classification,
            finding_count=0,
            counts_by_severity=tuple(
                SeverityCount(
                    severity=severity,
                    unique_finding_count=0,
                    source_finding_count=0,
                )
                for severity in Severity
            ),
            counts_by_verification_status=tuple(
                VerificationStatusCount(
                    status=status,
                    unique_finding_count=0,
                    source_finding_count=0,
                )
                for status in VerificationStatus
            ),
            highest_applicable_severity=None,
            human_review_required=False,
            policy_set_version=registry.policy_set_version,
            policy_set_sha256=registry.sha256,
            detector_version=self._detector_version,
            detector_sha256=self._detector_sha256,
            processing_version=PROCESSING_VERSION,
            duplicate=duplicate,
            error_code=error_code,
            analysis_complete=False,
            incomplete_components=(),
            submission=submission,
            assessment=None,
            review_task=None,
        )

    @staticmethod
    def _verification_summary(
        verification_results: tuple[object, ...],
    ) -> dict[str, object]:
        from voiceguard.detectors.models import VerificationStatus
        from voiceguard.verification.models import EvidenceVerificationResult

        counts = {status.value: 0 for status in VerificationStatus}
        for result in verification_results:
            if isinstance(result, EvidenceVerificationResult):
                counts[result.outcome.value] += 1
        return {
            "scope": "structural_evidence_only",
            "policy_violation_established": False,
            "finding_verification_counts": counts,
        }
