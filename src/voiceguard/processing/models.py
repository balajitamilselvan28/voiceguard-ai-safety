"""Typed processing outcomes and persisted assessment provenance."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, model_validator

from voiceguard.aggregation.models import (
    AssessmentStatus,
    ConversationAssessment,
    SeverityCount,
    VerificationStatusCount,
)
from voiceguard.policies.models import Severity
from voiceguard.review.models import ReviewTask
from voiceguard.storage.models import AuditRecord, SubmissionRecord

_SHA256 = r"^[0-9a-f]{64}$"


class ProcessingStatus(StrEnum):
    PROCESSING = "processing"
    COMPLETED = "completed"
    PROCESSING_ERROR = "processing_error"
    RETRYABLE_FAILED = "retryable_failed"
    TERMINAL_FAILED = "terminal_failed"


class ProcessingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ProcessingAssessmentRecord(ProcessingModel):
    processing_assessment_id: Annotated[
        StrictStr,
        Field(pattern=r"^processing_assessment_[0-9a-f]{32}$"),
    ]
    submission_id: StrictStr
    attempt_id: StrictStr
    assessment_id: Annotated[StrictStr, Field(pattern=r"^assessment_[0-9a-f]{32}$")]
    assessment_status: AssessmentStatus
    assessment: ConversationAssessment
    transcript_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    policy_set_version: StrictStr
    policy_set_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    detector_version: StrictStr
    detector_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    processing_version: StrictStr
    created_at: StrictStr

    @model_validator(mode="after")
    def validate_assessment_provenance(self) -> ProcessingAssessmentRecord:
        if (
            self.assessment_id != self.assessment.assessment_id
            or self.assessment_status is not self.assessment.status
            or self.transcript_sha256 != self.assessment.transcript_sha256
            or self.policy_set_version != self.assessment.policy_set_version
            or self.policy_set_sha256 != self.assessment.policy_set_sha256
        ):
            raise ValueError("persisted assessment provenance is inconsistent")
        return self


class ProcessingResult(ProcessingModel):
    submission_id: StrictStr
    assessment_id: Annotated[StrictStr, Field(pattern=r"^assessment_[0-9a-f]{32}$")] | None
    processing_status: ProcessingStatus
    assessment_classification: AssessmentStatus | None
    finding_count: Annotated[StrictInt, Field(ge=0)]
    counts_by_severity: tuple[SeverityCount, ...]
    counts_by_verification_status: tuple[VerificationStatusCount, ...]
    highest_applicable_severity: Severity | None
    human_review_required: StrictBool
    policy_set_version: StrictStr | None
    policy_set_sha256: Annotated[StrictStr, Field(pattern=_SHA256)] | None
    detector_version: StrictStr
    detector_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    processing_version: StrictStr
    duplicate: StrictBool
    error_code: StrictStr | None
    analysis_complete: StrictBool
    incomplete_components: tuple[StrictStr, ...]
    submission: SubmissionRecord
    assessment: ConversationAssessment | None
    review_task: ReviewTask | None

    @model_validator(mode="after")
    def validate_result_semantics(self) -> ProcessingResult:
        if self.assessment is None:
            if self.assessment_id is not None or self.assessment_classification not in {
                None,
                AssessmentStatus.PROCESSING_ERROR,
            }:
                raise ValueError("assessment metadata requires a persisted assessment")
            if self.finding_count != 0 or self.human_review_required:
                raise ValueError("missing assessments cannot report findings or require review")
            if self.analysis_complete:
                raise ValueError("results without an assessment cannot report complete analysis")
        else:
            if (
                self.assessment_id != self.assessment.assessment_id
                or self.assessment_classification is not self.assessment.status
                or self.finding_count != self.assessment.finding_count
                or self.policy_set_version != self.assessment.policy_set_version
                or self.policy_set_sha256 != self.assessment.policy_set_sha256
                or self.analysis_complete is not self.assessment.analysis_complete
                or self.incomplete_components != self.assessment.incomplete_components
            ):
                raise ValueError("processing result must match its assessment")
            if self.human_review_required != (
                self.assessment.status is AssessmentStatus.REVIEW_REQUIRED
            ):
                raise ValueError("review requirement must follow assessment status")
            if self.processing_status is ProcessingStatus.COMPLETED and (
                self.assessment.status is AssessmentStatus.PROCESSING_ERROR
            ):
                raise ValueError("processing_error assessments cannot be completed")
        return self

    def metadata(self) -> dict[str, object]:
        """Return the public response shape without transcript or reviewer data."""
        return {
            "submission_id": self.submission_id,
            "assessment_id": self.assessment_id,
            "processing_status": self.processing_status.value,
            "assessment_classification": (
                self.assessment_classification.value
                if self.assessment_classification is not None
                else None
            ),
            "finding_count": self.finding_count,
            "counts_by_severity": [
                item.model_dump(mode="json") for item in self.counts_by_severity
            ],
            "counts_by_verification_status": [
                item.model_dump(mode="json")
                for item in self.counts_by_verification_status
            ],
            "highest_applicable_severity": (
                self.highest_applicable_severity.value
                if self.highest_applicable_severity is not None
                else None
            ),
            "human_review_required": self.human_review_required,
            "policy_set_version": self.policy_set_version,
            "policy_set_sha256": self.policy_set_sha256,
            "detector_version": self.detector_version,
            "detector_sha256": self.detector_sha256,
            "processing_version": self.processing_version,
            "duplicate": self.duplicate,
            "error_code": self.error_code,
            "analysis_complete": self.analysis_complete,
            "incomplete_components": list(self.incomplete_components),
        }


@dataclass(frozen=True)
class ProcessingCompletion:
    audit: AuditRecord
    assessment_record: ProcessingAssessmentRecord
    review_task: ReviewTask | None
