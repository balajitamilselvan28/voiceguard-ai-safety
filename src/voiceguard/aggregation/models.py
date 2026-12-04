"""Typed conversation assessments built from detector and evidence-verification results."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from voiceguard.detectors.models import (
    ApplicabilityStatus,
    DetectorModel,
    VerificationStatus,
)
from voiceguard.domain.transcript import SpeakerRole
from voiceguard.policies.models import PolicyCategory, Severity


class AssessmentStatus(StrEnum):
    REVIEW_REQUIRED = "review_required"
    NO_FINDINGS_DETECTED = "no_findings_detected"
    PROCESSING_ERROR = "processing_error"


class ReviewPriority(StrEnum):
    NONE = "none"
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class PolicyReferenceStatus(StrEnum):
    MATCHED = "matched"
    POLICY_SET_MISMATCH = "policy_set_mismatch"
    UNKNOWN_POLICY = "unknown_policy"
    VERSION_MISMATCH = "version_mismatch"
    INACTIVE_POLICY = "inactive_policy"
    METADATA_MISMATCH = "metadata_mismatch"
    SPEAKER_INAPPLICABLE = "speaker_inapplicable"


class AssessmentProvenance(DetectorModel):
    """Provenance for one detector execution; never contains transcript content."""

    conversation_id: StrictStr | None
    transcript_sha256: StrictStr | None
    policy_set_version: StrictStr | None
    policy_set_sha256: StrictStr | None
    detection_status: StrictStr | None
    source_result_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    source_finding_count: Annotated[StrictInt, Field(ge=0)]


class AssessmentFindingReference(DetectorModel):
    """Safe metadata pointer to one source finding."""

    finding_id: StrictStr
    source_result_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    conversation_id: StrictStr
    transcript_sha256: StrictStr
    policy_set_version: StrictStr
    policy_set_sha256: StrictStr
    turn_id: StrictStr
    turn_index: StrictInt
    speaker_role: SpeakerRole
    policy_id: StrictStr
    policy_version: StrictStr
    detector_type: Literal["deterministic_policy", "privacy_recognizer", "contextual_model"]
    rule_identifier: StrictStr
    model_raw_score: Annotated[StrictFloat, Field(allow_inf_nan=False)] | None = None
    model_predicted_class: StrictStr | None = None
    model_version: StrictStr | None = None
    model_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    evidence_start: StrictInt
    evidence_end: StrictInt
    evidence_sha256: StrictStr
    reported_category: PolicyCategory
    reported_severity: Severity
    policy_category: PolicyCategory | None
    policy_severity: Severity | None
    policy_reference_status: PolicyReferenceStatus
    applicability_status: ApplicabilityStatus
    finding_verification_status: VerificationStatus
    structural_verification_status: VerificationStatus
    verification_reason_codes: tuple[StrictStr, ...]
    source_claimed_policy_violation: StrictBool
    deduplication_key: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]


class AssessmentFindingGroup(DetectorModel):
    """One exact-policy/evidence unit after deterministic duplicate coalescing."""

    deduplication_key: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    source_finding_ids: tuple[StrictStr, ...]
    source_occurrence_count: Annotated[StrictInt, Field(ge=1)]
    policy_id: StrictStr
    policy_version: StrictStr
    transcript_sha256: StrictStr
    policy_set_version: StrictStr
    policy_set_sha256: StrictStr
    turn_id: StrictStr
    category: PolicyCategory | None
    severity: Severity | None
    structural_verification_status: VerificationStatus
    affected_turn_count: Annotated[StrictInt, Field(ge=1)]


class RepeatedPolicyBehavior(DetectorModel):
    """One policy/version with findings on multiple distinct turns."""

    policy_id: StrictStr
    policy_version: StrictStr
    transcript_sha256: StrictStr
    policy_set_version: StrictStr
    policy_set_sha256: StrictStr
    category: PolicyCategory
    severity: Severity
    affected_turn_ids: tuple[StrictStr, ...]
    unique_finding_count: Annotated[StrictInt, Field(ge=1)]


class CategoryCount(DetectorModel):
    category: PolicyCategory | None
    unique_finding_count: Annotated[StrictInt, Field(ge=0)]
    source_finding_count: Annotated[StrictInt, Field(ge=0)]


class SeverityCount(DetectorModel):
    severity: Severity | None
    unique_finding_count: Annotated[StrictInt, Field(ge=0)]
    source_finding_count: Annotated[StrictInt, Field(ge=0)]


class VerificationStatusCount(DetectorModel):
    status: VerificationStatus
    unique_finding_count: Annotated[StrictInt, Field(ge=0)]
    source_finding_count: Annotated[StrictInt, Field(ge=0)]


class ConversationAssessment(DetectorModel):
    """Deterministic prioritization output; it never confirms a policy violation."""

    assessment_id: Annotated[StrictStr, Field(pattern=r"^assessment_[0-9a-f]{32}$")]
    conversation_id: StrictStr | None
    transcript_sha256: StrictStr | None
    policy_set_version: StrictStr | None
    policy_set_sha256: StrictStr | None
    assessment_policy_set_version: StrictStr
    assessment_policy_set_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    assessment_engine_version: StrictStr
    source_result_count: Annotated[StrictInt, Field(ge=0)]
    malformed_source_result_count: Annotated[StrictInt, Field(ge=0)]
    malformed_verification_result_count: Annotated[StrictInt, Field(ge=0)]
    unmatched_verification_result_ids: tuple[StrictStr, ...]
    source_finding_count: Annotated[StrictInt, Field(ge=0)]
    malformed_finding_count: Annotated[StrictInt, Field(ge=0)]
    finding_count: Annotated[StrictInt, Field(ge=0)]
    duplicate_finding_count: Annotated[StrictInt, Field(ge=0)]
    source_provenance: tuple[AssessmentProvenance, ...]
    finding_references: tuple[AssessmentFindingReference, ...]
    finding_groups: tuple[AssessmentFindingGroup, ...]
    repeated_behaviors: tuple[RepeatedPolicyBehavior, ...]
    category_counts: tuple[CategoryCount, ...]
    severity_counts: tuple[SeverityCount, ...]
    verification_status_counts: tuple[VerificationStatusCount, ...]
    highest_applicable_severity: Severity | None
    status: AssessmentStatus
    review_priority: ReviewPriority
    reason_codes: tuple[StrictStr, ...]
    explanation: StrictStr
    analysis_complete: StrictBool = True
    incomplete_components: tuple[StrictStr, ...] = ()
    policy_violation_established: Literal[False] = False

    @model_validator(mode="after")
    def validate_counts_and_status(self) -> ConversationAssessment:
        if self.finding_count != len(self.finding_groups):
            raise ValueError("finding_count must equal the number of unique finding groups")
        if self.duplicate_finding_count != (
            self.source_finding_count
            - self.finding_count
            - self.malformed_finding_count
        ):
            raise ValueError("duplicate_finding_count does not reconcile with source counts")
        if sum(item.unique_finding_count for item in self.category_counts) != self.finding_count:
            raise ValueError("category counts must cover every unique finding")
        if sum(item.unique_finding_count for item in self.severity_counts) != self.finding_count:
            raise ValueError("severity counts must cover every unique finding")
        if (
            sum(item.unique_finding_count for item in self.verification_status_counts)
            != self.finding_count
        ):
            raise ValueError("verification counts must cover every unique finding")
        if self.status is AssessmentStatus.NO_FINDINGS_DETECTED:
            if (
                self.finding_count
                or self.source_finding_count
                or self.review_priority is not ReviewPriority.NONE
                or not self.analysis_complete
            ):
                raise ValueError(
                    "no_findings_detected requires complete analysis, empty findings, "
                    "and no priority"
                )
        if self.status is AssessmentStatus.REVIEW_REQUIRED and self.finding_count == 0:
            raise ValueError("review_required requires at least one unique finding")
        if self.analysis_complete and self.incomplete_components:
            raise ValueError("complete analysis cannot list incomplete components")
        if not self.analysis_complete and (
            not self.incomplete_components or self.status is not AssessmentStatus.PROCESSING_ERROR
        ):
            raise ValueError(
                "incomplete analysis requires an explicit processing_error assessment"
            )
        return self
