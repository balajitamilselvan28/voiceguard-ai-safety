"""Structured detector findings and detector-only execution results."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from voiceguard.domain.hashing import evidence_sha256
from voiceguard.domain.transcript import SpeakerRole
from voiceguard.policies.models import PiiType, PolicyCategory, Severity


class VerificationStatus(StrEnum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    CONTRADICTED = "contradicted"


class ApplicabilityStatus(StrEnum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    REQUIRES_CONTEXT = "requires_context"
    UNKNOWN = "unknown"


class DataSubject(StrEnum):
    CUSTOMER = "customer"
    OTHER_PERSON = "other_person"
    AGENT = "agent"
    UNKNOWN = "unknown"


class DetectorModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Finding(DetectorModel):
    """One deterministic rule or recognizer match tied to normalized transcript evidence."""

    finding_id: Annotated[StrictStr, Field(pattern=r"^finding_[0-9a-f]{32}$")]
    conversation_id: StrictStr
    turn_id: StrictStr
    turn_index: Annotated[StrictInt, Field(ge=0)]
    speaker_role: SpeakerRole
    policy_id: StrictStr
    policy_version: StrictStr
    policy_set_version: StrictStr
    policy_set_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    transcript_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    category: PolicyCategory
    severity: Severity
    detector_type: Literal[
        "deterministic_policy",
        "privacy_recognizer",
        "contextual_model",
    ]
    detection_basis: Literal[
        "deterministic_rule_match",
        "context_dependent_rule_match",
        "contextual_model_prediction",
    ]
    rule_identifier: StrictStr
    evidence_start: Annotated[StrictInt, Field(ge=0)]
    evidence_end: Annotated[StrictInt, Field(gt=0)]
    evidence_text: StrictStr | None = None
    protected_evidence_reference: StrictStr | None = None
    evidence_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    applicability_status: ApplicabilityStatus
    detection_explanation: StrictStr
    pii_type: PiiType | None = None
    data_subject: DataSubject | None = None
    repeats_customer_pii: StrictBool | None = None
    model_raw_score: Annotated[StrictFloat, Field(allow_inf_nan=False)] | None = None
    model_predicted_class: Literal[
        "financial_misrepresentation",
        "coercive_manipulative_behavior",
        "mandatory_disclosure",
        "unsafe_financial_guidance",
    ] | None = None
    model_version: StrictStr | None = None
    model_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    policy_violation_established: StrictBool = False

    @model_validator(mode="after")
    def validate_evidence_representation(self) -> Finding:
        if self.evidence_end <= self.evidence_start:
            raise ValueError("evidence_end must be greater than evidence_start")
        if (self.evidence_text is None) == (self.protected_evidence_reference is None):
            raise ValueError("provide exactly one of evidence_text or protected_evidence_reference")
        if self.evidence_text is not None:
            if len(self.evidence_text) != self.evidence_end - self.evidence_start:
                raise ValueError("evidence text length must match its character offsets")
            digest = evidence_sha256(self.evidence_text)
            if digest != self.evidence_sha256:
                raise ValueError("evidence hash does not match the evidence text")
        if self.category is PolicyCategory.PRIVACY and self.pii_type is None:
            raise ValueError("privacy findings must identify a recognized PII category")
        if self.category is not PolicyCategory.PRIVACY and self.pii_type is not None:
            raise ValueError("non-privacy findings cannot contain a PII category")
        if self.detector_type == "contextual_model":
            if (
                self.detection_basis != "contextual_model_prediction"
                or self.model_raw_score is None
                or self.model_predicted_class is None
                or self.model_version is None
                or self.model_sha256 is None
            ):
                raise ValueError("contextual findings require model provenance and raw score")
            if self.model_predicted_class != self.category.value:
                raise ValueError("contextual model class must match the policy category")
        elif (
            self.detection_basis == "contextual_model_prediction"
            or self.model_raw_score is not None
            or self.model_predicted_class is not None
            or self.model_version is not None
            or self.model_sha256 is not None
        ):
            raise ValueError("non-contextual findings cannot contain model metadata")
        return self


class DetectorExecutionMetadata(DetectorModel):
    """Stable metadata about which deterministic components ran."""

    detectors_run: tuple[StrictStr, ...]
    active_policy_count: Annotated[StrictInt, Field(ge=0)]
    active_pii_recognizer_count: Annotated[StrictInt, Field(ge=0)]
    transcript_turn_count: Annotated[StrictInt, Field(ge=1)]


class DetectionResult(DetectorModel):
    """Finding-only result; deliberately contains no conversation risk classification."""

    conversation_id: StrictStr
    policy_set_version: StrictStr
    policy_set_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    transcript_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    finding_count: Annotated[StrictInt, Field(ge=0)]
    findings: tuple[Finding, ...]
    execution_metadata: DetectorExecutionMetadata
    warnings: tuple[StrictStr, ...]
    processing_status: Literal["detectors_completed", "detectors_completed_with_warnings"]

    @model_validator(mode="after")
    def validate_finding_count_and_provenance(self) -> DetectionResult:
        if self.finding_count != len(self.findings):
            raise ValueError("finding_count must equal the number of findings")
        if any(
            finding.conversation_id != self.conversation_id
            or finding.policy_set_version != self.policy_set_version
            or finding.policy_set_sha256 != self.policy_set_sha256
            or finding.transcript_sha256 != self.transcript_sha256
            for finding in self.findings
        ):
            raise ValueError("finding provenance must match the detector result")
        return self
