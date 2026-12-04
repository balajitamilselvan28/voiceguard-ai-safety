"""Typed, content-free outcomes from structural evidence verification."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StrictStr, model_validator

from voiceguard.detectors.models import DetectorModel, VerificationStatus


class VerificationCheckName(StrEnum):
    CONVERSATION = "conversation"
    TURN = "turn"
    OFFSETS = "offsets"
    EVIDENCE_REPRESENTATION = "evidence_representation"
    EVIDENCE_MATCH = "evidence_match"
    EVIDENCE_HASH = "evidence_hash"
    PROTECTED_REFERENCE = "protected_reference"
    POLICY_REFERENCE = "policy_reference"
    POLICY_APPLICABILITY = "policy_applicability"
    DETECTOR_COMPATIBILITY = "detector_compatibility"
    TRANSCRIPT_PROVENANCE = "transcript_provenance"
    POLICY_SET_PROVENANCE = "policy_set_provenance"
    CONFIGURED_SCOPE = "configured_scope"


class VerificationCheck(DetectorModel):
    """One deterministic check with no transcript excerpt or PII value."""

    name: VerificationCheckName
    status: VerificationStatus
    reason_code: Annotated[StrictStr, Field(pattern=r"^[a-z][a-z0-9_]{2,80}$")]


class EvidenceVerificationResult(DetectorModel):
    """A structural verification report, not a policy-violation decision."""

    finding_id: StrictStr | None
    conversation_id: StrictStr | None
    outcome: VerificationStatus
    checks: tuple[VerificationCheck, ...]
    verification_scope: Literal["structural_evidence_only"] = "structural_evidence_only"
    policy_violation_established: Literal[False] = False

    @model_validator(mode="after")
    def validate_outcome_and_unique_checks(self) -> EvidenceVerificationResult:
        names = [check.name for check in self.checks]
        if len(names) != len(set(names)):
            raise ValueError("verification check names must be unique")
        if any(check.status is VerificationStatus.CONTRADICTED for check in self.checks):
            expected = VerificationStatus.CONTRADICTED
        elif any(check.status is VerificationStatus.UNVERIFIED for check in self.checks):
            expected = VerificationStatus.UNVERIFIED
        else:
            expected = VerificationStatus.VERIFIED
        if self.outcome is not expected:
            raise ValueError("verification outcome must agree with its individual checks")
        return self
