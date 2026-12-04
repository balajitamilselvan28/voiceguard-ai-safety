"""Typed human-review tasks, decisions, and append-only event records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

from voiceguard.aggregation.models import (
    AssessmentStatus,
    ConversationAssessment,
    ReviewPriority,
)

_REVIEW_TASK_ID = r"^review_task_[0-9a-f]{32}$"
_REVIEW_DECISION_ID = r"^review_decision_[0-9a-f]{32}$"
_REVIEW_EVENT_ID = r"^review_event_[0-9a-f]{32}$"
_FINDING_ID = r"^finding_[0-9a-f]{32}$"
_SHA256 = r"^[0-9a-f]{64}$"


class ReviewTaskStatus(StrEnum):
    PENDING = "pending"
    CLAIMED = "claimed"
    COMPLETED = "completed"


class ReviewDecisionType(StrEnum):
    CONFIRMED_VIOLATION = "confirmed_violation"
    DISMISSED = "dismissed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ESCALATED = "escalated"


class ReviewEventType(StrEnum):
    TASK_CREATED = "task_created"
    TASK_CLAIMED = "task_claimed"
    CLAIM_RELEASED = "claim_released"
    CLAIM_EXPIRED = "claim_expired"
    DECISION_RECORDED = "decision_recorded"
    DECISION_CORRECTED = "decision_corrected"


class ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ReviewTask(ReviewModel):
    task_id: Annotated[StrictStr, Field(pattern=_REVIEW_TASK_ID)]
    assessment_id: StrictStr
    conversation_id: StrictStr
    transcript_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    policy_set_version: StrictStr
    policy_set_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    assessment_policy_set_version: StrictStr
    assessment_policy_set_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    assessment_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    priority: ReviewPriority
    status: ReviewTaskStatus
    assigned_reviewer: StrictStr | None
    claim_expires_at: StrictStr | None
    review_version: Annotated[StrictInt, Field(ge=1)]
    created_at: StrictStr
    updated_at: StrictStr
    completed_at: StrictStr | None
    current_decision_id: Annotated[StrictStr, Field(pattern=_REVIEW_DECISION_ID)] | None
    finding_ids: tuple[Annotated[StrictStr, Field(pattern=_FINDING_ID)], ...]
    assessment: ConversationAssessment

    @model_validator(mode="after")
    def validate_assessment_and_state(self) -> ReviewTask:
        if self.assessment.status is not AssessmentStatus.REVIEW_REQUIRED:
            raise ValueError("review tasks require a review_required assessment")
        if self.assessment.policy_violation_established:
            raise ValueError("automated assessments cannot establish policy violations")
        if self.assessment_id != self.assessment.assessment_id:
            raise ValueError("assessment ID does not match the stored assessment")
        if (
            self.conversation_id != self.assessment.conversation_id
            or self.transcript_sha256 != self.assessment.transcript_sha256
            or self.policy_set_version != self.assessment.policy_set_version
            or self.policy_set_sha256 != self.assessment.policy_set_sha256
            or self.assessment_policy_set_version
            != self.assessment.assessment_policy_set_version
            or self.assessment_policy_set_sha256
            != self.assessment.assessment_policy_set_sha256
            or self.priority is not self.assessment.review_priority
        ):
            raise ValueError("review task provenance must match its assessment")
        expected_finding_ids = {
            reference.finding_id for reference in self.assessment.finding_references
        }
        if not expected_finding_ids or set(self.finding_ids) != expected_finding_ids:
            raise ValueError("review task must retain all assessment finding IDs")
        if len(self.finding_ids) != len(set(self.finding_ids)):
            raise ValueError("review task finding IDs must be unique")

        if self.status is ReviewTaskStatus.PENDING:
            if (
                self.assigned_reviewer is not None
                or self.claim_expires_at is not None
                or self.completed_at is not None
                or self.current_decision_id is not None
            ):
                raise ValueError("pending tasks cannot have claim or completion metadata")
        elif self.status is ReviewTaskStatus.CLAIMED:
            if (
                not self.assigned_reviewer
                or self.claim_expires_at is None
                or self.completed_at is not None
                or self.current_decision_id is not None
            ):
                raise ValueError("claimed tasks require a reviewer and active claim")
        elif (
            not self.assigned_reviewer
            or self.claim_expires_at is not None
            or self.completed_at is None
            or self.current_decision_id is None
        ):
            raise ValueError("completed tasks require a decision and completion metadata")

        canonical_assessment = json.dumps(
            self.assessment.model_dump(mode="json"),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        expected_hash = hashlib.sha256(canonical_assessment).hexdigest()
        if expected_hash != self.assessment_sha256:
            raise ValueError("assessment snapshot hash does not match its content")
        return self


class ReviewDecision(ReviewModel):
    decision_id: Annotated[StrictStr, Field(pattern=_REVIEW_DECISION_ID)]
    task_id: Annotated[StrictStr, Field(pattern=_REVIEW_TASK_ID)]
    reviewer_identity: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    decision_type: ReviewDecisionType
    finding_ids: tuple[Annotated[StrictStr, Field(pattern=_FINDING_ID)], ...]
    rationale: Annotated[StrictStr, Field(min_length=1, max_length=4000)]
    created_at: StrictStr
    assessment_id: StrictStr
    transcript_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    policy_set_version: StrictStr
    policy_set_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    review_version: Annotated[StrictInt, Field(ge=2)]
    idempotency_key: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    request_sha256: Annotated[StrictStr, Field(pattern=_SHA256)]
    supersedes_decision_id: Annotated[StrictStr, Field(pattern=_REVIEW_DECISION_ID)] | None

    @model_validator(mode="after")
    def validate_reviewer_content(self) -> ReviewDecision:
        for field_name, value in (
            ("reviewer_identity", self.reviewer_identity),
            ("rationale", self.rationale),
            ("idempotency_key", self.idempotency_key),
        ):
            if not value.strip() or value != value.strip():
                raise ValueError(f"{field_name} must be non-empty without surrounding whitespace")
            if any(ord(character) < 32 or ord(character) == 127 for character in value):
                raise ValueError(f"{field_name} must not contain control characters")
        if not self.finding_ids or len(self.finding_ids) != len(set(self.finding_ids)):
            raise ValueError("a decision must reference one or more unique finding IDs")
        return self


class ReviewEvent(ReviewModel):
    event_id: Annotated[StrictStr, Field(pattern=_REVIEW_EVENT_ID)]
    task_id: Annotated[StrictStr, Field(pattern=_REVIEW_TASK_ID)]
    event_type: ReviewEventType
    reviewer_identity: StrictStr | None
    decision_id: Annotated[StrictStr, Field(pattern=_REVIEW_DECISION_ID)] | None
    previous_decision_id: Annotated[StrictStr, Field(pattern=_REVIEW_DECISION_ID)] | None
    review_version: Annotated[StrictInt, Field(ge=1)]
    created_at: StrictStr


@dataclass(frozen=True)
class ReviewTaskCreation:
    task: ReviewTask
    duplicate: bool


@dataclass(frozen=True)
class ReviewClaimResult:
    task: ReviewTask
    claimed: bool
    claim_expired: bool = False


@dataclass(frozen=True)
class ReviewDecisionResult:
    task: ReviewTask
    decision: ReviewDecision
    duplicate: bool


class ReviewTaskNotFound(LookupError):
    """Raised when a review task does not exist."""


class ReviewConflict(RuntimeError):
    """Raised when one assessment ID is presented with different assessment content."""


class ReviewVersionConflict(RuntimeError):
    """Raised when the supplied optimistic review version is stale."""


class InvalidReviewTransition(RuntimeError):
    """Raised when a review action is invalid for the current task state."""


class ReviewIdempotencyConflict(RuntimeError):
    """Raised when an idempotency key is reused for different decision content."""


class IneligibleAssessment(ValueError):
    """Raised when an assessment is not eligible for an ordinary review task."""


class InvalidReviewInput(ValueError):
    """Raised when reviewer identity, rationale, or decision input is invalid."""
