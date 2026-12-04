"""Controlled review-task workflow over content-free conversation assessments."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from voiceguard.aggregation.models import ConversationAssessment
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.review.models import (
    InvalidReviewInput,
    ReviewClaimResult,
    ReviewDecision,
    ReviewDecisionResult,
    ReviewDecisionType,
    ReviewEvent,
    ReviewTask,
    ReviewTaskCreation,
)

if TYPE_CHECKING:
    from voiceguard.storage.repository import SQLiteRepository


class ReviewWorkflowService:
    """Provide domain-level review operations without exposing unauthenticated routes."""

    def __init__(
        self,
        repository: SQLiteRepository,
        *,
        registry: PolicyRegistry | None = None,
    ) -> None:
        self.repository = repository
        self.registry = registry or PolicyRegistry.load()
        self._sensitive_patterns = tuple(
            re.compile(recognizer.pattern)
            for recognizer in self.registry.active_pii_recognizers
        )

    def create_task(self, assessment: ConversationAssessment) -> ReviewTaskCreation:
        """Create an idempotent task only for a review-required assessment."""
        return self.repository.create_review_task(assessment)

    def get_task_metadata(self, task_id: str) -> ReviewTask:
        """Return the assessment snapshot and finding metadata, but never transcript text."""
        return self.repository.get_review_task(task_id)

    def get_events(self, task_id: str) -> list[ReviewEvent]:
        return self.repository.get_review_events(task_id)

    def get_decisions(self, task_id: str) -> list[ReviewDecision]:
        return self.repository.get_review_decisions(task_id)

    def claim(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        expected_review_version: int,
        lease_seconds: int = 900,
    ) -> ReviewClaimResult:
        return self.repository.claim_review_task(
            task_id,
            reviewer_identity=reviewer_identity,
            expected_review_version=expected_review_version,
            lease_seconds=lease_seconds,
        )

    def release(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        expected_review_version: int,
    ) -> ReviewTask:
        return self.repository.release_review_claim(
            task_id,
            reviewer_identity=reviewer_identity,
            expected_review_version=expected_review_version,
        )

    def decide(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        decision_type: ReviewDecisionType,
        finding_ids: Sequence[str],
        rationale: str,
        expected_review_version: int,
        idempotency_key: str,
    ) -> ReviewDecisionResult:
        self._validate_rationale(rationale)
        return self.repository.record_review_decision(
            task_id,
            reviewer_identity=reviewer_identity,
            decision_type=decision_type,
            finding_ids=finding_ids,
            rationale=rationale,
            expected_review_version=expected_review_version,
            idempotency_key=idempotency_key,
        )

    def correct_decision(
        self,
        task_id: str,
        *,
        reviewer_identity: str,
        decision_type: ReviewDecisionType,
        finding_ids: Sequence[str],
        rationale: str,
        expected_review_version: int,
        idempotency_key: str,
        supersedes_decision_id: str,
    ) -> ReviewDecisionResult:
        self._validate_rationale(rationale)
        return self.repository.correct_review_decision(
            task_id,
            reviewer_identity=reviewer_identity,
            decision_type=decision_type,
            finding_ids=finding_ids,
            rationale=rationale,
            expected_review_version=expected_review_version,
            idempotency_key=idempotency_key,
            supersedes_decision_id=supersedes_decision_id,
        )

    def _validate_rationale(self, rationale: str) -> None:
        if not isinstance(rationale, str):
            raise InvalidReviewInput("review rationale must be text")
        if any(pattern.search(rationale) for pattern in self._sensitive_patterns):
            raise InvalidReviewInput(
                "review rationale must not contain recognized sensitive values"
            )
