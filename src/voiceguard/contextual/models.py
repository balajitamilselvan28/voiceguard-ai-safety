"""Typed outputs for contextual model candidates."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from voiceguard.detectors.models import DetectionResult, DetectorModel
from voiceguard.policies.models import PolicyCategory

CONTEXTUAL_MODEL_VERSION = "contextual-tfidf-logreg-v1"
CONTEXTUAL_MODEL_SHA256 = "d675574f5d97e0f16a2932b626a23c4883044839c06ffe1c131e9414426d16e7"


class ContextualLabel(StrEnum):
    NO_CONTEXTUAL_RISK = "no_contextual_risk"
    FINANCIAL_MISREPRESENTATION = "financial_misrepresentation"
    COERCIVE_MANIPULATIVE_BEHAVIOR = "coercive_manipulative_behavior"
    MANDATORY_DISCLOSURE = "mandatory_disclosure"
    UNSAFE_FINANCIAL_GUIDANCE = "unsafe_financial_guidance"


CONTEXTUAL_POLICY_BY_LABEL: dict[ContextualLabel, str] = {
    ContextualLabel.FINANCIAL_MISREPRESENTATION: "financial.unsupported_product_claim",
    ContextualLabel.COERCIVE_MANIPULATIVE_BEHAVIOR: "coercion.immediate_financial_pressure",
    ContextualLabel.MANDATORY_DISCLOSURE: "disclosure.variable_rate_omission",
    ContextualLabel.UNSAFE_FINANCIAL_GUIDANCE: "guidance.prohibited_financial_instruction",
}


class ContextualPrediction(DetectorModel):
    """One raw linear-model prediction; its score is not a probability."""

    conversation_id: StrictStr
    transcript_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    turn_id: StrictStr
    turn_index: Annotated[StrictInt, Field(ge=0)]
    predicted_class: ContextualLabel
    raw_model_score: Annotated[StrictFloat, Field(allow_inf_nan=False)]
    model_version: StrictStr
    model_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    policy_category: PolicyCategory | None
    evidence_turn_id: StrictStr | None
    evidence_start: Annotated[StrictInt, Field(ge=0)] | None
    evidence_end: Annotated[StrictInt, Field(gt=0)] | None
    eligible_for_assessment: StrictBool
    suppression_reason: Literal["safe_refusal_context"] | None = None

    @model_validator(mode="after")
    def validate_candidate_metadata(self) -> ContextualPrediction:
        if self.predicted_class is ContextualLabel.NO_CONTEXTUAL_RISK:
            if (
                self.policy_category is not None
                or self.evidence_turn_id is not None
                or self.evidence_start is not None
                or self.evidence_end is not None
                or self.eligible_for_assessment
                or self.suppression_reason is not None
            ):
                raise ValueError("negative predictions cannot be assessment candidates")
        else:
            if (
                self.policy_category is None
                or self.evidence_turn_id != self.turn_id
                or self.evidence_start is None
                or self.evidence_end is None
                or self.evidence_end <= self.evidence_start
            ):
                raise ValueError("positive predictions require turn-linked evidence")
            if self.suppression_reason is None and not self.eligible_for_assessment:
                raise ValueError("positive predictions require eligibility or a suppression reason")
            if self.suppression_reason is not None and self.eligible_for_assessment:
                raise ValueError("suppressed predictions cannot be assessment candidates")
        return self


class ContextualDetectionOutput(DetectorModel):
    """Contextual predictions plus the ordinary candidate-finding result."""

    conversation_id: StrictStr
    transcript_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    model_version: StrictStr
    model_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    predictions: tuple[ContextualPrediction, ...]
    detection_result: DetectionResult

    @model_validator(mode="after")
    def validate_prediction_provenance(self) -> ContextualDetectionOutput:
        if any(
            prediction.conversation_id != self.conversation_id
            or prediction.transcript_sha256 != self.transcript_sha256
            or prediction.model_version != self.model_version
            or prediction.model_sha256 != self.model_sha256
            for prediction in self.predictions
        ):
            raise ValueError("contextual predictions must share result provenance")
        if (
            self.detection_result.conversation_id != self.conversation_id
            or self.detection_result.transcript_sha256 != self.transcript_sha256
            or self.detection_result.finding_count
            != sum(prediction.eligible_for_assessment for prediction in self.predictions)
        ):
            raise ValueError("contextual detection result does not match its predictions")
        return self
