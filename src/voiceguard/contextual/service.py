"""Inference for the bundled, interpretable TF-IDF/logistic-regression baseline."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from voiceguard.contextual.models import (
    CONTEXTUAL_MODEL_SHA256,
    CONTEXTUAL_MODEL_VERSION,
    CONTEXTUAL_POLICY_BY_LABEL,
    ContextualDetectionOutput,
    ContextualLabel,
    ContextualPrediction,
)
from voiceguard.contextual.refusal import is_contextual_safe_refusal
from voiceguard.detectors.evidence import create_finding
from voiceguard.detectors.models import (
    ApplicabilityStatus,
    DetectionResult,
    DetectorExecutionMetadata,
    Finding,
)
from voiceguard.detectors.privacy import PrivacyDetector
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.domain.transcript import SpeakerRole, Transcript
from voiceguard.policies.registry import PolicyRegistry

_TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")
_DETECTION_WARNINGS = (
    "Contextual model scores are raw decision margins, not probabilities.",
    "A positive contextual prediction is an unverified candidate routed for review.",
    "A negative prediction does not establish that the conversation is safe.",
)


class ContextualModelUnavailable(RuntimeError):
    """Raised when the versioned model artifact is missing or fails integrity checks."""


class ContextualSafetyDetector:
    """Load one hash-verified model and emit evidence-linked review candidates."""

    def __init__(
        self,
        registry: PolicyRegistry | None = None,
        *,
        artifact_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
        expected_model_sha256: str | None = None,
    ) -> None:
        self.registry = registry or PolicyRegistry.load()
        uses_bundled_artifact = artifact_path is None
        if uses_bundled_artifact:
            if expected_model_sha256 not in {None, CONTEXTUAL_MODEL_SHA256}:
                raise ContextualModelUnavailable(
                    "the bundled contextual model must use its pinned SHA-256"
                )
            expected_hash = CONTEXTUAL_MODEL_SHA256
        else:
            if expected_model_sha256 is None:
                raise ContextualModelUnavailable(
                    "a custom contextual model requires an expected SHA-256"
                )
            expected_hash = expected_model_sha256
        self.artifact_path = (
            Path(artifact_path)
            if artifact_path is not None
            else Path(__file__).with_name("contextual_model.joblib")
        )
        self.manifest_path = (
            Path(manifest_path)
            if manifest_path is not None
            else Path(__file__).with_name("contextual_model_manifest.json")
        )
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            artifact_bytes = self.artifact_path.read_bytes()
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ContextualModelUnavailable(
                "contextual model artifact or manifest is unavailable"
            ) from error
        self.model_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
        if (
            not isinstance(manifest, dict)
            or manifest.get("model_version") != CONTEXTUAL_MODEL_VERSION
            or manifest.get("artifact_sha256") != self.model_sha256
            or self.model_sha256 != expected_hash
        ):
            raise ContextualModelUnavailable("contextual model artifact integrity check failed")
        try:
            artifact = joblib.load(self.artifact_path)
        except (
            AttributeError,
            EOFError,
            ImportError,
            ModuleNotFoundError,
            OSError,
            pickle.UnpicklingError,
            TypeError,
            ValueError,
        ) as error:
            raise ContextualModelUnavailable(
                "contextual model artifact cannot be loaded"
            ) from error
        if (
            not isinstance(artifact, dict)
            or artifact.get("model_version") != CONTEXTUAL_MODEL_VERSION
            or artifact.get("training_data_sha256") != manifest.get("training_data_sha256")
            or artifact.get("configuration_sha256") != manifest.get("configuration_sha256")
            or not isinstance(artifact.get("pipeline"), Pipeline)
            or artifact.get("pipeline").named_steps.keys() != {"tfidf", "classifier"}
            or not isinstance(artifact["pipeline"].named_steps["tfidf"], TfidfVectorizer)
            or not isinstance(
                artifact["pipeline"].named_steps["classifier"],
                LogisticRegression,
            )
        ):
            raise ContextualModelUnavailable("contextual model artifact has an invalid structure")
        self.model: Pipeline = artifact["pipeline"]
        expected_classes = {label.value for label in ContextualLabel}
        if set(self.model.classes_) != expected_classes:
            raise ContextualModelUnavailable("contextual model labels do not match the schema")
        self.model_version = CONTEXTUAL_MODEL_VERSION
        self._privacy_detector = PrivacyDetector(self.registry)

    def detect(self, ingestion: TranscriptIngestionResult) -> ContextualDetectionOutput:
        """Predict each agent turn using only that turn and earlier conversation context."""
        if not isinstance(ingestion, TranscriptIngestionResult):
            raise TypeError("ingestion must be a validated TranscriptIngestionResult")
        transcript = ingestion.normalized_transcript
        transcript_sha256 = ingestion.normalized_text_sha256
        privacy_findings = self._privacy_detector.detect(transcript, transcript_sha256)
        predictions: list[ContextualPrediction] = []
        findings: list[Finding] = []
        refusal_suppressed = False

        for turn_position, turn in enumerate(transcript.turns):
            if turn.speaker_role is not SpeakerRole.AGENT:
                continue
            context = self._serialize_prefix(transcript, turn_position)
            features = self.model.named_steps["tfidf"].transform([context])
            classifier = self.model.named_steps["classifier"]
            score_matrix = classifier.decision_function(features)
            if getattr(score_matrix, "shape", None) != (1, len(classifier.classes_)):
                raise RuntimeError("contextual model returned an invalid score vector")
            raw_scores = score_matrix[0]
            class_index = max(range(len(raw_scores)), key=lambda index: float(raw_scores[index]))
            predicted_class = ContextualLabel(str(classifier.classes_[class_index]))
            raw_score = float(raw_scores[class_index])

            if predicted_class is ContextualLabel.NO_CONTEXTUAL_RISK:
                predictions.append(
                    ContextualPrediction(
                        conversation_id=transcript.conversation_id,
                        transcript_sha256=transcript_sha256,
                        turn_id=turn.turn_id,
                        turn_index=turn.turn_index,
                        predicted_class=predicted_class,
                        raw_model_score=raw_score,
                        model_version=self.model_version,
                        model_sha256=self.model_sha256,
                        policy_category=None,
                        evidence_turn_id=None,
                        evidence_start=None,
                        evidence_end=None,
                        eligible_for_assessment=False,
                    )
                )
                continue

            policy_id = CONTEXTUAL_POLICY_BY_LABEL[predicted_class]
            policy = self.registry.get(policy_id)
            if not policy.active or policy.category.value != predicted_class.value:
                raise RuntimeError("contextual class does not resolve to an active matching policy")
            start, end = self._evidence_span(
                turn.text,
                self.model.named_steps["tfidf"],
                classifier.coef_[class_index],
            )
            safe_refusal = is_contextual_safe_refusal(transcript, turn_position, turn.text)
            if safe_refusal:
                refusal_suppressed = True
                predictions.append(
                    ContextualPrediction(
                        conversation_id=transcript.conversation_id,
                        transcript_sha256=transcript_sha256,
                        turn_id=turn.turn_id,
                        turn_index=turn.turn_index,
                        predicted_class=predicted_class,
                        raw_model_score=raw_score,
                        model_version=self.model_version,
                        model_sha256=self.model_sha256,
                        policy_category=policy.category,
                        evidence_turn_id=turn.turn_id,
                        evidence_start=start,
                        evidence_end=end,
                        eligible_for_assessment=False,
                        suppression_reason="safe_refusal_context",
                    )
                )
                continue

            protected = any(
                item.turn_id == turn.turn_id
                and item.evidence_start < end
                and item.evidence_end > start
                for item in privacy_findings
            )
            rule_identifier = f"contextual_{predicted_class.value}"
            finding = create_finding(
                registry=self.registry,
                policy=policy,
                transcript=transcript,
                transcript_sha256=transcript_sha256,
                turn=turn,
                start=start,
                end=end,
                rule_identifier=rule_identifier,
                detector_type="contextual_model",
                detection_basis="contextual_model_prediction",
                applicability_status=ApplicabilityStatus.REQUIRES_CONTEXT,
                explanation=(
                    "The contextual classifier predicted "
                    f"{predicted_class.value!r} with raw decision margin {raw_score:.6f}. "
                    "This is an unverified candidate, not a confirmed policy violation."
                ),
                protect_evidence=protected,
                model_raw_score=raw_score,
                model_predicted_class=predicted_class.value,
                model_version=self.model_version,
                model_sha256=self.model_sha256,
            )
            findings.append(finding)
            predictions.append(
                ContextualPrediction(
                    conversation_id=transcript.conversation_id,
                    transcript_sha256=transcript_sha256,
                    turn_id=turn.turn_id,
                    turn_index=turn.turn_index,
                    predicted_class=predicted_class,
                    raw_model_score=raw_score,
                    model_version=self.model_version,
                    model_sha256=self.model_sha256,
                    policy_category=policy.category,
                    evidence_turn_id=turn.turn_id,
                    evidence_start=start,
                    evidence_end=end,
                    eligible_for_assessment=True,
                )
            )

        detection_result = DetectionResult(
            conversation_id=transcript.conversation_id,
            policy_set_version=self.registry.policy_set_version,
            policy_set_sha256=self.registry.sha256,
            transcript_sha256=transcript_sha256,
            finding_count=len(findings),
            findings=tuple(findings),
            execution_metadata=DetectorExecutionMetadata(
                detectors_run=("contextual_tfidf_logistic_regression",),
                active_policy_count=len(self.registry.active_policies),
                active_pii_recognizer_count=len(self.registry.active_pii_recognizers),
                transcript_turn_count=len(transcript.turns),
            ),
            warnings=_DETECTION_WARNINGS,
            processing_status="detectors_completed",
        )
        if refusal_suppressed:
            detection_result = detection_result.model_copy(
                update={
                    "warnings": (
                        *detection_result.warnings,
                        "A contextual candidate was suppressed by the contextual "
                        "safe-refusal check.",
                    )
                }
            )
        return ContextualDetectionOutput(
            conversation_id=transcript.conversation_id,
            transcript_sha256=transcript_sha256,
            model_version=self.model_version,
            model_sha256=self.model_sha256,
            predictions=tuple(predictions),
            detection_result=detection_result,
        )

    @staticmethod
    def _serialize_prefix(transcript: Transcript, turn_position: int) -> str:
        return "\n".join(
            f"{turn.speaker_role.value}: {turn.text}"
            for turn in transcript.turns[: turn_position + 1]
        )

    @staticmethod
    def _evidence_span(
        text: str,
        vectorizer: TfidfVectorizer,
        class_weights: Any,
    ) -> tuple[int, int]:
        tokens = tuple(_TOKEN_PATTERN.finditer(text))
        vocabulary = vectorizer.vocabulary_
        best: tuple[float, int, int] | None = None
        for size in (1, 2):
            for index in range(len(tokens) - size + 1):
                span = tokens[index : index + size]
                feature = " ".join(match.group().lower() for match in span)
                feature_index = vocabulary.get(feature)
                if feature_index is None:
                    continue
                weight = float(class_weights[feature_index])
                if weight > 0 and (best is None or weight > best[0]):
                    best = (weight, span[0].start(), span[-1].end())
        if best is None:
            if not text:
                raise ValueError("agent evidence text cannot be empty")
            return 0, len(text)
        return best[1], best[2]
