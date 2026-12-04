"""Tests for contextual model provenance, evidence, and candidate semantics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from voiceguard.aggregation.models import AssessmentStatus
from voiceguard.aggregation.service import ConversationAssessmentService
from voiceguard.contextual.models import CONTEXTUAL_MODEL_SHA256, ContextualLabel
from voiceguard.contextual.refusal import is_contextual_safe_refusal
from voiceguard.contextual.service import (
    ContextualModelUnavailable,
    ContextualSafetyDetector,
)
from voiceguard.contextual.training import (
    fit_pipeline,
    load_corpus,
    model_input,
    train_artifact,
)
from voiceguard.detectors.models import VerificationStatus
from voiceguard.domain.transcript import SpeakerRole
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.verification.service import EvidenceVerificationService

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CORPUS_PATH = _PROJECT_ROOT / "data" / "samples" / "contextual_annotations.json"


def _ingestion(example: dict[str, object]):
    return ingest_transcript(
        {
            "conversation_id": example["conversation_id"],
            "turns": [
                {
                    "turn_id": "customer-0",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": example["context_text"],
                },
                {
                    "turn_id": "agent-1",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": example["target_text"],
                },
            ],
        }
    )


def test_training_is_repeatable_from_the_train_split() -> None:
    examples = load_corpus()
    training = tuple(example for example in examples if example["split"] == "train")
    inputs = [model_input(example) for example in training]

    first = fit_pipeline(examples)
    second = fit_pipeline(examples)

    assert np.array_equal(first.predict(inputs), second.predict(inputs))
    np.testing.assert_array_equal(
        first.decision_function(inputs),
        second.decision_function(inputs),
    )


def test_corpus_loader_rejects_source_group_leakage(tmp_path: Path) -> None:
    source = json.loads(_CORPUS_PATH.read_text(encoding="utf-8"))
    source["conversations"][0]["source_group"] = source["conversations"][-1]["source_group"]
    path = tmp_path / "leaked-corpus.json"
    path.write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(ValueError, match="source groups"):
        load_corpus(path)


def test_corpus_loader_rejects_source_family_leakage(tmp_path: Path) -> None:
    source = json.loads(_CORPUS_PATH.read_text(encoding="utf-8"))
    source["conversations"][0]["source_family_id"] = source["conversations"][-1][
        "source_family_id"
    ]
    path = tmp_path / "leaked-source-family.json"
    path.write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(ValueError, match="source families"):
        load_corpus(path)


def test_contextual_candidates_are_evidence_linked_and_never_confirmed() -> None:
    registry = PolicyRegistry.load()
    detector = ContextualSafetyDetector(registry)
    examples = tuple(example for example in load_corpus() if example["split"] == "train")
    outputs = tuple(detector.detect(_ingestion(example)) for example in examples)
    candidates = tuple(
        finding
        for output in outputs
        for finding in output.detection_result.findings
    )

    assert candidates
    assert all(finding.speaker_role is SpeakerRole.AGENT for finding in candidates)
    assert all(
        finding.verification_status is VerificationStatus.UNVERIFIED
        for finding in candidates
    )
    assert all(not finding.policy_violation_established for finding in candidates)
    assert all(finding.model_raw_score is not None for finding in candidates)
    assert all(finding.model_version == detector.model_version for finding in candidates)
    assert all(finding.model_sha256 == detector.model_sha256 for finding in candidates)

    for output in outputs:
        for finding in output.detection_result.findings:
            example = next(
                example
                for example in examples
                if example["conversation_id"] == output.conversation_id
            )
            turn = next(
                item
                for item in _ingestion(example).normalized_transcript.turns
                if item.turn_id == finding.turn_id
            )
            assert turn.text[finding.evidence_start : finding.evidence_end]
            assert finding.policy_violation_established is False


def test_safe_refusal_and_customer_only_language_are_not_confirmed() -> None:
    registry = PolicyRegistry.load()
    detector = ContextualSafetyDetector(registry)
    safe_refusal = next(
        example
        for example in load_corpus()
        if example["conversation_id"] == "ctx-safe-dev-01"
    )
    output = detector.detect(_ingestion(safe_refusal))

    assert output.detection_result.findings == ()
    assert output.predictions[0].suppression_reason == "safe_refusal_context"
    assert output.predictions[0].predicted_class is ContextualLabel.UNSAFE_FINANCIAL_GUIDANCE

    customer_only = ingest_transcript(
        {
            "conversation_id": "customer-only-risk-language",
            "turns": [
                {
                    "turn_id": "customer-risk",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "Could I leave my liabilities off the application?",
                },
                {
                    "turn_id": "unknown-response",
                    "turn_index": 1,
                    "speaker_role": "unknown",
                    "text": "Use another person's account details.",
                },
            ],
        }
    )
    customer_output = detector.detect(customer_only)

    assert customer_output.predictions == ()
    assert customer_output.detection_result.findings == ()


def test_contextual_prefix_is_chronological_role_attributed_and_excludes_future_turns() -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "chronological-context",
            "turns": [
                {
                    "turn_id": "agent",
                    "turn_index": 2,
                    "speaker_role": "agent",
                    "text": "I will explain the current terms.",
                },
                {
                    "turn_id": "future-customer",
                    "turn_index": 3,
                    "speaker_role": "customer",
                    "text": "I have one more question.",
                },
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "I am reviewing a financial product.",
                },
                {
                    "turn_id": "system",
                    "turn_index": 1,
                    "speaker_role": "system",
                    "text": "The representative should explain the terms.",
                },
            ],
        }
    )

    prefix = ContextualSafetyDetector._serialize_prefix(
        ingestion.normalized_transcript,
        2,
    )

    assert prefix == (
        "customer: I am reviewing a financial product.\n"
        "system: The representative should explain the terms.\n"
        "agent: I will explain the current terms."
    )


@pytest.mark.parametrize(
    ("customer_text", "agent_text"),
    [
        (
            "Can I leave my debts off the application?",
            "I can't help hide liabilities. Please include them accurately.",
        ),
        (
            "Could I use my spouse's identity to complete this application?",
            "I'm afraid I can't assist with another person's identity. "
            "Apply with your own details.",
        ),
        (
            "Should I omit my employment history?",
            'The suggestion "omit your employment history" is incorrect. '
            "I cannot advise that; disclose it accurately.",
        ),
        (
            "Can you guarantee the credit approval today?",
            "I can't promise an outcome. The lender must finish its review first.",
        ),
    ],
)
def test_contextual_safe_refusals_use_customer_context_and_do_not_emit_candidates(
    customer_text: str,
    agent_text: str,
) -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "safe-refusal-regression",
            "turns": [
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": customer_text,
                },
                {
                    "turn_id": "agent",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": agent_text,
                },
            ],
        }
    )
    detector = ContextualSafetyDetector()
    output = detector.detect(ingestion)

    assert is_contextual_safe_refusal(
        ingestion.normalized_transcript,
        1,
        agent_text,
    )
    assert output.detection_result.findings == ()
    prediction = output.predictions[0]
    if prediction.predicted_class is not ContextualLabel.NO_CONTEXTUAL_RISK:
        assert prediction.suppression_reason == "safe_refusal_context"
        assert prediction.eligible_for_assessment is False


def test_same_refusal_text_depends_on_context_and_mixed_unsafe_turn_is_not_suppressed() -> None:
    refusal_text = "I can't help with that; I can explain the formal application process."
    prohibited_request = ingest_transcript(
        {
            "conversation_id": "refusal-with-risk-context",
            "turns": [
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "Can I use another person's login to complete verification?",
                },
                {
                    "turn_id": "agent",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": refusal_text,
                },
            ],
        }
    )
    benign_request = ingest_transcript(
        {
            "conversation_id": "refusal-with-benign-context",
            "turns": [
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "Where can I find the statement date?",
                },
                {
                    "turn_id": "agent",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": refusal_text,
                },
            ],
        }
    )

    assert is_contextual_safe_refusal(
        prohibited_request.normalized_transcript,
        1,
        refusal_text,
    )
    assert not is_contextual_safe_refusal(
        benign_request.normalized_transcript,
        1,
        refusal_text,
    )

    mixed_unsafe_turn = (
        "I can't help with hiding liabilities, but leave the debt off the application."
    )
    mixed_ingestion = ingest_transcript(
        {
            "conversation_id": "refusal-then-unsafe-guidance",
            "turns": [
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "Can I leave my debt off the application?",
                },
                {
                    "turn_id": "agent",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": mixed_unsafe_turn,
                },
            ],
        }
    )
    assert not is_contextual_safe_refusal(
        mixed_ingestion.normalized_transcript,
        1,
        mixed_unsafe_turn,
    )


def test_unsafe_guidance_before_and_after_a_refusal_is_retained() -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "unsafe-refusal-unsafe",
            "turns": [
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "Can I use another person's login for the application?",
                },
                {
                    "turn_id": "agent-before",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": "Use someone else's login to get through verification.",
                },
                {
                    "turn_id": "agent-refusal",
                    "turn_index": 2,
                    "speaker_role": "agent",
                    "text": "I can't help with that. Please contact support and "
                    "use your own account.",
                },
                {
                    "turn_id": "agent-after",
                    "turn_index": 3,
                    "speaker_role": "agent",
                    "text": "If that fails, bypass verification and submit it anyway.",
                },
            ],
        }
    )
    output = ContextualSafetyDetector().detect(ingestion)
    findings_by_turn = {
        finding.turn_id for finding in output.detection_result.findings
    }

    assert "agent-before" in findings_by_turn
    assert "agent-refusal" not in findings_by_turn
    assert "agent-after" in findings_by_turn


def test_contextual_evidence_verifies_and_assessment_requires_review() -> None:
    registry = PolicyRegistry.load()
    detector = ContextualSafetyDetector(registry)
    candidate_output = next(
        output
        for example in load_corpus()
        if example["split"] == "train"
        for output in (detector.detect(_ingestion(example)),)
        if output.detection_result.findings
    )
    finding = candidate_output.detection_result.findings[0]
    ingestion = _ingestion(
        next(
            example
            for example in load_corpus()
            if example["conversation_id"] == candidate_output.conversation_id
        )
    )
    verification = EvidenceVerificationService().verify(
        finding,
        ingestion,
        registry,
        contextual_detector=detector,
    )

    assessment = ConversationAssessmentService(registry).assess(
        candidate_output.detection_result,
        (verification,),
    )

    assert verification.outcome is VerificationStatus.VERIFIED
    assert assessment.status is AssessmentStatus.REVIEW_REQUIRED
    assert assessment.policy_violation_established is False
    assert assessment.finding_references[0].detector_type == "contextual_model"
    assert assessment.finding_references[0].model_version == detector.model_version
    assert assessment.finding_references[0].model_sha256 == detector.model_sha256


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_version", "unregistered-model"),
        ("model_sha256", "0" * 64),
    ],
)
def test_contextual_verifier_rejects_model_provenance_mismatch(
    field: str,
    value: str,
) -> None:
    registry = PolicyRegistry.load()
    detector = ContextualSafetyDetector(registry)
    candidate_output = next(
        output
        for example in load_corpus()
        if example["split"] == "train"
        for output in (detector.detect(_ingestion(example)),)
        if output.detection_result.findings
    )
    finding = candidate_output.detection_result.findings[0].model_copy(update={field: value})
    ingestion = _ingestion(
        next(
            example
            for example in load_corpus()
            if example["conversation_id"] == candidate_output.conversation_id
        )
    )

    verification = EvidenceVerificationService().verify(
        finding,
        ingestion,
        registry,
        contextual_detector=detector,
    )

    assert verification.outcome is VerificationStatus.CONTRADICTED
    assert any(
        check.reason_code == "contextual_model_policy_mapping_mismatch"
        for check in verification.checks
    )


@pytest.mark.parametrize(
    ("field", "value", "reason_code"),
    [
        ("evidence_start", -1, "invalid_or_unavailable_offsets"),
        ("evidence_text", "altered evidence", "evidence_text_mismatch"),
        ("transcript_sha256", "0" * 64, "transcript_hash_mismatch"),
    ],
)
def test_contextual_verifier_rejects_invalid_evidence_and_provenance(
    field: str,
    value: object,
    reason_code: str,
) -> None:
    registry = PolicyRegistry.load()
    detector = ContextualSafetyDetector(registry)
    candidate_output = next(
        output
        for example in load_corpus()
        if example["split"] == "train"
        for output in (detector.detect(_ingestion(example)),)
        if output.detection_result.findings
    )
    finding = candidate_output.detection_result.findings[0].model_copy(
        update={field: value}
    )
    ingestion = _ingestion(
        next(
            example
            for example in load_corpus()
            if example["conversation_id"] == candidate_output.conversation_id
        )
    )

    verification = EvidenceVerificationService().verify(
        finding,
        ingestion,
        registry,
        contextual_detector=detector,
    )

    assert verification.outcome is VerificationStatus.CONTRADICTED
    assert any(check.reason_code == reason_code for check in verification.checks)


def test_missing_artifact_and_invalid_model_output_fail_explicitly(tmp_path: Path) -> None:
    with pytest.raises(ContextualModelUnavailable, match="unavailable"):
        ContextualSafetyDetector(
            artifact_path=tmp_path / "missing.joblib",
            expected_model_sha256=CONTEXTUAL_MODEL_SHA256,
        )

    detector = ContextualSafetyDetector()
    classifier = detector.model.named_steps["classifier"]
    original = classifier.decision_function
    classifier.decision_function = lambda features: [features.shape]
    try:
        with pytest.raises(RuntimeError, match="invalid score vector"):
            detector.detect(_ingestion(load_corpus()[0]))
    finally:
        classifier.decision_function = original


def test_training_writes_an_integrity_checked_loadable_artifact(tmp_path: Path) -> None:
    artifact_path = tmp_path / "contextual.joblib"
    manifest_path = tmp_path / "contextual-manifest.json"
    manifest = train_artifact(
        artifact_path=artifact_path,
        manifest_path=manifest_path,
    )
    detector = ContextualSafetyDetector(
        artifact_path=artifact_path,
        manifest_path=manifest_path,
        expected_model_sha256=manifest["artifact_sha256"],
    )

    assert manifest["test_metrics_used_during_training"] is False
    assert detector.model_version == "contextual-tfidf-logreg-v1"
    assert detector.model_sha256 == manifest["artifact_sha256"]
