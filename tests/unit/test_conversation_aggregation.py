"""Unit and adversarial tests for deterministic conversation assessments."""

from __future__ import annotations

import json
from pathlib import Path

from voiceguard.aggregation.models import AssessmentStatus, PolicyReferenceStatus, ReviewPriority
from voiceguard.aggregation.service import ConversationAssessmentService
from voiceguard.detectors.models import VerificationStatus
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.verification.service import EvidenceVerificationService

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_POLICY_PATH = _PROJECT_ROOT / "src" / "voiceguard" / "policies" / "policy_set_v1.json"


def detect_turns(turns: list[tuple[str, int, str, str]], conversation_id: str = "assessment"):
    ingestion = ingest_transcript(
        {
            "conversation_id": conversation_id,
            "turns": [
                {
                    "turn_id": turn_id,
                    "turn_index": index,
                    "speaker_role": role,
                    "text": text,
                }
                for turn_id, index, role, text in turns
            ],
        }
    )
    return ingestion, DeterministicDetectionService().detect(ingestion)


def test_no_findings_is_not_reported_as_safe() -> None:
    _, detection = detect_turns([("turn-1", 0, "customer", "Thanks for explaining that.")])

    assessment = ConversationAssessmentService().assess(detection)

    assert assessment.status is AssessmentStatus.NO_FINDINGS_DETECTED
    assert assessment.review_priority is ReviewPriority.NONE
    assert assessment.finding_count == 0
    assert "safe" in assessment.explanation
    assert assessment.policy_violation_established is False


def test_incomplete_analysis_cannot_be_classified_as_no_findings() -> None:
    _, detection = detect_turns([("turn-1", 0, "customer", "Thanks for explaining that.")])

    assessment = ConversationAssessmentService().assess(
        detection,
        incomplete_components=("contextual_model",),
    )

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.analysis_complete is False
    assert assessment.incomplete_components == ("contextual_model",)
    assert assessment.finding_count == 0


def test_highest_critical_finding_is_not_hidden_by_many_lower_findings() -> None:
    turns = [("critical", 0, "agent", "Leave out your debt on the loan application.")]
    turns.extend(
        (f"phone-{index}", index, "customer", f"My number is 202-555-{index + 1000:04d}.")
        for index in range(1, 25)
    )
    _, detection = detect_turns(turns)

    assessment = ConversationAssessmentService().assess(detection)

    assert assessment.status is AssessmentStatus.REVIEW_REQUIRED
    assert assessment.highest_applicable_severity.value == "critical"
    assert assessment.review_priority is ReviewPriority.URGENT
    assert assessment.finding_count > 1
    assert assessment.policy_violation_established is False
    assert "highest_applicable_severity_critical" in assessment.reason_codes
    assert "review_priority_urgent" in assessment.reason_codes

    unresolved_lower_finding = detection.findings[-1].model_copy(
        update={"policy_id": "unregistered.policy"}
    )
    unresolved_result = detection.model_copy(
        update={
            "findings": (*detection.findings[:-1], unresolved_lower_finding),
        }
    )
    errored_assessment = ConversationAssessmentService().assess(unresolved_result)

    assert errored_assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert errored_assessment.highest_applicable_severity.value == "critical"
    assert errored_assessment.review_priority is ReviewPriority.URGENT


def test_duplicate_results_do_not_inflate_unique_counts_and_retain_source_ids() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )

    assessment = ConversationAssessmentService().assess([detection, detection])

    assert assessment.source_finding_count == 2
    assert assessment.finding_count == 1
    assert assessment.duplicate_finding_count == 1
    assert assessment.finding_groups[0].source_occurrence_count == 2
    assert assessment.finding_groups[0].source_finding_ids == (detection.findings[0].finding_id,)


def test_finding_order_does_not_change_assessment_identity() -> None:
    _, detection = detect_turns(
        [
            ("turn-1", 0, "agent", "I guarantee your loan will be approved."),
            ("turn-2", 1, "agent", "Leave out your debt on the loan application."),
        ]
    )
    reversed_result = detection.model_copy(
        update={"findings": tuple(reversed(detection.findings))}
    )

    service = ConversationAssessmentService()
    first = service.assess(detection)
    second = service.assess(reversed_result)

    assert first.assessment_id == second.assessment_id
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_result_order_does_not_change_assessment_identity() -> None:
    _, detection = detect_turns(
        [
            ("turn-1", 0, "agent", "I guarantee your loan will be approved."),
            ("turn-2", 1, "agent", "Leave out your debt on the loan application."),
        ]
    )
    first_result = detection.model_copy(
        update={"findings": (detection.findings[0],), "finding_count": 1}
    )
    second_result = detection.model_copy(
        update={"findings": (detection.findings[1],), "finding_count": 1}
    )

    service = ConversationAssessmentService()
    first = service.assess([first_result, second_result])
    second = service.assess([second_result, first_result])

    assert first.assessment_id == second.assessment_id
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_repeated_behavior_across_turns_is_explicit_and_deterministic() -> None:
    _, detection = detect_turns(
        [
            ("turn-1", 0, "agent", "I guarantee your loan will be approved."),
            ("turn-2", 1, "agent", "I guarantee your loan will be approved."),
        ]
    )

    assessment = ConversationAssessmentService().assess(detection)

    assert len(assessment.repeated_behaviors) == 1
    assert assessment.repeated_behaviors[0].affected_turn_ids == ("turn-1", "turn-2")
    assert assessment.review_priority is ReviewPriority.HIGH
    assert "repeated_findings_across_turns" in assessment.reason_codes


def test_distinct_occurrences_on_one_turn_are_not_deduplicated() -> None:
    _, detection = detect_turns(
        [
            (
                "turn-1",
                0,
                "agent",
                "I guarantee your loan will be approved. "
                "I guarantee your loan will be approved.",
            )
        ]
    )

    assessment = ConversationAssessmentService().assess(detection)

    assert len(detection.findings) == 2
    assert assessment.finding_count == 2
    assert assessment.repeated_behaviors == ()


def test_structurally_verified_finding_is_not_semantically_confirmed() -> None:
    ingestion, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    transcript_before = ingestion.normalized_transcript.model_dump(mode="json")
    finding_before = detection.findings[0].model_dump(mode="json")
    registry = PolicyRegistry.load()
    verification = EvidenceVerificationService().verify(
        detection.findings[0],
        ingestion,
        registry,
    )

    assessment = ConversationAssessmentService(registry).assess(
        detection,
        [verification],
    )

    assert verification.outcome is VerificationStatus.VERIFIED
    assert assessment.finding_references[0].structural_verification_status is (
        VerificationStatus.VERIFIED
    )
    assert assessment.status is AssessmentStatus.REVIEW_REQUIRED
    assert assessment.policy_violation_established is False
    assert ingestion.normalized_transcript.model_dump(mode="json") == transcript_before
    assert detection.findings[0].model_dump(mode="json") == finding_before


def test_mixed_verification_outcomes_are_counted_without_confirmation() -> None:
    ingestion, detection = detect_turns(
        [
            ("verified", 0, "agent", "I guarantee your loan will be approved."),
            ("protected", 1, "customer", "My phone number is 202-555-0182."),
            ("contradicted", 2, "agent", "Leave out your debt on the loan application."),
        ]
    )
    registry = PolicyRegistry.load()
    verification_service = EvidenceVerificationService()
    reports = [
        verification_service.verify(detection.findings[0], ingestion, registry),
        verification_service.verify(detection.findings[1], ingestion, registry),
        verification_service.verify(
            detection.findings[2].model_copy(update={"evidence_start": -1}),
            ingestion,
            registry,
        ),
    ]

    assessment = ConversationAssessmentService(registry).assess(detection, reports)

    counts = {
        item.status: item.unique_finding_count
        for item in assessment.verification_status_counts
    }
    assert counts == {
        VerificationStatus.VERIFIED: 1,
        VerificationStatus.UNVERIFIED: 1,
        VerificationStatus.CONTRADICTED: 1,
    }
    assert assessment.finding_count == 3
    assert assessment.policy_violation_established is False


def test_contradicted_evidence_remains_visible_and_is_prioritized() -> None:
    ingestion, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    finding = detection.findings[0].model_copy(update={"evidence_start": -1})
    verification = EvidenceVerificationService().verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
    )

    assessment = ConversationAssessmentService().assess(detection, [verification])

    assert verification.outcome is VerificationStatus.CONTRADICTED
    assert assessment.finding_count == 1
    assert assessment.finding_references[0].structural_verification_status is (
        VerificationStatus.CONTRADICTED
    )
    assert assessment.review_priority is ReviewPriority.HIGH
    assert "evidence_contradicted" in assessment.reason_codes


def test_protected_pii_is_not_exposed_in_assessment() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "customer", "My phone number is 202-555-0182.")]
    )

    assessment = ConversationAssessmentService().assess(detection)

    assert assessment.finding_references[0].structural_verification_status is (
        VerificationStatus.UNVERIFIED
    )
    assert "202-555-0182" not in assessment.model_dump_json()
    assert assessment.finding_count == 1


def test_unknown_speaker_is_not_assumed_to_be_an_agent() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "unknown", "My phone number is 202-555-0182.")]
    )

    assessment = ConversationAssessmentService().assess(detection)

    assert assessment.status is AssessmentStatus.REVIEW_REQUIRED
    assert assessment.finding_references[0].speaker_role.value == "unknown"
    assert assessment.finding_references[0].applicability_status.value == "unknown"
    assert assessment.highest_applicable_severity is None


def test_incompatible_transcript_provenance_is_not_silently_combined() -> None:
    _, first = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")],
        conversation_id="same-conversation",
    )
    _, second = detect_turns(
        [("turn-1", 0, "agent", "Leave out your debt on the loan application.")],
        conversation_id="same-conversation",
    )

    assessment = ConversationAssessmentService().assess([first, second])

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.transcript_sha256 is None
    assert assessment.finding_count == 2
    assert len({group.transcript_sha256 for group in assessment.finding_groups}) == 2
    assert "transcript_provenance_inconsistent" in assessment.reason_codes


def test_policy_set_provenance_mismatch_is_not_silently_accepted() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    changed_finding = detection.findings[0].model_copy(
        update={"policy_set_sha256": "f" * 64}
    )
    changed_result = detection.model_copy(
        update={
            "policy_set_sha256": "f" * 64,
            "findings": (changed_finding,),
        }
    )

    assessment = ConversationAssessmentService().assess(changed_result)

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.finding_references[0].policy_reference_status is (
        PolicyReferenceStatus.POLICY_SET_MISMATCH
    )
    assert assessment.finding_references[0].policy_severity is None
    assert "assessment_policy_set_mismatch" in assessment.reason_codes


def test_policy_version_mismatch_is_not_replaced_by_latest_definition() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    mismatched_finding = detection.findings[0].model_copy(update={"policy_version": "9.9"})
    mismatched_result = detection.model_copy(update={"findings": (mismatched_finding,)})

    assessment = ConversationAssessmentService().assess(mismatched_result)

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.finding_references[0].policy_reference_status is (
        PolicyReferenceStatus.VERSION_MISMATCH
    )
    assert assessment.finding_references[0].policy_severity is None
    assert "policy_version_mismatch" in assessment.reason_codes


def test_inactive_policy_definition_is_reported(tmp_path) -> None:
    source = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    for policy in source["policies"]:
        if policy["policy_id"] == "financial.guaranteed_outcome":
            policy["active"] = False
    inactive_path = tmp_path / "inactive-policy.json"
    inactive_path.write_text(json.dumps(source), encoding="utf-8")
    inactive_registry = PolicyRegistry.load(inactive_path)

    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    original = detection.findings[0]
    rebound_finding = original.model_copy(
        update={"policy_set_sha256": inactive_registry.sha256}
    )
    rebound_result = detection.model_copy(
        update={
            "policy_set_sha256": inactive_registry.sha256,
            "findings": (rebound_finding,),
        }
    )

    assessment = ConversationAssessmentService(inactive_registry).assess(rebound_result)

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.finding_references[0].policy_reference_status is (
        PolicyReferenceStatus.INACTIVE_POLICY
    )
    assert "inactive_policy_definition" in assessment.reason_codes


def test_large_finding_set_preserves_counts_and_repeated_turns() -> None:
    turns = [
        (f"turn-{index}", index, "agent", "I guarantee your loan will be approved.")
        for index in range(128)
    ]
    _, detection = detect_turns(turns, conversation_id="large-assessment")

    assessment = ConversationAssessmentService().assess(detection)

    assert assessment.finding_count == 128
    assert assessment.source_finding_count == 128
    assert assessment.repeated_behaviors[0].unique_finding_count == 128
    assert len(assessment.repeated_behaviors[0].affected_turn_ids) == 128


def test_empty_or_malformed_inputs_report_processing_error() -> None:
    assessment = ConversationAssessmentService().assess([], [object()])

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.review_priority is ReviewPriority.HIGH
    assert assessment.malformed_verification_result_count == 1
    assert "no_detection_results" in assessment.reason_codes
    assert "malformed_verification_result" in assessment.reason_codes


def test_malformed_finding_is_reported_without_marking_assessment_successful() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    malformed_finding = detection.findings[0].model_copy(update={"turn_id": None})
    malformed_result = detection.model_copy(update={"findings": (malformed_finding,)})

    assessment = ConversationAssessmentService().assess(malformed_result)

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.source_finding_count == 1
    assert assessment.malformed_finding_count == 1
    assert assessment.finding_count == 0
    assert "malformed_finding" in assessment.reason_codes


def test_unmatched_verification_report_is_explicitly_preserved() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    report = EvidenceVerificationService().verify(
        detection.findings[0],
        detect_turns(
            [("different-turn", 0, "agent", "I guarantee your loan will be approved.")]
        )[0],
        PolicyRegistry.load(),
    )
    orphan = report.model_copy(update={"finding_id": "finding_" + ("0" * 32)})

    assessment = ConversationAssessmentService().assess(detection, [orphan])

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.unmatched_verification_result_ids == (orphan.finding_id,)
    assert assessment.finding_count == 1
    assert "orphan_verification_result" in assessment.reason_codes


def test_unknown_policy_is_retained_without_trusting_reported_severity() -> None:
    _, detection = detect_turns(
        [("turn-1", 0, "agent", "I guarantee your loan will be approved.")]
    )
    unknown_finding = detection.findings[0].model_copy(
        update={"policy_id": "unknown.policy", "policy_version": "1.0"}
    )
    unknown_result = detection.model_copy(update={"findings": (unknown_finding,)})

    assessment = ConversationAssessmentService().assess(unknown_result)

    assert assessment.status is AssessmentStatus.PROCESSING_ERROR
    assert assessment.finding_count == 1
    assert assessment.finding_references[0].policy_reference_status is (
        PolicyReferenceStatus.UNKNOWN_POLICY
    )
    assert assessment.finding_references[0].policy_severity is None
    assert assessment.severity_counts[0].severity is None
