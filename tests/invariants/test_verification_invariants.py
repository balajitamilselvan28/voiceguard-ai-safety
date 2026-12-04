"""Invariant tests for structural evidence verification boundaries."""

from voiceguard.detectors.models import VerificationStatus
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.verification.models import VerificationCheckName
from voiceguard.verification.service import EvidenceVerificationService


def test_verified_findings_have_valid_source_spans_and_never_confirm_policy() -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "verification-invariants",
            "turns": [
                {
                    "turn_id": "turn-1",
                    "turn_index": 0,
                    "speaker_role": "agent",
                    "text": "🙂 I guarantee your loan will be approved.",
                }
            ],
        }
    )
    original = ingestion.normalized_transcript.model_dump(mode="json")
    findings = DeterministicDetectionService().detect(ingestion).findings
    service = EvidenceVerificationService()

    for finding in findings:
        result = service.verify(finding, ingestion, PolicyRegistry.load())
        if result.outcome is VerificationStatus.VERIFIED:
            turn = ingestion.normalized_transcript.turns[finding.turn_index]
            assert 0 <= finding.evidence_start < finding.evidence_end <= len(turn.text)
            assert turn.text[finding.evidence_start : finding.evidence_end] == finding.evidence_text
            assert result.policy_violation_established is False
        assert finding.policy_violation_established is False
        assert finding.verification_status is VerificationStatus.UNVERIFIED

    assert ingestion.normalized_transcript.model_dump(mode="json") == original


def test_hash_and_policy_provenance_mismatches_are_explicit() -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "verification-provenance",
            "turns": [
                {
                    "turn_id": "turn-1",
                    "turn_index": 0,
                    "speaker_role": "agent",
                    "text": "I guarantee your loan will be approved.",
                }
            ],
        }
    )
    finding = DeterministicDetectionService().detect(ingestion).findings[0]
    registry = PolicyRegistry.load()
    service = EvidenceVerificationService()
    changed_transcript_hash = finding.model_copy(update={"transcript_sha256": "a" * 64})
    changed_policy_version = finding.model_copy(update={"policy_version": "99.0"})

    transcript_result = service.verify(
        changed_transcript_hash,
        ingestion,
        registry,
    )
    policy_result = service.verify(changed_policy_version, ingestion, registry)

    assert transcript_result.outcome is VerificationStatus.CONTRADICTED
    assert (
        next(
            item
            for item in transcript_result.checks
            if item.name is VerificationCheckName.TRANSCRIPT_PROVENANCE
        ).status
        is VerificationStatus.CONTRADICTED
    )
    assert policy_result.outcome is VerificationStatus.CONTRADICTED
    assert (
        next(
            item
            for item in policy_result.checks
            if item.name is VerificationCheckName.POLICY_REFERENCE
        ).reason_code
        == "policy_version_mismatch"
    )


def test_unverified_contextual_absence_finding_is_anchored_to_agent_turn() -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "absence-evidence-anchor",
            "turns": [
                {
                    "turn_id": "customer-question",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "Would a variable-rate loan work for me?",
                },
                {
                    "turn_id": "agent-completion",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": "That concludes our call. Goodbye.",
                },
            ],
        }
    )
    findings = DeterministicDetectionService().detect(ingestion).findings
    finding = next(
        item for item in findings if item.policy_id == "disclosure.variable_rate_omission"
    )

    assert finding.speaker_role.value == "agent"
    assert finding.turn_id == "agent-completion"
    assert finding.verification_status is VerificationStatus.UNVERIFIED
