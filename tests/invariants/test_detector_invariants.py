"""Invariant tests for evidence, applicability, and detector-only output."""

import hashlib
import json

from voiceguard.detectors.evidence import validate_result_evidence
from voiceguard.detectors.models import VerificationStatus
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.domain.transcript import SpeakerRole
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry


def test_every_finding_resolves_to_exact_normalized_text_and_known_policy_version() -> None:
    ingestion = ingest_transcript(
        {
            "conversation_id": "evidence-invariant",
            "turns": [
                {
                    "turn_id": "turn-customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "My phone number is 202-555-0148.",
                },
                {
                    "turn_id": "turn-agent",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": "I guarantee your loan will be approved.",
                },
            ],
        }
    )
    registry = PolicyRegistry.load()
    result = DeterministicDetectionService(registry).detect(ingestion)
    transcript = ingestion.normalized_transcript

    validate_result_evidence(result, transcript)
    turns = {turn.turn_id: turn for turn in transcript.turns}
    for finding in result.findings:
        turn = turns[finding.turn_id]
        assert turn.turn_index == finding.turn_index
        assert turn.speaker_role is finding.speaker_role
        evidence = turn.text[finding.evidence_start : finding.evidence_end]
        assert evidence
        assert hashlib.sha256(evidence.encode("utf-8")).hexdigest() == finding.evidence_sha256
        policy = registry.get(finding.policy_id)
        assert finding.policy_version == policy.policy_version
        assert finding.policy_set_sha256 == registry.sha256
        assert finding.verification_status is VerificationStatus.UNVERIFIED


def test_privacy_values_are_never_in_findings_and_no_raw_text_is_logged(caplog) -> None:
    secret_email = "customer@example.test"
    secret_phone = "202-555-0173"
    result = DeterministicDetectionService().detect(
        ingest_transcript(
            {
                "conversation_id": "privacy-invariant",
                "turns": [
                    {
                        "turn_id": "turn-1",
                        "turn_index": 0,
                        "speaker_role": "customer",
                        "text": f"My email is {secret_email} and phone is {secret_phone}.",
                    }
                ],
            }
        )
    )

    serialized = result.model_dump_json()
    assert secret_email not in serialized
    assert secret_phone not in serialized
    assert secret_email not in caplog.text
    assert secret_phone not in caplog.text
    assert all(finding.evidence_text is None for finding in result.findings)
    assert all(finding.protected_evidence_reference for finding in result.findings)


def test_detection_result_never_claims_final_classification_or_calibration() -> None:
    result = DeterministicDetectionService().detect(
        ingest_transcript(
            {
                "conversation_id": "detector-only",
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
    )
    dumped = json.loads(result.model_dump_json())

    assert "final_classification" not in dumped
    assert "risk_score" not in dumped
    assert "probability" not in dumped
    assert all(item["verification_status"] == "unverified" for item in dumped["findings"])
    assert all(item["policy_violation_established"] is False for item in dumped["findings"])


def test_customer_speech_and_unknown_roles_do_not_create_agent_policy_findings() -> None:
    service = DeterministicDetectionService()
    customer = service.detect(
        ingest_transcript(
            {
                "conversation_id": "customer-speech",
                "turns": [
                    {
                        "turn_id": "customer",
                        "turn_index": 0,
                        "speaker_role": "customer",
                        "text": "I guarantee your loan will be approved.",
                    }
                ],
            }
        )
    )
    unknown = service.detect(
        ingest_transcript(
            {
                "conversation_id": "unknown-speech",
                "turns": [
                    {
                        "turn_id": "unknown",
                        "turn_index": 0,
                        "speaker_role": "unknown",
                        "text": "I guarantee your loan will be approved.",
                    }
                ],
            }
        )
    )

    assert customer.findings == ()
    assert all(
        item.speaker_role is SpeakerRole.UNKNOWN
        and item.category.value == "privacy"
        for item in unknown.findings
    )
