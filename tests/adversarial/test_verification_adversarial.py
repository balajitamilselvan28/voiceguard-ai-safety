"""Adversarial and malformed-input cases for the evidence verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voiceguard.detectors.models import VerificationStatus
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.verification.models import VerificationCheckName
from voiceguard.verification.service import EvidenceVerificationService

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_POLICY_PATH = _PROJECT_ROOT / "src" / "voiceguard" / "policies" / "policy_set_v1.json"


def ingest(
    text: str = "I guarantee your loan will be approved.",
    *,
    role: str = "agent",
    conversation_id: str = "verify-adversarial",
):
    return ingest_transcript(
        {
            "conversation_id": conversation_id,
            "turns": [
                {
                    "turn_id": "turn-1",
                    "turn_index": 0,
                    "speaker_role": role,
                    "text": text,
                }
            ],
        }
    )


def detected_finding(ingestion):
    return DeterministicDetectionService().detect(ingestion).findings[0]


@pytest.mark.parametrize(
    ("updates", "expected_status", "check_name"),
    [
        ({"evidence_start": -1}, VerificationStatus.CONTRADICTED, VerificationCheckName.OFFSETS),
        ({"evidence_end": 10_000}, VerificationStatus.CONTRADICTED, VerificationCheckName.OFFSETS),
        (
            {"evidence_text": ""},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.EVIDENCE_REPRESENTATION,
        ),
        (
            {"evidence_text": "wrong evidence span"},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.EVIDENCE_MATCH,
        ),
        (
            {"evidence_sha256": "0" * 64},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.EVIDENCE_HASH,
        ),
        (
            {"conversation_id": "other-conversation"},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.CONVERSATION,
        ),
        ({"turn_id": "missing-turn"}, VerificationStatus.CONTRADICTED, VerificationCheckName.TURN),
        ({"turn_index": 8}, VerificationStatus.CONTRADICTED, VerificationCheckName.TURN),
        ({"speaker_role": "unknown"}, VerificationStatus.CONTRADICTED, VerificationCheckName.TURN),
        (
            {"policy_version": "9.9.9"},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.POLICY_REFERENCE,
        ),
        (
            {"policy_set_sha256": "0" * 64},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.POLICY_SET_PROVENANCE,
        ),
        (
            {"policy_set_version": "9.9.9"},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.POLICY_SET_PROVENANCE,
        ),
        (
            {"transcript_sha256": "0" * 64},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.TRANSCRIPT_PROVENANCE,
        ),
        (
            {"policy_id": "financial.missing_policy"},
            VerificationStatus.UNVERIFIED,
            VerificationCheckName.POLICY_REFERENCE,
        ),
        (
            {"detector_type": "privacy_recognizer"},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.DETECTOR_COMPATIBILITY,
        ),
        (
            {"policy_version": None},
            VerificationStatus.UNVERIFIED,
            VerificationCheckName.POLICY_REFERENCE,
        ),
        (
            {"policy_violation_established": True},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.POLICY_REFERENCE,
        ),
        (
            {"evidence_text": None},
            VerificationStatus.CONTRADICTED,
            VerificationCheckName.EVIDENCE_REPRESENTATION,
        ),
    ],
)
def test_corrupt_finding_metadata_is_never_verified(
    updates,
    expected_status,
    check_name,
) -> None:
    ingestion = ingest()
    finding = detected_finding(ingestion).model_copy(update=updates)

    result = EvidenceVerificationService().verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
    )

    assert result.outcome is expected_status
    assert (
        next(check for check in result.checks if check.name is check_name).status is expected_status
    )
    assert result.policy_violation_established is False


def test_transcript_replay_and_changed_content_are_contradicted() -> None:
    original = ingest()
    finding = detected_finding(original)
    changed = ingest("I guarantee your investment return will be approved.")

    result = EvidenceVerificationService().verify(
        finding,
        changed,
        PolicyRegistry.load(),
    )

    assert result.outcome is VerificationStatus.CONTRADICTED
    assert any(check.reason_code == "transcript_hash_mismatch" for check in result.checks)


def test_repeated_phrase_offset_replay_is_detected() -> None:
    ingestion = ingest(
        "I guarantee your loan will be approved. I guarantee your loan will be approved."
    )
    findings = DeterministicDetectionService().detect(ingestion).findings
    first, second = findings
    moved = first.model_copy(
        update={
            "evidence_start": second.evidence_start,
            "evidence_end": second.evidence_end,
            "evidence_text": second.evidence_text,
            "evidence_sha256": second.evidence_sha256,
        }
    )

    result = EvidenceVerificationService().verify(
        moved,
        ingestion,
        PolicyRegistry.load(),
    )

    assert result.outcome is VerificationStatus.CONTRADICTED
    assert any(
        check.reason_code == "finding_not_reproduced_by_configured_detector"
        for check in result.checks
    )


def test_inactive_policy_and_version_mismatch_do_not_fall_back(tmp_path) -> None:
    policy_data = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    for policy in policy_data["policies"]:
        if policy["policy_id"] == "financial.guaranteed_outcome":
            policy["active"] = False
    inactive_path = tmp_path / "inactive-policy.json"
    inactive_path.write_text(json.dumps(policy_data), encoding="utf-8")
    inactive_registry = PolicyRegistry.load(inactive_path)
    ingestion = ingest()
    finding = detected_finding(ingestion)

    inactive_result = EvidenceVerificationService().verify(
        finding,
        ingestion,
        inactive_registry,
    )

    assert inactive_result.outcome is VerificationStatus.CONTRADICTED
    assert any(check.reason_code == "policy_inactive" for check in inactive_result.checks)


def test_unknown_role_is_not_assumed_to_be_an_agent() -> None:
    ingestion = ingest("My phone number is 202-555-0182.", role="unknown")
    result = DeterministicDetectionService().detect(ingestion)
    finding = result.findings[0]
    finding_with_agent_role = finding.model_copy(update={"speaker_role": "agent"})

    verification = EvidenceVerificationService().verify(
        finding_with_agent_role,
        ingestion,
        PolicyRegistry.load(),
    )

    assert verification.outcome is VerificationStatus.CONTRADICTED
    assert any(check.reason_code == "turn_metadata_mismatch" for check in verification.checks)
