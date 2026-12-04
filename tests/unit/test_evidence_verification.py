"""Unit tests for structural evidence verification."""

from __future__ import annotations

from collections.abc import Mapping

from voiceguard.detectors.models import VerificationStatus
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.verification.models import VerificationCheckName
from voiceguard.verification.service import (
    EvidenceVerificationService,
    ProtectedEvidenceUnavailable,
)


class MappingResolver:
    def __init__(self, values: Mapping[str, str] | None = None, *, fail: bool = False):
        self.values = values or {}
        self.fail = fail

    def resolve(self, reference: str) -> str | None:
        if self.fail:
            raise ProtectedEvidenceUnavailable
        return self.values.get(reference)


def ingest(text: str, *, role: str = "agent", conversation_id: str = "verify-unit"):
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


def detect_one(ingestion):
    result = DeterministicDetectionService().detect(ingestion)
    return next(
        finding
        for finding in result.findings
        if finding.policy_id == "financial.guaranteed_outcome"
    )


def test_plaintext_finding_is_structurally_verified_without_semantic_promotion() -> None:
    ingestion = ingest("I guarantee your loan will be approved.")
    finding = detect_one(ingestion)
    original_transcript = ingestion.normalized_transcript.model_dump(mode="json")

    result = EvidenceVerificationService().verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
    )

    assert result.outcome is VerificationStatus.VERIFIED
    assert result.policy_violation_established is False
    assert result.verification_scope == "structural_evidence_only"
    assert all(check.status is VerificationStatus.VERIFIED for check in result.checks)
    assert finding.verification_status is VerificationStatus.UNVERIFIED
    assert finding.policy_violation_established is False
    assert ingestion.normalized_transcript.model_dump(mode="json") == original_transcript


def test_unicode_offsets_use_normalized_character_positions() -> None:
    ingestion = ingest("🙂 Café e\u0301. YOUR LOAN APPROVAL IS GUARANTEED!")
    finding = detect_one(ingestion)

    result = EvidenceVerificationService().verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
    )

    assert result.outcome is VerificationStatus.VERIFIED
    assert finding.evidence_text == "YOUR LOAN APPROVAL IS GUARANTEED"


def test_protected_evidence_is_verified_without_returning_its_value() -> None:
    pii_ingestion = ingest(
        "My phone number is 202-555-0182.",
        role="customer",
    )
    detection = DeterministicDetectionService().detect(pii_ingestion)
    finding = detection.findings[0]
    evidence = pii_ingestion.normalized_transcript.turns[0].text[
        finding.evidence_start : finding.evidence_end
    ]
    resolver = MappingResolver({finding.protected_evidence_reference: evidence})

    result = EvidenceVerificationService().verify(
        finding,
        pii_ingestion,
        PolicyRegistry.load(),
        protected_evidence_resolver=resolver,
    )

    assert result.outcome is VerificationStatus.VERIFIED
    assert "202-555-0182" not in result.model_dump_json()
    assert "202-555-0182" not in repr(result)


def test_contextual_privacy_findings_use_the_registered_recognizer() -> None:
    repeated_ingestion = ingest_transcript(
        {
            "conversation_id": "verify-repeated-pii",
            "turns": [
                {
                    "turn_id": "customer-turn",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": "My phone number is 202-555-0182.",
                },
                {
                    "turn_id": "agent-turn",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": "I repeated your phone number: 202-555-0182.",
                },
            ],
        }
    )
    third_party_ingestion = ingest(
        "My sister's email is sibling@example.test.",
        role="agent",
        conversation_id="verify-third-party-pii",
    )
    detector = DeterministicDetectionService()
    registry = PolicyRegistry.load()
    verifier = EvidenceVerificationService()

    for ingestion, expected_policy in (
        (repeated_ingestion, "privacy.agent_repeats_customer_pii"),
        (third_party_ingestion, "privacy.third_party_disclosure"),
    ):
        finding = next(
            item
            for item in detector.detect(ingestion).findings
            if item.policy_id == expected_policy
        )
        turn = next(
            item
            for item in ingestion.normalized_transcript.turns
            if item.turn_id == finding.turn_id
        )
        evidence = turn.text[finding.evidence_start : finding.evidence_end]
        result = verifier.verify(
            finding,
            ingestion,
            registry,
            protected_evidence_resolver=MappingResolver(
                {finding.protected_evidence_reference: evidence}
            ),
        )

        assert result.outcome is VerificationStatus.VERIFIED
        assert expected_policy not in result.model_dump_json()
        assert evidence not in result.model_dump_json()


def test_missing_or_inaccessible_protected_payload_is_unverified() -> None:
    ingestion = ingest("My phone number is 202-555-0182.", role="customer")
    finding = DeterministicDetectionService().detect(ingestion).findings[0]
    service = EvidenceVerificationService()

    missing = service.verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
        protected_evidence_resolver=MappingResolver(),
    )
    inaccessible = service.verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
        protected_evidence_resolver=MappingResolver(fail=True),
    )

    class DeniedResolver:
        def resolve(self, reference: str) -> str | None:
            _ = reference
            raise PermissionError("protected evidence access denied")

    denied = service.verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
        protected_evidence_resolver=DeniedResolver(),
    )

    assert missing.outcome is VerificationStatus.UNVERIFIED
    assert inaccessible.outcome is VerificationStatus.UNVERIFIED
    assert denied.outcome is VerificationStatus.UNVERIFIED
    assert any(check.reason_code == "protected_payload_missing" for check in missing.checks)
    assert any(
        check.reason_code == "protected_payload_unavailable" for check in inaccessible.checks
    )


def test_plaintext_pii_in_protected_payload_mismatch_is_not_returned() -> None:
    ingestion = ingest("My phone number is 202-555-0182.", role="customer")
    finding = DeterministicDetectionService().detect(ingestion).findings[0]
    resolver = MappingResolver({finding.protected_evidence_reference: "202-555-0199"})

    result = EvidenceVerificationService().verify(
        finding,
        ingestion,
        PolicyRegistry.load(),
        protected_evidence_resolver=resolver,
    )

    assert result.outcome is VerificationStatus.CONTRADICTED
    assert "202-555-0182" not in result.model_dump_json()
    assert "202-555-0199" not in result.model_dump_json()


def test_verification_is_idempotent_for_identical_inputs_and_duplicate_requests() -> None:
    ingestion = ingest("I guarantee your loan will be approved.")
    finding = detect_one(ingestion)
    service = EvidenceVerificationService()
    registry = PolicyRegistry.load()

    first = service.verify(finding, ingestion, registry)
    repeated = service.verify(finding, ingestion, registry)
    duplicate_requests = (
        service.verify(finding, ingestion, registry),
        service.verify(finding, ingestion, registry),
    )

    assert first.model_dump(mode="json") == repeated.model_dump(mode="json")
    assert duplicate_requests[0] == duplicate_requests[1]
    assert any(
        check.name is VerificationCheckName.CONFIGURED_SCOPE
        and check.reason_code == "configured_detector_reproduced_finding"
        for check in first.checks
    )
