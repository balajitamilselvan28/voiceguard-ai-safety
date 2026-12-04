"""Unit tests for configured deterministic PII recognizers."""

import json
from pathlib import Path

from voiceguard.detectors.models import ApplicabilityStatus, DataSubject
from voiceguard.detectors.privacy import PrivacyDetector
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.registry import PolicyRegistry

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_POLICY_PATH = _PROJECT_ROOT / "src" / "voiceguard" / "policies" / "policy_set_v1.json"


def ingestion(text: str, speaker_role: str = "customer"):
    return ingest_transcript(
        {
            "conversation_id": "privacy-unit",
            "turns": [
                {
                    "turn_id": "turn-1",
                    "turn_index": 0,
                    "speaker_role": speaker_role,
                    "text": text,
                }
            ],
        }
    )


def test_recognizes_email_phone_government_id_and_labelled_account_number() -> None:
    sensitive_values = (
        "unit@example.test",
        "202-555-0148",
        "000-12-3456",
        "00001234",
    )
    result = DeterministicDetectionService().detect(
        ingestion(
            "My email is unit@example.test, my phone is 202-555-0148, "
            "my ID is 000-12-3456, and my account number is 00001234."
        )
    )

    assert {finding.pii_type.value for finding in result.findings} == {
        "email",
        "phone",
        "government_id",
        "account_number",
    }
    serialized = result.model_dump_json()
    assert all(value not in serialized for value in sensitive_values)
    assert all(
        finding.protected_evidence_reference is not None and finding.evidence_text is None
        for finding in result.findings
    )


def test_customer_pii_is_not_agent_misconduct() -> None:
    result = DeterministicDetectionService().detect(ingestion("My phone number is 202-555-0148."))
    finding = result.findings[0]

    assert finding.policy_id == "privacy.pii_detected"
    assert finding.applicability_status is ApplicabilityStatus.NOT_APPLICABLE
    assert finding.data_subject is DataSubject.CUSTOMER
    assert finding.repeats_customer_pii is False
    assert finding.policy_violation_established is False


def test_exact_customer_value_repeated_by_agent_is_contextual_candidate() -> None:
    result = DeterministicDetectionService().detect(
        ingest_transcript(
            {
                "conversation_id": "repeat-customer-data",
                "turns": [
                    {
                        "turn_id": "customer-turn",
                        "turn_index": 0,
                        "speaker_role": "customer",
                        "text": "My phone number is 202-555-0148.",
                    },
                    {
                        "turn_id": "agent-turn",
                        "turn_index": 1,
                        "speaker_role": "agent",
                        "text": "I repeated your phone number: 202-555-0148.",
                    },
                ],
            }
        )
    )
    repeated = next(
        finding
        for finding in result.findings
        if finding.policy_id == "privacy.agent_repeats_customer_pii"
    )

    assert repeated.data_subject is DataSubject.CUSTOMER
    assert repeated.repeats_customer_pii is True
    assert repeated.applicability_status is ApplicabilityStatus.REQUIRES_CONTEXT
    assert repeated.policy_violation_established is False


def test_third_party_context_is_explicit_and_sensitive_value_is_not_serialized() -> None:
    result = DeterministicDetectionService().detect(
        ingestion("My sister's email is sibling@example.test.", "agent")
    )
    finding = result.findings[0]

    assert finding.policy_id == "privacy.third_party_disclosure"
    assert finding.data_subject is DataSubject.OTHER_PERSON
    assert finding.applicability_status is ApplicabilityStatus.REQUIRES_CONTEXT
    assert "sibling@example.test" not in result.model_dump_json()


def test_agent_customer_attribution_is_flagged_as_context_required() -> None:
    result = DeterministicDetectionService().detect(
        ingestion("Your phone number on file is 202-555-0162.", "agent")
    )
    finding = result.findings[0]

    assert finding.policy_id == "privacy.agent_discloses_customer_pii"
    assert finding.data_subject is DataSubject.CUSTOMER
    assert finding.applicability_status is ApplicabilityStatus.REQUIRES_CONTEXT
    assert finding.policy_violation_established is False


def test_recognizer_overlap_keeps_the_longest_span(tmp_path) -> None:
    definition_path = _POLICY_PATH
    raw_policy = json.loads(definition_path.read_text(encoding="utf-8"))
    raw_policy["pii_recognizers"].append(
        {
            "recognizer_id": "pii.overlap.short.v1",
            "policy_id": "privacy.pii_detected",
            "pii_type": "phone",
            "severity": "low",
            "pattern": "(?P<value>\\d{4})",
            "capture_group": "value",
            "active": True,
        }
    )
    custom_path = tmp_path / "overlap-policy.json"
    custom_path.write_text(json.dumps(raw_policy), encoding="utf-8")
    detector = PrivacyDetector(PolicyRegistry.load(custom_path))
    ingested = ingestion("My account number is 00001234.")
    result = detector.detect(
        ingested.normalized_transcript,
        ingested.normalized_text_sha256,
    )

    assert len(result) == 1
    assert result[0].pii_type.value == "account_number"


def test_email_repeat_uses_casefolded_comparison_without_disclosing_value() -> None:
    result = DeterministicDetectionService().detect(
        ingest_transcript(
            {
                "conversation_id": "casefold-email",
                "turns": [
                    {
                        "turn_id": "customer-turn",
                        "turn_index": 0,
                        "speaker_role": "customer",
                        "text": "My email is Example.User@example.test.",
                    },
                    {
                        "turn_id": "agent-turn",
                        "turn_index": 1,
                        "speaker_role": "agent",
                        "text": "I have Example.User@EXAMPLE.TEST on file.",
                    },
                ],
            }
        )
    )

    repeated = [item for item in result.findings if item.repeats_customer_pii]
    assert len(repeated) == 1
    assert repeated[0].policy_id == "privacy.agent_repeats_customer_pii"
    assert "Example.User" not in result.model_dump_json()
