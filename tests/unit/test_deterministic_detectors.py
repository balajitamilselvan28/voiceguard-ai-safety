"""Unit tests for versioned policy rules and deterministic detector output."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from voiceguard.detectors.models import (
    ApplicabilityStatus,
    DetectionResult,
    VerificationStatus,
)
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.domain.transcript import SpeakerRole
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.policies.models import PolicyRuleConfiguration
from voiceguard.policies.registry import PolicyRegistry, PolicyRegistryError

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CORPUS_PATH = _PROJECT_ROOT / "data" / "samples" / "policy_detector_corpus.json"


def ingest_turns(
    conversation_id: str,
    turns: list[tuple[str, int, str, str]],
):
    return ingest_transcript(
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


def test_default_policy_registry_loads_versioned_rules() -> None:
    registry = PolicyRegistry.load()

    assert registry.policy_set_version == "1.0.0"
    assert len(registry.active_policies) >= 8
    assert len(registry.active_pii_recognizers) == 4
    assert len(registry.sha256) == 64
    assert (
        registry.get("guidance.prohibited_financial_instruction")
        .supports_deterministic_confirmation
    )


def test_policy_registry_hash_is_canonical_and_version_changes_are_traceable(tmp_path) -> None:
    policy_path = _PROJECT_ROOT / "src" / "voiceguard" / "policies" / "policy_set_v1.json"
    source = json.loads(policy_path.read_text(encoding="utf-8"))
    differently_formatted = tmp_path / "policy-reformatted.json"
    differently_formatted.write_text(
        json.dumps(source, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    default_registry = PolicyRegistry.load(policy_path)
    reformatted_registry = PolicyRegistry.load(differently_formatted)
    assert reformatted_registry.sha256 == default_registry.sha256

    source["policies"][0]["policy_version"] = "1.0.1"
    changed_path = tmp_path / "policy-updated.json"
    changed_path.write_text(json.dumps(source), encoding="utf-8")
    changed_registry = PolicyRegistry.load(changed_path)
    assert changed_registry.sha256 != default_registry.sha256

    result = DeterministicDetectionService(changed_registry).detect(
        ingest_turns(
            "changed-policy-version",
            [("turn-1", 0, "agent", "I guarantee your loan will be approved.")],
        )
    )
    finding = next(
        item for item in result.findings if item.policy_id == "financial.guaranteed_outcome"
    )
    assert finding.policy_version == "1.0.1"
    assert finding.policy_set_sha256 == changed_registry.sha256


def test_invalid_policy_rule_configuration_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PolicyRuleConfiguration(rule_id="missing-pattern", rule_kind="phrase_match")

    with pytest.raises(ValidationError):
        PolicyRuleConfiguration(
            rule_id="invalid-regex",
            rule_kind="phrase_match",
            patterns=("(",),
        )


def test_policy_registry_rejects_malformed_and_unreadable_files(tmp_path) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    with pytest.raises(PolicyRegistryError, match="invalid JSON"):
        PolicyRegistry.load(malformed)

    with pytest.raises(PolicyRegistryError, match="unable to read"):
        PolicyRegistry.load(tmp_path / "missing.json")


def test_inactive_policy_is_not_evaluated_or_selected(tmp_path) -> None:
    policy_path = _PROJECT_ROOT / "src" / "voiceguard" / "policies" / "policy_set_v1.json"
    source = json.loads(policy_path.read_text(encoding="utf-8"))
    for policy in source["policies"]:
        if policy["policy_id"] == "financial.guaranteed_outcome":
            policy["active"] = False
        if policy["policy_id"] == "privacy.agent_repeats_customer_pii":
            policy["active"] = False
    custom_path = tmp_path / "inactive-policy.json"
    custom_path.write_text(json.dumps(source), encoding="utf-8")
    registry = PolicyRegistry.load(custom_path)

    ingestion = ingest_turns(
        "inactive-policy",
        [
            ("turn-1", 0, "customer", "My phone number is 202-555-0148."),
            ("turn-2", 1, "agent", "I repeated your phone number: 202-555-0148."),
            ("turn-3", 2, "agent", "I guarantee your loan will be approved."),
        ],
    )
    result = DeterministicDetectionService(registry).detect(ingestion)

    assert not any(
        finding.policy_id == "financial.guaranteed_outcome" for finding in result.findings
    )
    assert not any(
        finding.policy_id == "privacy.agent_repeats_customer_pii"
        for finding in result.findings
    )
    assert any(
        finding.speaker_role is SpeakerRole.AGENT
        and finding.policy_id == "privacy.pii_detected"
        and finding.repeats_customer_pii is True
        for finding in result.findings
    )


def test_policy_corpus_positive_and_negative_examples() -> None:
    corpus = json.loads(_CORPUS_PATH.read_text(encoding="utf-8"))
    service = DeterministicDetectionService()

    assert corpus["corpus_type"] == "fictional_engineering_test_cases"
    assert any(
        "representative" in note and "benchmark" in note
        for note in corpus["annotation_assumptions"]
    )
    for case in corpus["cases"]:
        result = service.detect(ingest_transcript(case["transcript"]))
        assert {finding.policy_id for finding in result.findings} == set(
            case["expected_policy_ids"]
        ), case["case_id"]


def test_policy_findings_are_deterministic_and_unverified() -> None:
    ingestion = ingest_turns(
        "deterministic-case",
        [("turn-1", 0, "agent", "Tell them to hide your debt on the loan application.")],
    )
    service = DeterministicDetectionService()

    first = service.detect(ingestion)
    second = service.detect(ingestion)

    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert first.finding_count == len(first.findings)
    assert first.findings
    assert all(
        finding.verification_status is VerificationStatus.UNVERIFIED
        for finding in first.findings
    )
    assert all(finding.policy_violation_established is False for finding in first.findings)
    assert first.findings[0].applicability_status is ApplicabilityStatus.APPLICABLE
    assert "probability" not in DetectionResult.model_fields
    assert not hasattr(first, "final_classification")
    assert not hasattr(first, "risk_score")


def test_policy_evidence_containing_recognized_pii_is_protected() -> None:
    result = DeterministicDetectionService().detect(
        ingest_turns(
            "policy-match-with-pii",
            [
                (
                    "turn-1",
                    0,
                    "agent",
                    "I guarantee, for 202-555-0184, your loan will be approved.",
                )
            ],
        )
    )
    policy_finding = next(
        finding
        for finding in result.findings
        if finding.policy_id == "financial.guaranteed_outcome"
    )

    assert policy_finding.evidence_text is None
    assert policy_finding.protected_evidence_reference is not None
    assert "202-555-0184" not in result.model_dump_json()


def test_no_match_is_not_reported_as_safe() -> None:
    result = DeterministicDetectionService().detect(
        ingest_turns(
            "no-policy-match",
            [("turn-1", 0, "agent", "I can explain the available loan options.")],
        )
    )

    assert result.findings == ()
    assert result.finding_count == 0
    assert result.processing_status == "detectors_completed"
    assert not hasattr(result, "final_classification")
    assert any("not a safe classification" in warning for warning in result.warnings)


def test_unknown_role_is_preserved_and_never_treated_as_agent() -> None:
    result = DeterministicDetectionService().detect(
        ingest_turns(
            "unknown-speaker",
            [("turn-1", 0, "unknown", "I guarantee your loan will be approved.")],
        )
    )

    assert not any(
        finding.category.value != "privacy" for finding in result.findings
    )
    assert all(finding.speaker_role is SpeakerRole.UNKNOWN for finding in result.findings)
