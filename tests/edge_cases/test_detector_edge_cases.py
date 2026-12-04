"""Edge tests for normalized offsets and bounded deterministic matching."""

import pytest
from pydantic import ValidationError

from voiceguard.detectors.models import Finding
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript


def ingest(text: str, role: str = "agent"):
    return ingest_transcript(
        {
            "conversation_id": "detector-edge",
            "turns": [
                {
                    "turn_id": "turn-edge",
                    "turn_index": 0,
                    "speaker_role": role,
                    "text": text,
                }
            ],
        }
    )


def test_empty_turn_is_rejected_before_detection() -> None:
    with pytest.raises(ValidationError):
        ingest(" \r\n ")


def test_maximum_bounded_long_turn_keeps_evidence_offsets_valid() -> None:
    prefix = "A neutral financial conversation. " * 900
    ingestion = ingest(prefix + "I guarantee your loan will be approved.")
    result = DeterministicDetectionService().detect(
        ingestion
    )
    finding = next(
        item for item in result.findings if item.policy_id == "financial.guaranteed_outcome"
    )
    normalized_text = ingestion.normalized_transcript.turns[0].text

    assert normalized_text[finding.evidence_start : finding.evidence_end] == finding.evidence_text
    assert finding.evidence_start >= len(prefix)


def test_unicode_nfc_and_multibyte_prefix_preserve_codepoint_offsets() -> None:
    ingestion = ingest("🙂 Café e\u0301. YOUR LOAN APPROVAL IS GUARANTEED!")
    result = DeterministicDetectionService().detect(ingestion)
    finding = next(
        item for item in result.findings if item.policy_id == "financial.guaranteed_outcome"
    )
    normalized_text = ingestion.normalized_transcript.turns[0].text

    assert normalized_text[finding.evidence_start : finding.evidence_end] == finding.evidence_text
    assert "e\u0301" not in normalized_text


def test_repeated_matches_produce_separate_evidence_spans() -> None:
    result = DeterministicDetectionService().detect(
        ingest(
            "I guarantee your loan will be approved. "
            "I guarantee your investment return."
        )
    )
    findings = [
        item for item in result.findings if item.policy_id == "financial.guaranteed_outcome"
    ]

    assert len(findings) == 2
    assert findings[0].evidence_start < findings[1].evidence_start


def test_invalid_finding_span_or_evidence_hash_is_rejected() -> None:
    result = DeterministicDetectionService().detect(
        ingest("I guarantee your loan will be approved.")
    )
    valid = result.findings[0].model_dump(mode="python")

    bad_offsets = dict(valid)
    bad_offsets["evidence_end"] = bad_offsets["evidence_start"]
    with pytest.raises(ValidationError):
        Finding.model_validate(bad_offsets)

    bad_hash = dict(valid)
    bad_hash["evidence_sha256"] = "0" * 64
    with pytest.raises(ValidationError):
        Finding.model_validate(bad_hash)
