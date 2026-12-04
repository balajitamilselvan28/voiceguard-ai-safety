"""Normalized transcript span validation and protected finding construction."""

from __future__ import annotations

import hashlib
import json

from voiceguard.detectors.models import (
    ApplicabilityStatus,
    DataSubject,
    DetectionResult,
    Finding,
    VerificationStatus,
)
from voiceguard.domain.hashing import evidence_sha256
from voiceguard.domain.transcript import Transcript, TranscriptTurn
from voiceguard.ingestion.service import normalized_text_sha256
from voiceguard.policies.models import PiiType, PolicyDefinition, Severity
from voiceguard.policies.registry import PolicyRegistry


def protected_span_reference(
    conversation_id: str,
    turn_id: str,
    start: int,
    end: int,
) -> str:
    """Return an opaque locator, leaving sensitive evidence in protected transcript storage."""
    location = json.dumps(
        [conversation_id, turn_id, start, end],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"protected-transcript-span:v1:{hashlib.sha256(location).hexdigest()}"


def create_finding(
    *,
    registry: PolicyRegistry,
    policy: PolicyDefinition,
    transcript: Transcript,
    transcript_sha256: str,
    turn: TranscriptTurn,
    start: int,
    end: int,
    rule_identifier: str,
    detector_type: str,
    detection_basis: str,
    applicability_status: ApplicabilityStatus,
    explanation: str,
    protect_evidence: bool = False,
    pii_type: PiiType | None = None,
    data_subject: DataSubject | None = None,
    repeats_customer_pii: bool | None = None,
    severity_override: Severity | None = None,
    model_raw_score: float | None = None,
    model_predicted_class: str | None = None,
    model_version: str | None = None,
    model_sha256: str | None = None,
) -> Finding:
    """Build a finding only when its offsets point to a non-empty normalized span."""
    if start < 0 or end <= start or end > len(turn.text):
        raise ValueError("detector produced an invalid normalized-text evidence span")
    evidence = turn.text[start:end]
    evidence_digest = evidence_sha256(evidence)
    identity = json.dumps(
        [
            transcript.conversation_id,
            policy.policy_id,
            policy.policy_version,
            registry.policy_set_version,
            registry.sha256,
            transcript_sha256,
            rule_identifier,
            model_version,
            model_sha256,
            turn.turn_id,
            start,
            end,
            evidence_digest,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    finding_id = f"finding_{hashlib.sha256(identity).hexdigest()[:32]}"
    return Finding(
        finding_id=finding_id,
        conversation_id=transcript.conversation_id,
        turn_id=turn.turn_id,
        turn_index=turn.turn_index,
        speaker_role=turn.speaker_role,
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        policy_set_version=registry.policy_set_version,
        policy_set_sha256=registry.sha256,
        transcript_sha256=transcript_sha256,
        category=policy.category,
        severity=severity_override or policy.severity,
        detector_type=detector_type,
        detection_basis=detection_basis,
        rule_identifier=rule_identifier,
        evidence_start=start,
        evidence_end=end,
        evidence_text=None if protect_evidence else evidence,
        protected_evidence_reference=(
            protected_span_reference(
                transcript.conversation_id,
                turn.turn_id,
                start,
                end,
            )
            if protect_evidence
            else None
        ),
        evidence_sha256=evidence_digest,
        verification_status=VerificationStatus.UNVERIFIED,
        applicability_status=applicability_status,
        detection_explanation=explanation,
        pii_type=pii_type,
        data_subject=data_subject,
        repeats_customer_pii=repeats_customer_pii,
        model_raw_score=model_raw_score,
        model_predicted_class=model_predicted_class,
        model_version=model_version,
        model_sha256=model_sha256,
        policy_violation_established=False,
    )


def validate_result_evidence(result: DetectionResult, transcript: Transcript) -> None:
    """Raise if any finding no longer resolves to the normalized source span."""
    source_hash = normalized_text_sha256(transcript)
    if result.transcript_sha256 != source_hash:
        raise ValueError("detection result transcript hash does not match supplied transcript")
    turns = {turn.turn_id: turn for turn in transcript.turns}
    for finding in result.findings:
        if finding.transcript_sha256 != source_hash:
            raise ValueError("finding transcript hash does not match supplied transcript")
        turn = turns.get(finding.turn_id)
        if turn is None or turn.turn_index != finding.turn_index:
            raise ValueError("finding references a turn outside the supplied transcript")
        if finding.evidence_end > len(turn.text):
            raise ValueError("finding evidence end offset exceeds normalized turn text")
        evidence = turn.text[finding.evidence_start : finding.evidence_end]
        if evidence_sha256(evidence) != finding.evidence_sha256:
            raise ValueError("finding evidence hash does not match normalized transcript span")
        if finding.evidence_text is not None and finding.evidence_text != evidence:
            raise ValueError("finding evidence text does not match normalized transcript span")
        if finding.protected_evidence_reference is not None:
            expected_reference = protected_span_reference(
                finding.conversation_id,
                finding.turn_id,
                finding.evidence_start,
                finding.evidence_end,
            )
            if finding.protected_evidence_reference != expected_reference:
                raise ValueError("protected evidence reference does not match its transcript span")
