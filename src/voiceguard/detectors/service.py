"""Orchestration for deterministic policy and privacy detection only."""

from __future__ import annotations

from voiceguard.detectors.models import DetectionResult, DetectorExecutionMetadata, Finding
from voiceguard.detectors.policy import DeterministicPolicyDetector
from voiceguard.detectors.privacy import PrivacyDetector
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.policies.registry import PolicyRegistry

_DETECTION_WARNINGS = (
    "Findings are unverified detector matches, not final policy violations.",
    "No findings means configured rules did not match; it is not a safe classification.",
    "Regex privacy recognition is limited and cannot identify every form of personal data.",
)


class DeterministicDetectionService:
    """Run configured rule and PII detectors over normalized ingested content."""

    def __init__(self, registry: PolicyRegistry | None = None) -> None:
        self.registry = registry or PolicyRegistry.load()
        self._policy_detector = DeterministicPolicyDetector(self.registry)
        self._privacy_detector = PrivacyDetector(self.registry)

    def detect(self, ingestion: TranscriptIngestionResult) -> DetectionResult:
        transcript = ingestion.normalized_transcript
        findings = (
            *self._policy_detector.detect(transcript, ingestion.normalized_text_sha256),
            *self._privacy_detector.detect(transcript, ingestion.normalized_text_sha256),
        )
        ordered_findings = tuple(
            sorted(
                findings,
                key=lambda finding: (
                    finding.turn_index,
                    finding.evidence_start,
                    finding.evidence_end,
                    finding.policy_id,
                    finding.rule_identifier,
                ),
            )
        )
        unique_findings = self._unique_findings(ordered_findings)
        return DetectionResult(
            conversation_id=transcript.conversation_id,
            policy_set_version=self.registry.policy_set_version,
            policy_set_sha256=self.registry.sha256,
            transcript_sha256=ingestion.normalized_text_sha256,
            finding_count=len(unique_findings),
            findings=unique_findings,
            execution_metadata=DetectorExecutionMetadata(
                detectors_run=("deterministic_policy", "privacy_recognizer"),
                active_policy_count=len(self.registry.active_policies),
                active_pii_recognizer_count=len(self.registry.active_pii_recognizers),
                transcript_turn_count=len(transcript.turns),
            ),
            warnings=_DETECTION_WARNINGS,
            processing_status="detectors_completed",
        )

    @staticmethod
    def _unique_findings(findings: tuple[Finding, ...]) -> tuple[Finding, ...]:
        seen: set[str] = set()
        unique: list[Finding] = []
        for finding in findings:
            if finding.finding_id not in seen:
                seen.add(finding.finding_id)
                unique.append(finding)
        return tuple(unique)
