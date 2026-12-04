"""Read-only structural verification of deterministic detector evidence."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from voiceguard.contextual.models import (
    CONTEXTUAL_MODEL_SHA256,
    CONTEXTUAL_MODEL_VERSION,
    CONTEXTUAL_POLICY_BY_LABEL,
    ContextualDetectionOutput,
    ContextualLabel,
)
from voiceguard.detectors.evidence import evidence_sha256, protected_span_reference
from voiceguard.detectors.models import Finding, VerificationStatus
from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.domain.transcript import Transcript
from voiceguard.ingestion.normalization import normalize_text
from voiceguard.ingestion.service import normalized_text_sha256
from voiceguard.policies.models import PolicyDefinition
from voiceguard.policies.registry import PolicyRegistry, PolicyRegistryError
from voiceguard.verification.models import (
    EvidenceVerificationResult,
    VerificationCheck,
    VerificationCheckName,
)


class ProtectedEvidenceUnavailable(Exception):
    """Raised by a protected-evidence resolver when its payload cannot be read."""


class ProtectedEvidenceResolver(Protocol):
    """Narrow access interface; resolved text is consumed only inside verification."""

    def resolve(self, reference: str) -> str | None:
        """Return protected evidence for a reference, or None when it is unavailable."""


class ContextualDetector(Protocol):
    """Narrow interface used to reproduce a contextual model candidate."""

    model_version: str
    model_sha256: str

    def detect(self, ingestion: TranscriptIngestionResult) -> ContextualDetectionOutput:
        """Return predictions for the supplied normalized transcript."""


class EvidenceVerificationService:
    """Verify provenance, offsets, hashes, policy references, and deterministic scope."""

    def verify(
        self,
        finding: Finding,
        ingestion: TranscriptIngestionResult,
        registry: PolicyRegistry,
        *,
        protected_evidence_resolver: ProtectedEvidenceResolver | None = None,
        contextual_detector: ContextualDetector | None = None,
    ) -> EvidenceVerificationResult:
        """Return content-free check outcomes without mutating the finding or transcript."""
        transcript = getattr(ingestion, "normalized_transcript", None)
        if not isinstance(transcript, Transcript):
            raise TypeError("ingestion must provide a validated normalized transcript")

        checks: list[VerificationCheck] = []
        finding_id = self._optional_string(finding, "finding_id")
        conversation_id = self._optional_string(finding, "conversation_id")
        turn_id = self._optional_string(finding, "turn_id")
        supplied_transcript_hash = getattr(ingestion, "normalized_text_sha256", None)
        computed_transcript_hash = normalized_text_sha256(transcript)
        normalized_texts = all(normalize_text(item.text) == item.text for item in transcript.turns)
        finding_transcript_hash = self._optional_string(finding, "transcript_sha256")
        transcript_hash_is_consistent = (
            normalized_texts
            and isinstance(supplied_transcript_hash, str)
            and supplied_transcript_hash == computed_transcript_hash
            and finding_transcript_hash == computed_transcript_hash
        )
        self._append(
            checks,
            VerificationCheckName.CONVERSATION,
            (
                VerificationStatus.VERIFIED,
                "conversation_matches",
            )
            if conversation_id == transcript.conversation_id
            else (VerificationStatus.CONTRADICTED, "conversation_id_mismatch"),
        )

        turn = next((item for item in transcript.turns if item.turn_id == turn_id), None)
        if turn is None:
            turn_status = VerificationStatus.CONTRADICTED
            turn_reason = "turn_not_found"
        else:
            finding_turn_index = getattr(finding, "turn_index", None)
            if (
                not isinstance(finding_turn_index, int)
                or isinstance(finding_turn_index, bool)
                or finding_turn_index != turn.turn_index
                or getattr(finding, "speaker_role", None) is not turn.speaker_role
            ):
                turn_status = VerificationStatus.CONTRADICTED
                turn_reason = "turn_metadata_mismatch"
            else:
                turn_status = VerificationStatus.VERIFIED
                turn_reason = "turn_metadata_matches"
        self._append(checks, VerificationCheckName.TURN, (turn_status, turn_reason))

        start = getattr(finding, "evidence_start", None)
        end = getattr(finding, "evidence_end", None)
        valid_offsets = (
            turn is not None
            and isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(end, int)
            and not isinstance(end, bool)
            and 0 <= start < end <= len(turn.text)
        )
        self._append(
            checks,
            VerificationCheckName.OFFSETS,
            (
                (VerificationStatus.VERIFIED, "normalized_character_offsets_valid")
                if valid_offsets
                else (
                    VerificationStatus.CONTRADICTED
                    if turn is not None
                    else VerificationStatus.UNVERIFIED,
                    "invalid_or_unavailable_offsets",
                )
            ),
        )

        evidence_text = getattr(finding, "evidence_text", None)
        reference = getattr(finding, "protected_evidence_reference", None)
        representation_valid = (
            (evidence_text is not None) != (reference is not None)
            and (evidence_text is None or (isinstance(evidence_text, str) and bool(evidence_text)))
            and (reference is None or (isinstance(reference, str) and bool(reference)))
        )
        if not representation_valid:
            representation_status = VerificationStatus.CONTRADICTED
            representation_reason = "evidence_representation_invalid"
        elif evidence_text is not None and not isinstance(evidence_text, str):
            representation_status = VerificationStatus.CONTRADICTED
            representation_reason = "evidence_text_type_invalid"
        else:
            representation_status = VerificationStatus.VERIFIED
            representation_reason = "single_evidence_representation"
        self._append(
            checks,
            VerificationCheckName.EVIDENCE_REPRESENTATION,
            (representation_status, representation_reason),
        )

        source_span = turn.text[start:end] if valid_offsets and turn is not None else None
        protected_value: str | None = None
        protected_status = VerificationStatus.VERIFIED
        protected_reason = "not_protected_evidence"
        if reference is not None:
            if not isinstance(reference, str) or not reference:
                protected_status = VerificationStatus.CONTRADICTED
                protected_reason = "protected_reference_invalid"
            elif (
                not valid_offsets
                or turn is None
                or conversation_id != transcript.conversation_id
                or turn_status is not VerificationStatus.VERIFIED
                or not transcript_hash_is_consistent
            ):
                protected_status = VerificationStatus.UNVERIFIED
                protected_reason = "protected_reference_source_unavailable"
            else:
                expected_reference = protected_span_reference(
                    transcript.conversation_id,
                    turn.turn_id,
                    start,
                    end,
                )
                if reference != expected_reference:
                    protected_status = VerificationStatus.CONTRADICTED
                    protected_reason = "protected_reference_mismatch"
                elif protected_evidence_resolver is None:
                    protected_status = VerificationStatus.UNVERIFIED
                    protected_reason = "protected_resolver_unavailable"
                else:
                    try:
                        protected_value = protected_evidence_resolver.resolve(reference)
                    except (ProtectedEvidenceUnavailable, OSError):
                        protected_status = VerificationStatus.UNVERIFIED
                        protected_reason = "protected_payload_unavailable"
                    else:
                        if protected_value is None:
                            protected_status = VerificationStatus.UNVERIFIED
                            protected_reason = "protected_payload_missing"
                        elif not isinstance(protected_value, str):
                            protected_status = VerificationStatus.CONTRADICTED
                            protected_reason = "protected_payload_type_invalid"
                        else:
                            protected_status = VerificationStatus.VERIFIED
                            protected_reason = "protected_payload_resolved"
        self._append(
            checks,
            VerificationCheckName.PROTECTED_REFERENCE,
            (protected_status, protected_reason),
        )

        observed_evidence = evidence_text if evidence_text is not None else protected_value
        if source_span is None:
            evidence_match = (
                VerificationStatus.UNVERIFIED,
                "transcript_span_unavailable",
            )
        elif isinstance(observed_evidence, str) and observed_evidence == source_span:
            evidence_match = (VerificationStatus.VERIFIED, "evidence_matches_source")
        elif (
            reference is not None
            and protected_value is None
            and protected_status is VerificationStatus.UNVERIFIED
        ):
            evidence_match = (VerificationStatus.UNVERIFIED, "protected_payload_unavailable")
        else:
            evidence_match = (VerificationStatus.CONTRADICTED, "evidence_text_mismatch")
        self._append(checks, VerificationCheckName.EVIDENCE_MATCH, evidence_match)

        digest = self._optional_string(finding, "evidence_sha256")
        if source_span is None:
            evidence_hash = (VerificationStatus.UNVERIFIED, "transcript_span_unavailable")
        elif not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            evidence_hash = (VerificationStatus.CONTRADICTED, "evidence_hash_invalid")
        elif evidence_sha256(source_span) != digest:
            evidence_hash = (VerificationStatus.CONTRADICTED, "evidence_hash_mismatch")
        else:
            evidence_hash = (VerificationStatus.VERIFIED, "evidence_hash_matches_source")
        self._append(checks, VerificationCheckName.EVIDENCE_HASH, evidence_hash)

        if not normalized_texts:
            transcript_provenance = (
                VerificationStatus.CONTRADICTED,
                "transcript_is_not_normalized",
            )
        elif not isinstance(supplied_transcript_hash, str) or not isinstance(
            finding_transcript_hash,
            str,
        ):
            transcript_provenance = (
                VerificationStatus.UNVERIFIED,
                "transcript_hash_unavailable",
            )
        elif (
            supplied_transcript_hash != computed_transcript_hash
            or finding_transcript_hash != computed_transcript_hash
        ):
            transcript_provenance = (
                VerificationStatus.CONTRADICTED,
                "transcript_hash_mismatch",
            )
        else:
            transcript_provenance = (
                VerificationStatus.VERIFIED,
                "transcript_hash_matches",
            )
        self._append(
            checks,
            VerificationCheckName.TRANSCRIPT_PROVENANCE,
            transcript_provenance,
        )

        registry_version = getattr(registry, "policy_set_version", None)
        registry_hash = getattr(registry, "sha256", None)
        finding_policy_version = self._optional_string(finding, "policy_set_version")
        finding_policy_hash = self._optional_string(finding, "policy_set_sha256")
        if not all(
            isinstance(value, str)
            for value in (
                registry_version,
                registry_hash,
                finding_policy_version,
                finding_policy_hash,
            )
        ):
            policy_set_provenance = (
                VerificationStatus.UNVERIFIED,
                "policy_set_provenance_unavailable",
            )
        elif finding_policy_version != registry_version or finding_policy_hash != registry_hash:
            policy_set_provenance = (
                VerificationStatus.CONTRADICTED,
                "policy_set_provenance_mismatch",
            )
        else:
            policy_set_provenance = (
                VerificationStatus.VERIFIED,
                "policy_set_provenance_matches",
            )
        self._append(
            checks,
            VerificationCheckName.POLICY_SET_PROVENANCE,
            policy_set_provenance,
        )

        policy_id = self._optional_string(finding, "policy_id")
        policy_version = self._optional_string(finding, "policy_version")
        policy = None
        if policy_id is None:
            policy_reference = (VerificationStatus.UNVERIFIED, "policy_id_unavailable")
        else:
            try:
                policy = registry.get(policy_id)
            except PolicyRegistryError:
                policy_reference = (
                    VerificationStatus.UNVERIFIED,
                    "policy_definition_missing",
                )
            else:
                if policy_version is None:
                    policy_reference = (
                        VerificationStatus.UNVERIFIED,
                        "policy_version_unavailable",
                    )
                elif policy_version != policy.policy_version:
                    policy_reference = (
                        VerificationStatus.CONTRADICTED,
                        "policy_version_mismatch",
                    )
                elif not policy.active:
                    policy_reference = (
                        VerificationStatus.CONTRADICTED,
                        "policy_inactive",
                    )
                elif getattr(finding, "category", None) is not policy.category:
                    policy_reference = (
                        VerificationStatus.CONTRADICTED,
                        "policy_category_mismatch",
                    )
                elif getattr(finding, "policy_violation_established", False) is not False:
                    policy_reference = (
                        VerificationStatus.CONTRADICTED,
                        "semantic_violation_status_not_allowed",
                    )
                else:
                    policy_reference = (
                        VerificationStatus.VERIFIED,
                        "policy_reference_matches",
                    )
        self._append(checks, VerificationCheckName.POLICY_REFERENCE, policy_reference)

        if turn is None or policy is None:
            applicability = (VerificationStatus.UNVERIFIED, "applicability_source_unavailable")
        elif (
            getattr(finding, "speaker_role", None) is not turn.speaker_role
            or turn.speaker_role not in policy.applicable_speaker_roles
        ):
            applicability = (
                VerificationStatus.CONTRADICTED,
                "speaker_role_outside_policy_scope",
            )
        else:
            applicability = (VerificationStatus.VERIFIED, "speaker_role_in_policy_scope")
        self._append(
            checks,
            VerificationCheckName.POLICY_APPLICABILITY,
            applicability,
        )

        compatibility = self._detector_compatibility(
            finding,
            policy,
            registry,
            contextual_detector,
        )
        self._append(
            checks,
            VerificationCheckName.DETECTOR_COMPATIBILITY,
            compatibility,
        )

        provenance_ready = (
            transcript_provenance[0] is VerificationStatus.VERIFIED
            and policy_set_provenance[0] is VerificationStatus.VERIFIED
            and policy_reference[0] is VerificationStatus.VERIFIED
            and applicability[0] is VerificationStatus.VERIFIED
            and compatibility[0] is VerificationStatus.VERIFIED
            and finding_id is not None
        )
        if not provenance_ready:
            configured_scope = (
                VerificationStatus.UNVERIFIED,
                "required_provenance_or_policy_check_unavailable",
            )
        elif getattr(finding, "detector_type", None) == "contextual_model":
            if contextual_detector is None:
                configured_scope = (
                    VerificationStatus.UNVERIFIED,
                    "contextual_model_unavailable",
                )
            else:
                contextual_result = contextual_detector.detect(ingestion).detection_result
                reproduced = any(item == finding for item in contextual_result.findings)
                configured_scope = (
                    (VerificationStatus.VERIFIED, "configured_contextual_model_reproduced_finding")
                    if reproduced
                    else (
                        VerificationStatus.CONTRADICTED,
                        "finding_not_reproduced_by_configured_contextual_model",
                    )
                )
        else:
            redetected = DeterministicDetectionService(registry).detect(ingestion)
            reproduced = any(item == finding for item in redetected.findings)
            configured_scope = (
                (VerificationStatus.VERIFIED, "configured_detector_reproduced_finding")
                if reproduced
                else (
                    VerificationStatus.CONTRADICTED,
                    "finding_not_reproduced_by_configured_detector",
                )
            )
        self._append(checks, VerificationCheckName.CONFIGURED_SCOPE, configured_scope)

        outcome = self._outcome(checks)
        return EvidenceVerificationResult(
            finding_id=finding_id,
            conversation_id=conversation_id,
            outcome=outcome,
            checks=tuple(checks),
        )

    @staticmethod
    def _optional_string(value: object, field: str) -> str | None:
        candidate = getattr(value, field, None)
        return candidate if isinstance(candidate, str) else None

    @staticmethod
    def _append(
        checks: list[VerificationCheck],
        name: VerificationCheckName,
        value: tuple[VerificationStatus, str],
    ) -> None:
        checks.append(VerificationCheck(name=name, status=value[0], reason_code=value[1]))

    @staticmethod
    def _outcome(checks: Sequence[VerificationCheck]) -> VerificationStatus:
        if any(check.status is VerificationStatus.CONTRADICTED for check in checks):
            return VerificationStatus.CONTRADICTED
        if any(check.status is VerificationStatus.UNVERIFIED for check in checks):
            return VerificationStatus.UNVERIFIED
        return VerificationStatus.VERIFIED

    @staticmethod
    def _detector_compatibility(
        finding: Finding,
        policy: PolicyDefinition | None,
        registry: PolicyRegistry,
        contextual_detector: ContextualDetector | None,
    ) -> tuple[VerificationStatus, str]:
        if policy is None:
            return (VerificationStatus.UNVERIFIED, "policy_definition_unavailable")
        detector_type = getattr(finding, "detector_type", None)
        rule_identifier = getattr(finding, "rule_identifier", None)
        detection_method = getattr(policy, "detection_method", None)
        if detector_type == "contextual_model":
            try:
                predicted_class = ContextualLabel(finding.model_predicted_class)
            except ValueError:
                return (VerificationStatus.CONTRADICTED, "contextual_model_class_invalid")
            if (
                finding.model_version != CONTEXTUAL_MODEL_VERSION
                or finding.model_sha256 != CONTEXTUAL_MODEL_SHA256
                or finding.policy_id != CONTEXTUAL_POLICY_BY_LABEL[predicted_class]
                or finding.category.value != predicted_class.value
                or finding.severity is not policy.severity
                or rule_identifier != f"contextual_{predicted_class.value}"
                or detection_method != "deterministic_rule"
            ):
                return (
                    VerificationStatus.CONTRADICTED,
                    "contextual_model_policy_mapping_mismatch",
                )
            if contextual_detector is None:
                return (VerificationStatus.UNVERIFIED, "contextual_model_unavailable")
            if (
                contextual_detector.model_version != finding.model_version
                or contextual_detector.model_sha256 != finding.model_sha256
            ):
                return (VerificationStatus.CONTRADICTED, "contextual_model_version_mismatch")
            return (VerificationStatus.VERIFIED, "contextual_model_matches_registered_mapping")
        if detection_method == "deterministic_rule":
            compatible = (
                detector_type == "deterministic_policy"
                and rule_identifier == policy.rule_configuration.rule_id
            )
            if not compatible:
                return (VerificationStatus.CONTRADICTED, "detector_policy_method_mismatch")
            if getattr(finding, "severity", None) is not policy.severity:
                return (VerificationStatus.CONTRADICTED, "policy_severity_mismatch")
            return (
                VerificationStatus.VERIFIED,
                "detector_matches_registered_policy_rule",
            )
        if detection_method == "deterministic_recognizer":
            recognizer = next(
                (
                    item
                    for item in registry.active_pii_recognizers
                    if item.recognizer_id == rule_identifier
                ),
                None,
            )
            base_policy = registry.get(recognizer.policy_id) if recognizer is not None else None
            if (
                detector_type != "privacy_recognizer"
                or recognizer is None
                or policy.category.value != "privacy"
                or policy.rule_configuration.rule_kind != "recognizer"
                or base_policy is None
                or not base_policy.active
                or base_policy.detection_method != "deterministic_recognizer"
                or getattr(finding, "pii_type", None) is not recognizer.pii_type
            ):
                return (VerificationStatus.CONTRADICTED, "detector_recognizer_method_mismatch")
            expected_severity = (
                recognizer.severity
                if policy.policy_id == "privacy.pii_detected"
                else policy.severity
            )
            if getattr(finding, "severity", None) is not expected_severity:
                return (VerificationStatus.CONTRADICTED, "policy_severity_mismatch")
            return (
                VerificationStatus.VERIFIED,
                "detector_matches_registered_privacy_recognizer",
            )
        return (VerificationStatus.CONTRADICTED, "unsupported_policy_detection_method")
