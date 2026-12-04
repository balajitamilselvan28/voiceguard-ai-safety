"""Deterministic conversation-level finding aggregation and prioritization."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, ValidationError

from voiceguard.aggregation.models import (
    AssessmentFindingGroup,
    AssessmentFindingReference,
    AssessmentProvenance,
    AssessmentStatus,
    CategoryCount,
    ConversationAssessment,
    PolicyReferenceStatus,
    RepeatedPolicyBehavior,
    ReviewPriority,
    SeverityCount,
    VerificationStatusCount,
)
from voiceguard.contextual.models import (
    CONTEXTUAL_MODEL_VERSION,
    CONTEXTUAL_POLICY_BY_LABEL,
    ContextualLabel,
)
from voiceguard.detectors.models import (
    ApplicabilityStatus,
    DetectionResult,
    Finding,
    VerificationStatus,
)
from voiceguard.policies.models import PolicyCategory, Severity
from voiceguard.policies.registry import PolicyRegistry, PolicyRegistryError
from voiceguard.verification.models import EvidenceVerificationResult

ASSESSMENT_ENGINE_VERSION = "1.1.0"
_SEVERITY_RANK = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}
_VERIFICATION_RANK = {
    VerificationStatus.VERIFIED: 1,
    VerificationStatus.UNVERIFIED: 2,
    VerificationStatus.CONTRADICTED: 3,
}
_PRIORITY_RANK = {
    ReviewPriority.NONE: 0,
    ReviewPriority.LOW: 1,
    ReviewPriority.NORMAL: 2,
    ReviewPriority.HIGH: 3,
    ReviewPriority.URGENT: 4,
}


@dataclass(frozen=True)
class _Entry:
    finding: Finding
    result_sha256: str
    policy_reference_status: PolicyReferenceStatus
    category: PolicyCategory | None
    severity: Severity | None
    structural_verification_status: VerificationStatus
    verification_reason_codes: tuple[str, ...]
    in_applicable_scope: bool
    deduplication_key: str


class ConversationAssessmentService:
    """Aggregate detector outputs without confirming violations or persisting state."""

    def __init__(self, registry: PolicyRegistry | None = None) -> None:
        self.registry = registry or PolicyRegistry.load()

    def assess(
        self,
        detection_results: DetectionResult | Sequence[DetectionResult],
        verification_results: Sequence[EvidenceVerificationResult] = (),
        *,
        incomplete_components: Sequence[str] = (),
    ) -> ConversationAssessment:
        """Return a deterministic assessment for compatible detector executions.

        Multiple detector results are accepted only as provenance-preserving inputs:
        they must describe the same conversation, normalized transcript, and policy set.
        Incompatible results are retained in the output but mark it processing_error.
        """
        reasons: set[str] = set()
        errors: set[str] = set()
        incomplete = tuple(sorted(set(incomplete_components)))
        for component in incomplete:
            if not component or not component.replace("_", "").isalnum():
                errors.add("invalid_incomplete_component")
            else:
                errors.add(f"{component}_analysis_unavailable")
                reasons.add(f"incomplete_component_{component}")
        raw_results = self._as_sequence(detection_results)
        valid_results = tuple(item for item in raw_results if isinstance(item, DetectionResult))
        malformed_result_count = len(raw_results) - len(valid_results)
        if malformed_result_count:
            errors.add("malformed_detection_result")
        if not raw_results:
            errors.add("no_detection_results")

        ordered_results = tuple(sorted(valid_results, key=self._result_fingerprint))
        source_provenance = tuple(
            self._source_provenance(result, self._result_fingerprint(result))
            for result in ordered_results
        )

        source_finding_count = 0
        malformed_finding_count = 0
        findings_by_id: dict[str, list[tuple[Finding, str]]] = defaultdict(list)
        results_with_findings: list[tuple[DetectionResult, str, tuple[Finding, ...]]] = []

        for result in ordered_results:
            result_sha256 = self._result_fingerprint(result)
            raw_findings = self._findings(result)
            source_finding_count += len(raw_findings)
            valid_findings = tuple(
                finding
                for finding in raw_findings
                if isinstance(finding, Finding) and self._is_valid_finding(finding)
            )
            malformed_finding_count += len(raw_findings) - len(valid_findings)
            if len(raw_findings) != result.finding_count:
                errors.add("finding_count_mismatch")
            for finding in valid_findings:
                findings_by_id[finding.finding_id].append((finding, result_sha256))
            results_with_findings.append((result, result_sha256, valid_findings))

            if not isinstance(result.processing_status, str) or result.processing_status not in {
                "detectors_completed",
                "detectors_completed_with_warnings",
            }:
                errors.add("invalid_detection_status")
            if any(not isinstance(warning, str) for warning in self._warnings(result)):
                errors.add("malformed_detection_warnings")

        if malformed_finding_count:
            errors.add("malformed_finding")

        self._check_result_provenance(results_with_findings, errors)
        raw_verification_results = self._as_sequence(verification_results)
        (
            verification_by_id,
            unmatched_verification_ids,
            malformed_verification_count,
        ) = self._index_verification_results(
            raw_verification_results,
            findings_by_id,
            errors,
        )

        entries: list[_Entry] = []
        finding_references: dict[tuple[str, str, str], AssessmentFindingReference] = {}
        for result, result_sha256, findings in results_with_findings:
            registry_matches_result = (
                result.policy_set_version == self.registry.policy_set_version
                and result.policy_set_sha256 == self.registry.sha256
            )
            for finding in findings:
                verification_reports = verification_by_id.get(finding.finding_id, ())
                structural_status, verification_reason_codes = self._verification_status(
                    finding,
                    verification_reports,
                    errors,
                )
                policy_status, category, severity, in_scope = self._resolve_policy(
                    finding,
                    registry_matches_result,
                    errors,
                )
                if finding.policy_violation_established:
                    errors.add("source_claimed_policy_violation")

                deduplication_key = self._deduplication_key(finding)
                entry = _Entry(
                    finding=finding,
                    result_sha256=result_sha256,
                    policy_reference_status=policy_status,
                    category=category,
                    severity=severity,
                    structural_verification_status=structural_status,
                    verification_reason_codes=verification_reason_codes,
                    in_applicable_scope=in_scope,
                    deduplication_key=deduplication_key,
                )
                entries.append(entry)
                reference = self._finding_reference(entry)
                reference_key = (
                    reference.finding_id,
                    reference.source_result_sha256,
                    reference.deduplication_key,
                )
                finding_references[reference_key] = reference

        entries.sort(
            key=lambda entry: (
                entry.deduplication_key,
                entry.finding.finding_id,
                entry.result_sha256,
                _VERIFICATION_RANK[entry.structural_verification_status],
                entry.finding.applicability_status.value,
            )
        )
        grouped_entries: dict[str, list[_Entry]] = defaultdict(list)
        for entry in entries:
            grouped_entries[entry.deduplication_key].append(entry)

        finding_groups = tuple(
            self._finding_group(key, members)
            for key, members in sorted(grouped_entries.items())
        )
        ordered_references = tuple(
            sorted(
                finding_references.values(),
                key=lambda reference: (
                    reference.finding_id,
                    reference.source_result_sha256,
                    reference.deduplication_key,
                ),
            )
        )
        repeated_behaviors = self._repeated_behaviors(grouped_entries.values())
        category_counts = self._category_counts(grouped_entries.values())
        severity_counts = self._severity_counts(grouped_entries.values())
        verification_counts = self._verification_counts(grouped_entries.values())

        if not finding_groups and not errors:
            status = AssessmentStatus.NO_FINDINGS_DETECTED
            reasons.add("no_findings_detected")
        elif errors:
            status = AssessmentStatus.PROCESSING_ERROR
            reasons.update(errors)
        else:
            status = AssessmentStatus.REVIEW_REQUIRED
            reasons.add("findings_require_investigation")

        reasons.update(self._finding_reason_codes(entries, repeated_behaviors))
        if any(self._warnings(result) for result in ordered_results):
            reasons.add("detector_warnings_present")

        highest_severity = self._highest_applicable_severity(entries)
        priority = self._review_priority(
            status=status,
            highest_severity=highest_severity,
            entries=entries,
            repeated_behaviors=repeated_behaviors,
        )
        reasons.add(f"review_priority_{priority.value}")
        if highest_severity is not None:
            reasons.add(f"highest_applicable_severity_{highest_severity.value}")

        conversation_ids = {
            result.conversation_id
            for result in ordered_results
            if isinstance(result.conversation_id, str)
        }
        transcript_hashes = {
            result.transcript_sha256
            for result in ordered_results
            if isinstance(result.transcript_sha256, str)
        }
        policy_versions = {
            result.policy_set_version
            for result in ordered_results
            if isinstance(result.policy_set_version, str)
        }
        policy_hashes = {
            result.policy_set_sha256
            for result in ordered_results
            if isinstance(result.policy_set_sha256, str)
        }
        conversation_id = next(iter(conversation_ids)) if len(conversation_ids) == 1 else None
        transcript_sha256 = next(iter(transcript_hashes)) if len(transcript_hashes) == 1 else None
        policy_set_version = next(iter(policy_versions)) if len(policy_versions) == 1 else None
        policy_set_sha256 = next(iter(policy_hashes)) if len(policy_hashes) == 1 else None

        explanation = self._explanation(
            status=status,
            finding_count=len(finding_groups),
        )
        assessment_values = {
            "conversation_id": conversation_id,
            "transcript_sha256": transcript_sha256,
            "policy_set_version": policy_set_version,
            "policy_set_sha256": policy_set_sha256,
            "assessment_policy_set_version": self.registry.policy_set_version,
            "assessment_policy_set_sha256": self.registry.sha256,
            "assessment_engine_version": ASSESSMENT_ENGINE_VERSION,
            "source_result_count": len(raw_results),
            "malformed_source_result_count": malformed_result_count,
            "malformed_verification_result_count": malformed_verification_count,
            "unmatched_verification_result_ids": unmatched_verification_ids,
            "source_finding_count": source_finding_count,
            "malformed_finding_count": malformed_finding_count,
            "finding_count": len(finding_groups),
            "duplicate_finding_count": (
                source_finding_count - len(finding_groups) - malformed_finding_count
            ),
            "source_provenance": source_provenance,
            "finding_references": ordered_references,
            "finding_groups": finding_groups,
            "repeated_behaviors": repeated_behaviors,
            "category_counts": category_counts,
            "severity_counts": severity_counts,
            "verification_status_counts": verification_counts,
            "highest_applicable_severity": highest_severity,
            "status": status,
            "review_priority": priority,
            "reason_codes": tuple(sorted(reasons)),
            "explanation": explanation,
            "analysis_complete": not incomplete,
            "incomplete_components": incomplete,
            "policy_violation_established": False,
        }
        assessment_id = self._assessment_id(assessment_values)
        return ConversationAssessment(assessment_id=assessment_id, **assessment_values)

    @staticmethod
    def _as_sequence(
        detection_results: DetectionResult | Sequence[DetectionResult],
    ) -> tuple[object, ...]:
        if isinstance(detection_results, DetectionResult):
            return (detection_results,)
        if isinstance(detection_results, (str, bytes)):
            return (detection_results,)
        try:
            return tuple(detection_results)
        except TypeError:
            return (detection_results,)

    @staticmethod
    def _findings(result: DetectionResult) -> tuple[object, ...]:
        try:
            return tuple(result.findings)
        except TypeError:
            return (result.findings,)

    @staticmethod
    def _warnings(result: DetectionResult) -> tuple[object, ...]:
        try:
            return tuple(result.warnings)
        except TypeError:
            return (result.warnings,)

    @staticmethod
    def _is_valid_finding(finding: Finding) -> bool:
        try:
            Finding.model_validate(finding.model_dump())
        except ValidationError:
            return False
        return True

    @classmethod
    def _result_fingerprint(cls, result: DetectionResult) -> str:
        finding_signatures = []
        for finding in cls._findings(result):
            if not isinstance(finding, Finding) or not cls._is_valid_finding(finding):
                finding_signatures.append("malformed")
                continue
            finding_signatures.append(
                cls._sha256(
                    {
                        "finding_id": finding.finding_id,
                        "conversation_id": finding.conversation_id,
                        "transcript_sha256": finding.transcript_sha256,
                        "policy_set_version": finding.policy_set_version,
                        "policy_set_sha256": finding.policy_set_sha256,
                        "turn_id": finding.turn_id,
                        "turn_index": finding.turn_index,
                        "speaker_role": finding.speaker_role.value,
                        "policy_id": finding.policy_id,
                        "policy_version": finding.policy_version,
                        "category": finding.category.value,
                        "severity": finding.severity.value,
                        "detector_type": finding.detector_type,
                        "detection_basis": finding.detection_basis,
                        "rule_identifier": finding.rule_identifier,
                        "model_raw_score": finding.model_raw_score,
                        "model_predicted_class": finding.model_predicted_class,
                        "model_version": finding.model_version,
                        "model_sha256": finding.model_sha256,
                        "evidence_start": finding.evidence_start,
                        "evidence_end": finding.evidence_end,
                        "evidence_sha256": finding.evidence_sha256,
                        "verification_status": finding.verification_status.value,
                        "applicability_status": finding.applicability_status.value,
                        "policy_violation_established": finding.policy_violation_established,
                    }
                )
            )
        finding_signatures.sort()
        value = {
            "conversation_id": result.conversation_id,
            "transcript_sha256": result.transcript_sha256,
            "policy_set_version": result.policy_set_version,
            "policy_set_sha256": result.policy_set_sha256,
            "finding_signatures": finding_signatures,
            "processing_status": result.processing_status,
            "warnings": sorted(
                warning for warning in cls._warnings(result) if isinstance(warning, str)
            ),
        }
        return cls._sha256(value)

    @staticmethod
    def _source_provenance(
        result: DetectionResult,
        result_sha256: str,
    ) -> AssessmentProvenance:
        return AssessmentProvenance(
            conversation_id=(
                result.conversation_id
                if isinstance(result.conversation_id, str)
                else None
            ),
            transcript_sha256=(
                result.transcript_sha256 if isinstance(result.transcript_sha256, str) else None
            ),
            policy_set_version=(
                result.policy_set_version if isinstance(result.policy_set_version, str) else None
            ),
            policy_set_sha256=(
                result.policy_set_sha256 if isinstance(result.policy_set_sha256, str) else None
            ),
            detection_status=(
                result.processing_status if isinstance(result.processing_status, str) else None
            ),
            source_result_sha256=result_sha256,
            source_finding_count=len(ConversationAssessmentService._findings(result)),
        )

    def _check_result_provenance(
        self,
        results: Sequence[tuple[DetectionResult, str, tuple[Finding, ...]]],
        errors: set[str],
    ) -> None:
        if not results:
            return
        for field_name, reason_code in (
            ("conversation_id", "conversation_provenance_inconsistent"),
            ("transcript_sha256", "transcript_provenance_inconsistent"),
            ("policy_set_version", "policy_set_provenance_inconsistent"),
            ("policy_set_sha256", "policy_set_provenance_inconsistent"),
        ):
            values = [getattr(result, field_name) for result, _, _ in results]
            unique_strings = {value for value in values if isinstance(value, str)}
            if len(unique_strings) != 1 or any(
                not isinstance(value, str) for value in values
            ):
                errors.add(reason_code)

        for result, _, findings in results:
            if (
                result.policy_set_version != self.registry.policy_set_version
                or result.policy_set_sha256 != self.registry.sha256
            ):
                errors.add("assessment_policy_set_mismatch")
            if result.finding_count != len(self._findings(result)):
                errors.add("finding_count_mismatch")
            for finding in findings:
                if (
                    finding.conversation_id != result.conversation_id
                    or finding.transcript_sha256 != result.transcript_sha256
                    or finding.policy_set_version != result.policy_set_version
                    or finding.policy_set_sha256 != result.policy_set_sha256
                ):
                    errors.add("finding_result_provenance_mismatch")

    @staticmethod
    def _index_verification_results(
        verification_results: Sequence[EvidenceVerificationResult],
        findings_by_id: dict[str, list[tuple[Finding, str]]],
        errors: set[str],
    ) -> tuple[
        dict[str, tuple[EvidenceVerificationResult, ...]],
        tuple[str, ...],
        int,
    ]:
        indexed: dict[str, list[EvidenceVerificationResult]] = defaultdict(list)
        unmatched: list[str] = []
        malformed_count = 0
        for result in verification_results:
            if not isinstance(result, EvidenceVerificationResult) or not (
                ConversationAssessmentService._is_valid_verification_result(result)
            ):
                errors.add("malformed_verification_result")
                malformed_count += 1
                continue
            finding_id = result.finding_id
            if not finding_id or finding_id not in findings_by_id:
                unmatched.append(finding_id or "missing_finding_id")
                errors.add("orphan_verification_result")
                continue
            if result.policy_violation_established:
                errors.add("verification_claimed_policy_violation")
            if result.verification_scope != "structural_evidence_only":
                errors.add("invalid_verification_scope")
            if any(
                result.conversation_id != finding.conversation_id
                for finding, _ in findings_by_id[finding_id]
            ):
                errors.add("verification_provenance_mismatch")
            indexed[finding_id].append(result)
        return (
            {finding_id: tuple(values) for finding_id, values in indexed.items()},
            tuple(sorted(unmatched)),
            malformed_count,
        )

    @staticmethod
    def _is_valid_verification_result(result: EvidenceVerificationResult) -> bool:
        try:
            EvidenceVerificationResult.model_validate(result.model_dump())
        except ValidationError:
            return False
        return True

    @staticmethod
    def _verification_status(
        finding: Finding,
        reports: Sequence[EvidenceVerificationResult],
        errors: set[str],
    ) -> tuple[VerificationStatus, tuple[str, ...]]:
        if not reports:
            return finding.verification_status, ("verification_not_supplied",)

        outcomes = {report.outcome for report in reports}
        if len(outcomes) > 1:
            errors.add("verification_result_conflict")
        status = max(outcomes, key=lambda outcome: _VERIFICATION_RANK[outcome])
        reason_codes = {
            check.reason_code
            for report in reports
            for check in report.checks
        }
        if finding.verification_status is not VerificationStatus.UNVERIFIED:
            reason_codes.add("finding_status_not_updated_by_verifier")
        return status, tuple(sorted(reason_codes))

    def _resolve_policy(
        self,
        finding: Finding,
        registry_matches_result: bool,
        errors: set[str],
    ) -> tuple[
        PolicyReferenceStatus,
        PolicyCategory | None,
        Severity | None,
        bool,
    ]:
        if not registry_matches_result:
            return PolicyReferenceStatus.POLICY_SET_MISMATCH, None, None, False
        try:
            policy = self.registry.get(finding.policy_id)
        except PolicyRegistryError:
            errors.add("unknown_policy_definition")
            return PolicyReferenceStatus.UNKNOWN_POLICY, None, None, False
        if finding.policy_version != policy.policy_version:
            errors.add("policy_version_mismatch")
            return PolicyReferenceStatus.VERSION_MISMATCH, None, None, False

        category = policy.category
        severity = policy.severity
        policy_status = PolicyReferenceStatus.MATCHED
        if finding.detector_type == "privacy_recognizer":
            recognizer = next(
                (
                    item
                    for item in self.registry.pack.pii_recognizers
                    if item.recognizer_id == finding.rule_identifier
                ),
                None,
            )
            if (
                policy.detection_method != "deterministic_recognizer"
                or recognizer is None
                or finding.pii_type is not recognizer.pii_type
            ):
                errors.add("detector_policy_incompatible")
                policy_status = PolicyReferenceStatus.METADATA_MISMATCH
            elif recognizer.policy_id == policy.policy_id:
                severity = recognizer.severity
        elif finding.detector_type == "contextual_model":
            predicted_class = ContextualLabel(finding.model_predicted_class)
            if (
                finding.model_version != CONTEXTUAL_MODEL_VERSION
                or finding.policy_id != CONTEXTUAL_POLICY_BY_LABEL[predicted_class]
                or finding.rule_identifier != f"contextual_{predicted_class.value}"
                or policy.detection_method != "deterministic_rule"
            ):
                errors.add("detector_policy_incompatible")
                policy_status = PolicyReferenceStatus.METADATA_MISMATCH
        elif (
            finding.detector_type != "deterministic_policy"
            or policy.detection_method != "deterministic_rule"
            or finding.rule_identifier != policy.rule_configuration.rule_id
        ):
            errors.add("detector_policy_incompatible")
            policy_status = PolicyReferenceStatus.METADATA_MISMATCH

        if finding.category is not category or finding.severity is not severity:
            errors.add("finding_policy_metadata_mismatch")
            policy_status = PolicyReferenceStatus.METADATA_MISMATCH
        if not policy.active:
            errors.add("inactive_policy_definition")
            policy_status = PolicyReferenceStatus.INACTIVE_POLICY
        if finding.speaker_role not in policy.applicable_speaker_roles:
            errors.add("policy_speaker_inapplicable")
            policy_status = PolicyReferenceStatus.SPEAKER_INAPPLICABLE
            return policy_status, category, severity, False
        if finding.policy_violation_established:
            errors.add("source_claimed_policy_violation")
        in_scope = (
            policy.active
            and policy_status is PolicyReferenceStatus.MATCHED
            and finding.applicability_status
            in {ApplicabilityStatus.APPLICABLE, ApplicabilityStatus.REQUIRES_CONTEXT}
        )
        return policy_status, category, severity, in_scope

    @staticmethod
    def _deduplication_key(finding: Finding) -> str:
        return ConversationAssessmentService._sha256(
            {
                "conversation_id": finding.conversation_id,
                "transcript_sha256": finding.transcript_sha256,
                "policy_set_version": finding.policy_set_version,
                "policy_set_sha256": finding.policy_set_sha256,
                "turn_id": finding.turn_id,
                "turn_index": finding.turn_index,
                "speaker_role": finding.speaker_role.value,
                "policy_id": finding.policy_id,
                "policy_version": finding.policy_version,
                "detector_type": finding.detector_type,
                "rule_identifier": finding.rule_identifier,
                "model_version": finding.model_version,
                "model_predicted_class": finding.model_predicted_class,
                "model_sha256": finding.model_sha256,
                "evidence_start": finding.evidence_start,
                "evidence_end": finding.evidence_end,
                "evidence_sha256": finding.evidence_sha256,
            }
        )

    @staticmethod
    def _finding_reference(entry: _Entry) -> AssessmentFindingReference:
        finding = entry.finding
        return AssessmentFindingReference(
            finding_id=finding.finding_id,
            source_result_sha256=entry.result_sha256,
            conversation_id=finding.conversation_id,
            transcript_sha256=finding.transcript_sha256,
            policy_set_version=finding.policy_set_version,
            policy_set_sha256=finding.policy_set_sha256,
            turn_id=finding.turn_id,
            turn_index=finding.turn_index,
            speaker_role=finding.speaker_role,
            policy_id=finding.policy_id,
            policy_version=finding.policy_version,
            detector_type=finding.detector_type,
            rule_identifier=finding.rule_identifier,
            model_raw_score=finding.model_raw_score,
            model_predicted_class=finding.model_predicted_class,
            model_version=finding.model_version,
            model_sha256=finding.model_sha256,
            evidence_start=finding.evidence_start,
            evidence_end=finding.evidence_end,
            evidence_sha256=finding.evidence_sha256,
            reported_category=finding.category,
            reported_severity=finding.severity,
            policy_category=entry.category,
            policy_severity=entry.severity,
            policy_reference_status=entry.policy_reference_status,
            applicability_status=finding.applicability_status,
            finding_verification_status=finding.verification_status,
            structural_verification_status=entry.structural_verification_status,
            verification_reason_codes=entry.verification_reason_codes,
            source_claimed_policy_violation=finding.policy_violation_established,
            deduplication_key=entry.deduplication_key,
        )

    @staticmethod
    def _finding_group(key: str, members: Sequence[_Entry]) -> AssessmentFindingGroup:
        first = members[0]
        finding = first.finding
        group_status = max(
            (entry.structural_verification_status for entry in members),
            key=lambda status: _VERIFICATION_RANK[status],
        )
        return AssessmentFindingGroup(
            deduplication_key=key,
            source_finding_ids=tuple(sorted({entry.finding.finding_id for entry in members})),
            source_occurrence_count=len(members),
            policy_id=finding.policy_id,
            policy_version=finding.policy_version,
            transcript_sha256=finding.transcript_sha256,
            policy_set_version=finding.policy_set_version,
            policy_set_sha256=finding.policy_set_sha256,
            turn_id=finding.turn_id,
            category=first.category,
            severity=first.severity,
            structural_verification_status=group_status,
            affected_turn_count=len({entry.finding.turn_id for entry in members}),
        )

    def _repeated_behaviors(
        self,
        groups: Iterable[Sequence[_Entry]],
    ) -> tuple[RepeatedPolicyBehavior, ...]:
        policy_turns: dict[tuple[str, str, str, str, str], dict[str, _Entry]] = defaultdict(dict)
        policy_group_counts: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
        for members in groups:
            entry = members[0]
            if (
                not entry.in_applicable_scope
                or entry.category is None
                or entry.severity is None
            ):
                continue
            finding = entry.finding
            key = (
                finding.policy_id,
                finding.policy_version,
                finding.transcript_sha256,
                finding.policy_set_version,
                finding.policy_set_sha256,
            )
            policy_turns[key][finding.turn_id] = entry
            policy_group_counts[key] += 1

        repeated: list[RepeatedPolicyBehavior] = []
        for key, turns in policy_turns.items():
            if len(turns) < 2:
                continue
            policy_id, policy_version, transcript_hash, policy_version_set, policy_hash = key
            first = next(iter(turns.values()))
            repeated.append(
                RepeatedPolicyBehavior(
                    policy_id=policy_id,
                    policy_version=policy_version,
                    transcript_sha256=transcript_hash,
                    policy_set_version=policy_version_set,
                    policy_set_sha256=policy_hash,
                    category=first.category,
                    severity=first.severity,
                    affected_turn_ids=tuple(sorted(turns)),
                    unique_finding_count=policy_group_counts[key],
                )
            )
        return tuple(sorted(repeated, key=lambda item: (item.policy_id, item.policy_version)))

    @staticmethod
    def _category_counts(
        groups: Iterable[Sequence[_Entry]],
    ) -> tuple[CategoryCount, ...]:
        counts: dict[PolicyCategory | None, list[int]] = defaultdict(lambda: [0, 0])
        for members in groups:
            counts[members[0].category][0] += 1
            counts[members[0].category][1] += len(members)
        return tuple(
            CategoryCount(
                category=category,
                unique_finding_count=values[0],
                source_finding_count=values[1],
            )
            for category, values in sorted(
                counts.items(),
                key=lambda item: "" if item[0] is None else item[0].value,
            )
        )

    @staticmethod
    def _severity_counts(
        groups: Iterable[Sequence[_Entry]],
    ) -> tuple[SeverityCount, ...]:
        counts: dict[Severity | None, list[int]] = defaultdict(lambda: [0, 0])
        for members in groups:
            counts[members[0].severity][0] += 1
            counts[members[0].severity][1] += len(members)
        return tuple(
            SeverityCount(
                severity=severity,
                unique_finding_count=values[0],
                source_finding_count=values[1],
            )
            for severity, values in sorted(
                counts.items(),
                key=lambda item: "" if item[0] is None else item[0].value,
            )
        )

    @staticmethod
    def _verification_counts(
        groups: Iterable[Sequence[_Entry]],
    ) -> tuple[VerificationStatusCount, ...]:
        counts: dict[VerificationStatus, list[int]] = defaultdict(lambda: [0, 0])
        for members in groups:
            group_status = max(
                (entry.structural_verification_status for entry in members),
                key=lambda status: _VERIFICATION_RANK[status],
            )
            counts[group_status][0] += 1
            counts[group_status][1] += len(members)
        return tuple(
            VerificationStatusCount(
                status=status,
                unique_finding_count=values[0],
                source_finding_count=values[1],
            )
            for status, values in sorted(counts.items(), key=lambda item: item[0].value)
        )

    @staticmethod
    def _highest_applicable_severity(entries: Sequence[_Entry]) -> Severity | None:
        severities = [
            entry.severity
            for entry in entries
            if entry.in_applicable_scope and entry.severity is not None
        ]
        if not severities:
            return None
        return max(severities, key=lambda severity: _SEVERITY_RANK[severity])

    @staticmethod
    def _finding_reason_codes(
        entries: Sequence[_Entry],
        repeated_behaviors: Sequence[RepeatedPolicyBehavior],
    ) -> set[str]:
        reasons: set[str] = set()
        if entries:
            reasons.add("findings_require_investigation")
        if any(
            entry.structural_verification_status is VerificationStatus.UNVERIFIED
            for entry in entries
        ):
            reasons.add("evidence_unverified")
        if any(
            entry.structural_verification_status is VerificationStatus.CONTRADICTED
            for entry in entries
        ):
            reasons.add("evidence_contradicted")
        if repeated_behaviors:
            reasons.add("repeated_findings_across_turns")
        if any(
            entry.finding.applicability_status is ApplicabilityStatus.UNKNOWN
            for entry in entries
        ):
            reasons.add("policy_applicability_unknown")
        if any(
            entry.finding.applicability_status is ApplicabilityStatus.NOT_APPLICABLE
            for entry in entries
        ):
            reasons.add("finding_not_applicable")
        return reasons

    @staticmethod
    def _review_priority(
        *,
        status: AssessmentStatus,
        highest_severity: Severity | None,
        entries: Sequence[_Entry],
        repeated_behaviors: Sequence[RepeatedPolicyBehavior],
    ) -> ReviewPriority:
        if status is AssessmentStatus.NO_FINDINGS_DETECTED:
            return ReviewPriority.NONE

        priority_by_severity = {
            None: ReviewPriority.LOW,
            Severity.LOW: ReviewPriority.LOW,
            Severity.MEDIUM: ReviewPriority.NORMAL,
            Severity.HIGH: ReviewPriority.HIGH,
            Severity.CRITICAL: ReviewPriority.URGENT,
        }
        priority = priority_by_severity[highest_severity]
        if status is AssessmentStatus.PROCESSING_ERROR:
            return ConversationAssessmentService._at_least(
                priority,
                ReviewPriority.HIGH,
            )
        if any(
            entry.structural_verification_status is VerificationStatus.UNVERIFIED
            for entry in entries
        ):
            priority = ConversationAssessmentService._at_least(
                priority,
                ReviewPriority.NORMAL,
            )
        if any(
            entry.structural_verification_status is VerificationStatus.CONTRADICTED
            for entry in entries
        ):
            priority = ConversationAssessmentService._at_least(
                priority,
                ReviewPriority.HIGH,
            )
        if repeated_behaviors:
            priority = ConversationAssessmentService._promote(priority)
        return priority

    @staticmethod
    def _at_least(current: ReviewPriority, minimum: ReviewPriority) -> ReviewPriority:
        return current if _PRIORITY_RANK[current] >= _PRIORITY_RANK[minimum] else minimum

    @staticmethod
    def _promote(priority: ReviewPriority) -> ReviewPriority:
        return {
            ReviewPriority.NONE: ReviewPriority.LOW,
            ReviewPriority.LOW: ReviewPriority.NORMAL,
            ReviewPriority.NORMAL: ReviewPriority.HIGH,
            ReviewPriority.HIGH: ReviewPriority.HIGH,
            ReviewPriority.URGENT: ReviewPriority.URGENT,
        }[priority]

    @staticmethod
    def _explanation(
        *,
        status: AssessmentStatus,
        finding_count: int,
    ) -> str:
        if status is AssessmentStatus.NO_FINDINGS_DETECTED:
            return (
                "Enabled detectors produced no findings; this is not a safe or compliant "
                "classification."
            )
        if status is AssessmentStatus.PROCESSING_ERROR:
            return (
                "Provenance or policy metadata is inconsistent; available source findings "
                "are retained, but aggregation is not reliable."
            )
        return (
            f"{finding_count} unique finding group(s) require investigation; no policy "
            "violation is confirmed by structural verification or aggregation."
        )

    @staticmethod
    def _assessment_id(values: dict[str, object]) -> str:
        return "assessment_" + ConversationAssessmentService._sha256(values)[:32]

    @staticmethod
    def _sha256(value: object) -> str:
        def to_json_value(item: object) -> object:
            if isinstance(item, BaseModel):
                return item.model_dump(mode="json")
            if isinstance(item, Enum):
                return item.value
            if isinstance(item, dict):
                return {str(key): to_json_value(value) for key, value in item.items()}
            if isinstance(item, (list, tuple)):
                return [to_json_value(value) for value in item]
            return item

        canonical = json.dumps(
            to_json_value(value),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8", errors="strict")
        return hashlib.sha256(canonical).hexdigest()
