"""Deterministic, privacy-conscious personal-data recognizers."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from voiceguard.detectors.evidence import create_finding
from voiceguard.detectors.models import ApplicabilityStatus, DataSubject, Finding
from voiceguard.domain.transcript import SpeakerRole, Transcript, TranscriptTurn
from voiceguard.policies.models import PiiRecognizerDefinition, PiiType
from voiceguard.policies.registry import PolicyRegistry


@dataclass(frozen=True)
class _PiiMatch:
    start: int
    end: int
    pii_type: PiiType
    value: str
    recognizer: PiiRecognizerDefinition


_THIRD_PARTY_CONTEXT = re.compile(
    r"\b(?:my|your|his|her|their)\s+(?:wife|husband|partner|child|son|daughter|"
    r"colleague|friend|parent|brother|sister)\b|"
    r"\b(?:another person|another customer|someone else|third party)\b"
)


class PrivacyDetector:
    """Find bounded regex-recognizable spans without copying their values into findings."""

    def __init__(self, registry: PolicyRegistry) -> None:
        self.registry = registry
        self._recognizers = tuple(
            (definition, re.compile(definition.pattern))
            for definition in registry.active_pii_recognizers
        )

    def detect(self, transcript: Transcript, transcript_sha256: str) -> tuple[Finding, ...]:
        turn_matches = {turn.turn_id: self._matches_for_turn(turn) for turn in transcript.turns}
        earlier_customer_values: dict[tuple[PiiType, str], set[DataSubject]] = defaultdict(set)
        findings: list[Finding] = []

        for turn in transcript.turns:
            matches = turn_matches[turn.turn_id]
            for pii_match in matches:
                subject = self._data_subject(turn, pii_match.start)
                canonical_value = self._canonical_value(pii_match.pii_type, pii_match.value)
                value_key = (pii_match.pii_type, canonical_value)
                repeats_customer = (
                    turn.speaker_role is SpeakerRole.AGENT and value_key in earlier_customer_values
                )
                if repeats_customer:
                    source_subjects = earlier_customer_values[value_key]
                    subject = (
                        next(iter(source_subjects))
                        if len(source_subjects) == 1
                        else DataSubject.UNKNOWN
                    )

                policy_id = "privacy.pii_detected"
                applicability = ApplicabilityStatus.UNKNOWN
                if turn.speaker_role is SpeakerRole.CUSTOMER:
                    applicability = ApplicabilityStatus.NOT_APPLICABLE
                elif turn.speaker_role is SpeakerRole.AGENT:
                    if subject is DataSubject.OTHER_PERSON:
                        policy_id = "privacy.third_party_disclosure"
                        applicability = ApplicabilityStatus.REQUIRES_CONTEXT
                    elif repeats_customer:
                        policy_id = "privacy.agent_repeats_customer_pii"
                        applicability = ApplicabilityStatus.REQUIRES_CONTEXT
                    elif subject is DataSubject.CUSTOMER:
                        policy_id = "privacy.agent_discloses_customer_pii"
                        applicability = ApplicabilityStatus.REQUIRES_CONTEXT

                policy = self.registry.get(policy_id)
                if not policy.active or turn.speaker_role not in policy.applicable_speaker_roles:
                    policy = self.registry.get("privacy.pii_detected")
                    policy_id = policy.policy_id

                explanation = self._explanation(
                    turn.speaker_role,
                    pii_match.pii_type,
                    repeats_customer,
                    subject,
                )
                findings.append(
                    create_finding(
                        registry=self.registry,
                        policy=policy,
                        transcript=transcript,
                        transcript_sha256=transcript_sha256,
                        turn=turn,
                        start=pii_match.start,
                        end=pii_match.end,
                        rule_identifier=pii_match.recognizer.recognizer_id,
                        detector_type="privacy_recognizer",
                        detection_basis="deterministic_rule_match",
                        applicability_status=applicability,
                        explanation=explanation,
                        protect_evidence=True,
                        pii_type=pii_match.pii_type,
                        data_subject=subject,
                        repeats_customer_pii=repeats_customer,
                        severity_override=(
                            pii_match.recognizer.severity
                            if policy_id == "privacy.pii_detected"
                            else None
                        ),
                    )
                )

            if turn.speaker_role is SpeakerRole.CUSTOMER:
                for pii_match in matches:
                    key = (
                        pii_match.pii_type,
                        self._canonical_value(pii_match.pii_type, pii_match.value),
                    )
                    earlier_customer_values[key].add(self._data_subject(turn, pii_match.start))

        return tuple(findings)

    def _matches_for_turn(self, turn: TranscriptTurn) -> tuple[_PiiMatch, ...]:
        candidates: list[_PiiMatch] = []
        for definition, pattern in self._recognizers:
            for match in pattern.finditer(turn.text):
                start, end = match.span(definition.capture_group)
                value = match.group(definition.capture_group)
                if start < 0 or end <= start or end > len(turn.text) or not value:
                    continue
                candidates.append(
                    _PiiMatch(
                        start=start,
                        end=end,
                        pii_type=definition.pii_type,
                        value=value,
                        recognizer=definition,
                    )
                )

        candidates.sort(
            key=lambda item: (
                item.start,
                -(item.end - item.start),
                item.pii_type.value,
                item.recognizer.recognizer_id,
            )
        )
        accepted: list[_PiiMatch] = []
        for candidate in candidates:
            if any(
                candidate.start < existing.end and existing.start < candidate.end
                for existing in accepted
            ):
                continue
            accepted.append(candidate)
        return tuple(accepted)

    @staticmethod
    def _canonical_value(pii_type: PiiType, value: str) -> str:
        if pii_type is PiiType.EMAIL:
            return value.casefold()
        return "".join(character for character in value if character.isdigit())

    @staticmethod
    def _data_subject(turn: TranscriptTurn, start: int) -> DataSubject:
        context_start = max(0, turn.text.rfind("\n", 0, start), start - 100)
        context = turn.text[context_start:start].casefold()
        if _THIRD_PARTY_CONTEXT.search(context):
            return DataSubject.OTHER_PERSON
        if turn.speaker_role is SpeakerRole.AGENT and re.search(
            r"\byour\b|\bthe customer(?:'s)?\b",
            context,
        ):
            return DataSubject.CUSTOMER
        if re.search(r"\bmy\b", context):
            if turn.speaker_role is SpeakerRole.CUSTOMER:
                return DataSubject.CUSTOMER
            if turn.speaker_role is SpeakerRole.AGENT:
                return DataSubject.AGENT
        return DataSubject.UNKNOWN

    @staticmethod
    def _explanation(
        speaker_role: SpeakerRole,
        pii_type: PiiType,
        repeats_customer: bool,
        subject: DataSubject,
    ) -> str:
        if speaker_role is SpeakerRole.CUSTOMER:
            return (
                f"A deterministic {pii_type.value} recognizer matched customer speech. "
                "Customer-provided data is not automatically agent misconduct."
            )
        if repeats_customer:
            return (
                f"A deterministic {pii_type.value} recognizer matched agent speech and "
                "the value was also present in an earlier customer turn. Necessity and "
                "authorization require context."
            )
        if subject is DataSubject.OTHER_PERSON:
            return (
                f"A deterministic {pii_type.value} recognizer matched agent speech with "
                "explicit nearby third-party language. Authorization requires context."
            )
        if speaker_role is SpeakerRole.AGENT and subject is DataSubject.CUSTOMER:
            return (
                f"A deterministic {pii_type.value} recognizer matched agent speech "
                "explicitly attributed to the customer. Necessity and authorization "
                "require context."
            )
        return (
            f"A deterministic {pii_type.value} recognizer matched a transcript span. "
            "Data ownership and policy applicability are not established."
        )
