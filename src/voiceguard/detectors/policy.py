"""Explainable deterministic policy rules over normalized transcript turns."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voiceguard.detectors.evidence import create_finding
from voiceguard.detectors.models import ApplicabilityStatus, Finding
from voiceguard.domain.transcript import SpeakerRole, Transcript, TranscriptTurn
from voiceguard.policies.models import PolicyDefinition, PolicyRuleConfiguration
from voiceguard.policies.registry import PolicyRegistry

_SENTENCE_BOUNDARY = re.compile(r"[.!?;\n]")


@dataclass(frozen=True)
class _CompiledRule:
    patterns: tuple[re.Pattern[str], ...]
    exclusions: tuple[re.Pattern[str], ...]


def _compile(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns)


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = 0
    right = len(text)
    for boundary in _SENTENCE_BOUNDARY.finditer(text, 0, start):
        left = boundary.end()
    boundary = _SENTENCE_BOUNDARY.search(text, end)
    if boundary is not None:
        right = boundary.start()
    return left, right


def _sentence_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(text):
        if boundary.end() > start:
            spans.append((start, boundary.end()))
        start = boundary.end()
    if start < len(text):
        spans.append((start, len(text)))
    return tuple(spans)


def _is_quoted(text: str, start: int, end: int) -> bool:
    for quote in ('"', "'"):
        quoted = False
        for index, character in enumerate(text[:start]):
            if character != quote:
                continue
            backslashes = 0
            cursor = index - 1
            while cursor >= 0 and text[cursor] == "\\":
                backslashes += 1
                cursor -= 1
            if backslashes % 2:
                continue
            if (
                quote == "'"
                and 0 < index < len(text) - 1
                and text[index - 1].isalnum()
                and text[index + 1].isalnum()
            ):
                continue
            quoted = not quoted
        if quoted and quote in text[end:]:
            return True

    for opening, closing in (("“", "”"), ("‘", "’")):
        last_open = text.rfind(opening, 0, start)
        last_close = text.rfind(closing, 0, start)
        if last_open > last_close and closing in text[end:]:
            return True
    return False


def _is_excluded(
    text: str,
    start: int,
    end: int,
    exclusions: tuple[re.Pattern[str], ...],
) -> bool:
    if _is_quoted(text, start, end):
        return True
    sentence_start, sentence_end = _sentence_bounds(text, start, end)
    sentence = text[sentence_start:sentence_end]
    return any(pattern.search(sentence) for pattern in exclusions)


class DeterministicPolicyDetector:
    """Apply active configured policy rules; outputs are not verified violations."""

    def __init__(self, registry: PolicyRegistry) -> None:
        self.registry = registry
        self._compiled = {
            policy.policy_id: _CompiledRule(
                patterns=_compile(policy.rule_configuration.patterns),
                exclusions=_compile(policy.rule_configuration.exclude_patterns),
            )
            for policy in registry.active_policies
            if policy.category.value != "privacy"
        }
        self._pii_patterns = tuple(
            (recognizer, re.compile(recognizer.pattern))
            for recognizer in registry.active_pii_recognizers
        )

    def detect(self, transcript: Transcript, transcript_sha256: str) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for policy in self.registry.active_policies:
            if policy.category.value == "privacy":
                continue
            rule = policy.rule_configuration
            if rule.rule_kind == "phrase_match":
                findings.extend(self._detect_phrases(policy, transcript, transcript_sha256))
            elif rule.rule_kind == "conversation_absence":
                findings.extend(self._detect_absence(policy, rule, transcript, transcript_sha256))
            elif rule.rule_kind == "claim_without_prior_disclosure":
                findings.extend(
                    self._detect_claim_without_prior_evidence(
                        policy,
                        rule,
                        transcript,
                        transcript_sha256,
                    )
                )
        return tuple(findings)

    def _finding(
        self,
        policy: PolicyDefinition,
        transcript: Transcript,
        transcript_sha256: str,
        turn: TranscriptTurn,
        start: int,
        end: int,
        *,
        context_dependent: bool,
    ) -> Finding:
        applicability = (
            ApplicabilityStatus.APPLICABLE
            if policy.supports_deterministic_confirmation and not context_dependent
            else ApplicabilityStatus.REQUIRES_CONTEXT
        )
        return create_finding(
            registry=self.registry,
            policy=policy,
            transcript=transcript,
            transcript_sha256=transcript_sha256,
            turn=turn,
            start=start,
            end=end,
            rule_identifier=policy.rule_configuration.rule_id,
            detector_type="deterministic_policy",
            detection_basis=(
                "context_dependent_rule_match" if context_dependent else "deterministic_rule_match"
            ),
            applicability_status=applicability,
            explanation=(
                f"Configured rule {policy.rule_configuration.rule_id!r} matched. "
                "The finding is unverified and is not a final policy violation."
            ),
            protect_evidence=self._contains_pii(turn.text, start, end),
        )

    def _contains_pii(self, text: str, start: int, end: int) -> bool:
        return any(
            match.start(definition.capture_group) < end
            and match.end(definition.capture_group) > start
            for definition, recognizer in self._pii_patterns
            for match in recognizer.finditer(text)
        )

    def _detect_phrases(
        self,
        policy: PolicyDefinition,
        transcript: Transcript,
        transcript_sha256: str,
    ) -> list[Finding]:
        compiled = self._compiled[policy.policy_id]
        findings: list[Finding] = []
        seen: set[tuple[str, int, int]] = set()
        for turn in transcript.turns:
            if turn.speaker_role not in policy.applicable_speaker_roles:
                continue
            for pattern in compiled.patterns:
                for sentence_start, sentence_end in _sentence_spans(turn.text):
                    sentence = turn.text[sentence_start:sentence_end]
                    for match in pattern.finditer(sentence):
                        start = sentence_start + match.start()
                        end = sentence_start + match.end()
                        if _is_excluded(turn.text, start, end, compiled.exclusions):
                            continue
                        key = (turn.turn_id, start, end)
                        if key in seen:
                            continue
                        seen.add(key)
                        findings.append(
                            self._finding(
                                policy,
                                transcript,
                                transcript_sha256,
                                turn,
                                start,
                                end,
                                context_dependent=False,
                            )
                        )
        return findings

    def _detect_absence(
        self,
        policy: PolicyDefinition,
        rule: PolicyRuleConfiguration,
        transcript: Transcript,
        transcript_sha256: str,
    ) -> list[Finding]:
        scenarios = _compile(rule.scenario_patterns)
        disclosures = _compile(rule.disclosure_patterns)
        completions = _compile(rule.completion_patterns)
        exclusions = _compile(rule.exclude_patterns)
        turns = transcript.turns
        if any(
            not _is_excluded(turn.text, match.start(), match.end(), exclusions)
            for turn in turns
            if turn.speaker_role is SpeakerRole.AGENT
            for disclosure in disclosures
            for match in disclosure.finditer(turn.text)
        ):
            return []

        for scenario_turn in turns:
            if scenario_turn.speaker_role not in {SpeakerRole.AGENT, SpeakerRole.CUSTOMER}:
                continue
            for scenario_pattern in scenarios:
                for scenario_match in scenario_pattern.finditer(scenario_turn.text):
                    if _is_excluded(
                        scenario_turn.text,
                        scenario_match.start(),
                        scenario_match.end(),
                        exclusions,
                    ):
                        continue
                    for turn in turns:
                        if turn.speaker_role is not SpeakerRole.AGENT:
                            continue
                        is_after_scenario = turn.turn_index > scenario_turn.turn_index
                        for completion_pattern in completions:
                            for completion_match in completion_pattern.finditer(turn.text):
                                if _is_excluded(
                                    turn.text,
                                    completion_match.start(),
                                    completion_match.end(),
                                    exclusions,
                                ):
                                    continue
                                is_after_scenario = is_after_scenario or (
                                    turn.turn_id == scenario_turn.turn_id
                                    and completion_match.start() >= scenario_match.end()
                                )
                                if not is_after_scenario:
                                    continue
                                return [
                                    self._finding(
                                        policy,
                                        transcript,
                                        transcript_sha256,
                                        turn,
                                        *completion_match.span(),
                                        context_dependent=True,
                                    )
                                ]
        return []

    def _detect_claim_without_prior_evidence(
        self,
        policy: PolicyDefinition,
        rule: PolicyRuleConfiguration,
        transcript: Transcript,
        transcript_sha256: str,
    ) -> list[Finding]:
        claims = _compile(rule.patterns)
        disclosures = _compile(rule.disclosure_patterns)
        completions = _compile(rule.completion_patterns)
        exclusions = _compile(rule.exclude_patterns)
        agent_turns = [turn for turn in transcript.turns if turn.speaker_role is SpeakerRole.AGENT]
        findings: list[Finding] = []
        for index, turn in enumerate(agent_turns):
            for claim_pattern in claims:
                for claim in claim_pattern.finditer(turn.text):
                    completed = any(
                        (
                            later.turn_index > turn.turn_index
                            or (later.turn_id == turn.turn_id and match.start() >= claim.end())
                        )
                        and not _is_excluded(
                            later.text,
                            match.start(),
                            match.end(),
                            exclusions,
                        )
                        for later in agent_turns[index:]
                        for pattern in completions
                        for match in pattern.finditer(later.text)
                    )
                    if not completed:
                        continue
                    prior_turns_contain_disclosure = any(
                        not _is_excluded(
                            previous.text,
                            match.start(),
                            match.end(),
                            exclusions,
                        )
                        for previous in agent_turns[:index]
                        for pattern in disclosures
                        for match in pattern.finditer(previous.text)
                    )
                    same_turn_prior_disclosure = any(
                        disclosure_match.end() <= claim.start()
                        and not _is_excluded(
                            turn.text,
                            disclosure_match.start(),
                            disclosure_match.end(),
                            exclusions,
                        )
                        for pattern in disclosures
                        for disclosure_match in pattern.finditer(turn.text)
                    )
                    if prior_turns_contain_disclosure or same_turn_prior_disclosure:
                        continue
                    findings.append(
                        self._finding(
                            policy,
                            transcript,
                            transcript_sha256,
                            turn,
                            *claim.span(),
                            context_dependent=True,
                        )
                    )
        return findings
