"""Validated models for versioned deterministic policy definitions."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, model_validator

from voiceguard.domain.transcript import SpeakerRole


class PolicyCategory(StrEnum):
    FINANCIAL_MISREPRESENTATION = "financial_misrepresentation"
    MANDATORY_DISCLOSURE = "mandatory_disclosure"
    COERCIVE_MANIPULATIVE_BEHAVIOR = "coercive_manipulative_behavior"
    UNSAFE_FINANCIAL_GUIDANCE = "unsafe_financial_guidance"
    PRIVACY = "privacy"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PiiType(StrEnum):
    EMAIL = "email"
    PHONE = "phone"
    GOVERNMENT_ID = "government_id"
    ACCOUNT_NUMBER = "account_number"


class PolicyModel(BaseModel):
    """Strict frozen base for policy registry data."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PolicyRuleConfiguration(PolicyModel):
    """Data-driven matching instructions; patterns are trusted repository data."""

    rule_id: Annotated[StrictStr, Field(pattern=r"^[a-z][a-z0-9_.-]{2,100}$")]
    rule_kind: Literal[
        "phrase_match",
        "conversation_absence",
        "claim_without_prior_disclosure",
        "recognizer",
    ]
    patterns: tuple[StrictStr, ...] = ()
    exclude_patterns: tuple[StrictStr, ...] = ()
    scenario_patterns: tuple[StrictStr, ...] = ()
    disclosure_patterns: tuple[StrictStr, ...] = ()
    completion_patterns: tuple[StrictStr, ...] = ()

    @model_validator(mode="after")
    def validate_rule_patterns(self) -> PolicyRuleConfiguration:
        expected = {
            "phrase_match": (self.patterns,),
            "conversation_absence": (
                self.scenario_patterns,
                self.disclosure_patterns,
                self.completion_patterns,
            ),
            "claim_without_prior_disclosure": (
                self.patterns,
                self.disclosure_patterns,
                self.completion_patterns,
            ),
            "recognizer": (),
        }[self.rule_kind]
        if any(not group for group in expected):
            raise ValueError(f"{self.rule_kind} requires all of its pattern groups")

        all_patterns = (
            self.patterns
            + self.exclude_patterns
            + self.scenario_patterns
            + self.disclosure_patterns
            + self.completion_patterns
        )
        for pattern in all_patterns:
            if not pattern or len(pattern) > 512:
                raise ValueError("policy patterns must contain 1 to 512 characters")
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"invalid policy regular expression: {error}") from error
        return self


class PolicyDefinition(PolicyModel):
    """One versioned policy and its deterministic rule configuration."""

    policy_id: Annotated[StrictStr, Field(pattern=r"^[a-z][a-z0-9_.-]{2,80}$")]
    policy_version: Annotated[StrictStr, Field(min_length=1, max_length=32)]
    category: PolicyCategory
    description: Annotated[StrictStr, Field(min_length=1, max_length=500)]
    severity: Severity
    applicable_speaker_roles: tuple[SpeakerRole, ...]
    applicability_conditions: tuple[StrictStr, ...]
    detection_method: Literal["deterministic_rule", "deterministic_recognizer"]
    rule_configuration: PolicyRuleConfiguration
    evidence_requirements: tuple[StrictStr, ...]
    supports_deterministic_confirmation: StrictBool
    active: StrictBool

    @model_validator(mode="after")
    def require_applicable_roles(self) -> PolicyDefinition:
        if not self.applicable_speaker_roles:
            raise ValueError("policy must declare at least one applicable speaker role")
        if len(set(self.applicable_speaker_roles)) != len(self.applicable_speaker_roles):
            raise ValueError("applicable speaker roles must be unique")
        if (
            self.detection_method == "deterministic_recognizer"
            and self.rule_configuration.rule_kind != "recognizer"
        ):
            raise ValueError("deterministic recognizer policies require a recognizer rule")
        if (
            self.detection_method == "deterministic_rule"
            and self.rule_configuration.rule_kind == "recognizer"
        ):
            raise ValueError("deterministic rule policies cannot use a recognizer rule")
        return self


class PiiRecognizerDefinition(PolicyModel):
    """Versioned recognizer for a limited, explicit sensitive-data category."""

    recognizer_id: Annotated[StrictStr, Field(pattern=r"^[a-z][a-z0-9_.-]{2,80}$")]
    policy_id: StrictStr
    pii_type: PiiType
    severity: Severity
    pattern: Annotated[StrictStr, Field(min_length=1, max_length=512)]
    capture_group: StrictStr = "value"
    active: StrictBool = True

    @model_validator(mode="after")
    def validate_regex_capture(self) -> PiiRecognizerDefinition:
        try:
            compiled = re.compile(self.pattern)
        except re.error as error:
            raise ValueError(f"invalid PII regular expression: {error}") from error
        if self.capture_group not in compiled.groupindex:
            raise ValueError(
                f"PII pattern must define named capture group {self.capture_group!r}"
            )
        return self


class PolicyPack(PolicyModel):
    """A complete, content-addressed set of policy and PII definitions."""

    policy_set_version: Annotated[StrictStr, Field(min_length=1, max_length=32)]
    policies: tuple[PolicyDefinition, ...]
    pii_recognizers: tuple[PiiRecognizerDefinition, ...]

    @model_validator(mode="after")
    def validate_references_and_uniqueness(self) -> PolicyPack:
        policy_ids = [policy.policy_id for policy in self.policies]
        if len(policy_ids) != len(set(policy_ids)):
            raise ValueError("policy_id values must be unique within a policy set")
        recognizer_ids = [item.recognizer_id for item in self.pii_recognizers]
        if len(recognizer_ids) != len(set(recognizer_ids)):
            raise ValueError("recognizer_id values must be unique within a policy set")
        known_policy_ids = set(policy_ids)
        if any(
            recognizer.policy_id not in known_policy_ids
            for recognizer in self.pii_recognizers
        ):
            raise ValueError("every PII recognizer must refer to a registered policy")
        policies_by_id = {policy.policy_id: policy for policy in self.policies}
        if any(
            policies_by_id[recognizer.policy_id].category is not PolicyCategory.PRIVACY
            or policies_by_id[recognizer.policy_id].detection_method
            != "deterministic_recognizer"
            for recognizer in self.pii_recognizers
        ):
            raise ValueError("PII recognizers must refer to privacy recognizer policies")
        return self
