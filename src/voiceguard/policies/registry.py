"""Loading, validating, and fingerprinting policy definitions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from voiceguard.policies.models import PiiRecognizerDefinition, PolicyDefinition, PolicyPack


class PolicyRegistryError(ValueError):
    """Raised when a policy definition file cannot be loaded or validated."""


class PolicyRegistry:
    """Immutable registry with a stable fingerprint for policy-version tracing."""

    def __init__(self, pack: PolicyPack, *, sha256: str) -> None:
        self.pack = pack
        self.sha256 = sha256
        self._policies = {policy.policy_id: policy for policy in pack.policies}

    @classmethod
    def load(cls, path: str | Path | None = None) -> PolicyRegistry:
        """Load the default JSON pack or a supplied pack and validate all rules."""
        definition_path = (
            Path(path)
            if path is not None
            else Path(__file__).with_name("policy_set_v1.json")
        )
        try:
            source = definition_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise PolicyRegistryError(
                f"unable to read policy definition file: {definition_path}"
            ) from error
        try:
            parsed = json.loads(source)
        except json.JSONDecodeError as error:
            raise PolicyRegistryError(
                f"invalid JSON in policy definition file at line {error.lineno}"
            ) from error
        try:
            pack = PolicyPack.model_validate_json(source)
        except ValidationError as error:
            raise PolicyRegistryError("policy definition validation failed") from error

        canonical = json.dumps(
            parsed,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8", errors="strict")
        return cls(pack, sha256=hashlib.sha256(canonical).hexdigest())

    @property
    def policy_set_version(self) -> str:
        return self.pack.policy_set_version

    @property
    def active_policies(self) -> tuple[PolicyDefinition, ...]:
        return tuple(policy for policy in self.pack.policies if policy.active)

    @property
    def active_pii_recognizers(self) -> tuple[PiiRecognizerDefinition, ...]:
        return tuple(
            item
            for item in self.pack.pii_recognizers
            if item.active and self._policies[item.policy_id].active
        )

    def get(self, policy_id: str) -> PolicyDefinition:
        try:
            return self._policies[policy_id]
        except KeyError as error:
            raise PolicyRegistryError(f"unknown policy identifier: {policy_id}") from error
