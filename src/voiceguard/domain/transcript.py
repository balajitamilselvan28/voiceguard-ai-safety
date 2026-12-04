"""Strict transcript domain models and input bounds."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

MAX_TURNS = 128
MAX_TEXT_BYTES = 64 * 1024
MAX_METADATA_KEYS = 16
MAX_METADATA_KEY_LENGTH = 64
MAX_METADATA_VALUE_LENGTH = 256
MAX_METADATA_BYTES = 4096
MAX_SOURCE_METADATA_KEYS = 8
MAX_SOURCE_METADATA_BYTES = 2048

JsonScalar = StrictStr | StrictInt | StrictFloat | StrictBool | None
Metadata = dict[StrictStr, JsonScalar]
_SENSITIVE_METADATA_KEY_PARTS = (
    "account",
    "address",
    "aadhaar",
    "birthdate",
    "card",
    "dob",
    "email",
    "name",
    "password",
    "phone",
    "pii",
    "pan",
    "secret",
    "ssn",
    "text",
    "token",
    "transcript",
)


class FrozenMetadata(dict[str, JsonScalar]):
    """JSON-serializable metadata mapping that cannot mutate after validation."""

    def __init__(self, value: Metadata) -> None:
        dict.__init__(self, value)

    @staticmethod
    def _reject_mutation(*_args: object, **_kwargs: object) -> None:
        _ = (_args, _kwargs)
        raise TypeError("transcript metadata is immutable")

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    clear = _reject_mutation
    pop = _reject_mutation
    popitem = _reject_mutation
    setdefault = _reject_mutation
    update = _reject_mutation
    __ior__ = _reject_mutation


class SpeakerRole(StrEnum):
    """Explicit role labels; the role is never inferred from utterance text."""

    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"
    UNKNOWN = "unknown"


class StrictModel(BaseModel):
    """Base model that rejects coercion and unrecognized fields."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def _validate_metadata(
    metadata: Metadata | None,
    *,
    max_keys: int,
    max_bytes: int,
) -> Metadata | None:
    if metadata is None:
        return None
    if len(metadata) > max_keys:
        raise ValueError(f"metadata must contain at most {max_keys} keys")

    for key, value in metadata.items():
        if not key.strip() or len(key) > MAX_METADATA_KEY_LENGTH:
            raise ValueError("metadata keys must be non-empty and at most 64 characters")
        key_parts = re.findall(r"[a-z0-9]+", key.casefold())
        if any(part in key_parts for part in _SENSITIVE_METADATA_KEY_PARTS):
            raise ValueError("metadata keys must not identify sensitive transcript fields")
        if isinstance(value, str) and len(value) > MAX_METADATA_VALUE_LENGTH:
            raise ValueError("metadata string values must be at most 256 characters")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("metadata numeric values must be finite")

    try:
        encoded_size = len(
            json.dumps(
                metadata,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            ).encode("utf-8")
        )
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise ValueError("metadata must contain valid JSON-compatible Unicode scalars") from error
    if encoded_size > max_bytes:
        raise ValueError(f"metadata must be at most {max_bytes} UTF-8 bytes")
    return FrozenMetadata(metadata)


class TranscriptTurn(StrictModel):
    """One source utterance with its stable evidence index."""

    turn_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    turn_index: Annotated[StrictInt, Field(ge=0)]
    speaker_role: SpeakerRole
    text: StrictStr
    timestamp: datetime | None = None
    metadata: Metadata | None = None

    @field_validator("turn_id")
    @classmethod
    def validate_turn_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("turn_id must not be empty or whitespace-only")
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ValueError("turn_id must contain valid UTF-8-compatible Unicode") from error
        return value

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        try:
            encoded = value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ValueError("text must contain valid UTF-8-compatible Unicode") from error
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        if len(encoded) > MAX_TEXT_BYTES:
            raise ValueError(f"text must be at most {MAX_TEXT_BYTES} UTF-8 bytes")
        return value

    @field_validator("timestamp", mode="before")
    @classmethod
    def parse_and_validate_timestamp(cls, value: object) -> datetime | None:
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError("timestamp must be a valid ISO-8601 datetime") from error
        if value is not None and not isinstance(value, datetime):
            raise ValueError("timestamp must be a datetime or ISO-8601 string")
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("timestamp must include a timezone")
        return value

    @field_validator("speaker_role", mode="before")
    @classmethod
    def parse_speaker_role(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return SpeakerRole(value)
            except ValueError:
                return value
        return value

    @field_validator("metadata")
    @classmethod
    def validate_turn_metadata(cls, value: Metadata | None) -> Metadata | None:
        return _validate_metadata(
            value,
            max_keys=MAX_METADATA_KEYS,
            max_bytes=MAX_METADATA_BYTES,
        )


class Transcript(StrictModel):
    """A validated transcript ordered by explicit, unique turn indices."""

    conversation_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    turns: Annotated[tuple[TranscriptTurn, ...], Field(min_length=1, max_length=MAX_TURNS)]
    source: Metadata | None = None
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime | None = None

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("conversation_id must not be empty or whitespace-only")
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ValueError(
                "conversation_id must contain valid UTF-8-compatible Unicode"
            ) from error
        return value

    @field_validator("source")
    @classmethod
    def validate_source_metadata(cls, value: Metadata | None) -> Metadata | None:
        return _validate_metadata(
            value,
            max_keys=MAX_SOURCE_METADATA_KEYS,
            max_bytes=MAX_SOURCE_METADATA_BYTES,
        )

    @field_validator("turns", mode="before")
    @classmethod
    def make_turns_immutable(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @field_validator("created_at", mode="before")
    @classmethod
    def parse_created_at(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError("created_at must be a valid ISO-8601 datetime") from error
        return value

    @field_validator("created_at")
    @classmethod
    def validate_created_at_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("created_at must include a timezone")
        return value

    @model_validator(mode="after")
    def validate_and_sort_turns(self) -> Transcript:
        turn_ids = [turn.turn_id for turn in self.turns]
        if len(turn_ids) != len(set(turn_ids)):
            raise ValueError("turn_id values must be unique within a transcript")

        turn_indices = [turn.turn_index for turn in self.turns]
        if len(turn_indices) != len(set(turn_indices)):
            raise ValueError("turn_index values must be unique within a transcript")

        object.__setattr__(
            self,
            "turns",
            tuple(sorted(self.turns, key=lambda turn: turn.turn_index)),
        )
        return self
