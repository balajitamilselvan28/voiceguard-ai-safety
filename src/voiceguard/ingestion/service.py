"""Transcript validation, normalization, and provenance hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from voiceguard.domain.ingestion import NormalizationWarning, TranscriptIngestionResult
from voiceguard.domain.transcript import Transcript, TranscriptTurn
from voiceguard.ingestion.normalization import normalize_text


class TranscriptPayloadError(ValueError):
    """Raised when payload structure is not a JSON object with a turns array."""


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize a JSON value canonically for hashing."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8", errors="strict")


def _timestamp_value(value: datetime | None) -> str | None:
    if value is None:
        return None
    utc_value = value.astimezone(UTC)
    return utc_value.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _turn_source_value(turn: TranscriptTurn) -> dict[str, Any]:
    return {
        "turn_id": turn.turn_id,
        "turn_index": turn.turn_index,
        "speaker_role": turn.speaker_role.value,
        "text": turn.text,
        "timestamp": _timestamp_value(turn.timestamp),
        "metadata": turn.metadata,
    }


def _source_hash(
    transcript: Transcript,
    original_turn_order: tuple[str, ...],
) -> str:
    turns_by_id = {turn.turn_id: turn for turn in transcript.turns}
    canonical_source = {
        "conversation_id": transcript.conversation_id,
        "turns": [_turn_source_value(turns_by_id[turn_id]) for turn_id in original_turn_order],
        "source": transcript.source,
        "schema_version": transcript.schema_version,
        "created_at": _timestamp_value(transcript.created_at),
    }
    return hashlib.sha256(_canonical_json_bytes(canonical_source)).hexdigest()


def normalized_text_sha256(transcript: Transcript) -> str:
    """Return the canonical hash used for normalized transcript provenance."""
    canonical_text = {
        "conversation_id": transcript.conversation_id,
        "schema_version": transcript.schema_version,
        "turns": [
            {
                "turn_id": turn.turn_id,
                "turn_index": turn.turn_index,
                "speaker_role": turn.speaker_role.value,
                "text": turn.text,
            }
            for turn in transcript.turns
        ],
    }
    return hashlib.sha256(_canonical_json_bytes(canonical_text)).hexdigest()


def validate_transcript(payload: object) -> tuple[Transcript, tuple[str, ...]]:
    """Validate a payload and retain the turn order supplied by its caller."""
    if not isinstance(payload, Mapping):
        raise TranscriptPayloadError("transcript payload must be a JSON object")

    supplied_turns = payload.get("turns")
    if not isinstance(supplied_turns, list):
        raise TranscriptPayloadError("transcript turns must be a JSON array")
    original_turn_order = tuple(
        turn["turn_id"]
        for turn in supplied_turns
        if isinstance(turn, Mapping) and isinstance(turn.get("turn_id"), str)
    )

    transcript = Transcript.model_validate(payload)
    return transcript, original_turn_order


def ingest_transcript(payload: object) -> TranscriptIngestionResult:
    """Validate, normalize, and hash one transcript without logging its contents.

    `source_sha256` covers validated fields in their original input turn order.
    Optional fields are always serialized as null when absent. Timestamps are
    canonicalized to UTC with microsecond precision, metadata object keys are
    sorted, and arrays preserve their input order.

    `normalized_text_sha256` covers conversation ID, schema version, and
    normalized turns ordered by turn_index. It excludes timestamps, source
    metadata, and turn metadata. Thus, source/provenance changes affect the
    source hash, while only transcript identity, speaker role, order, or text
    changes affect the normalized-text hash.
    """
    transcript, original_turn_order = validate_transcript(payload)
    warnings: list[NormalizationWarning] = []
    normalized_turns: list[TranscriptTurn] = []
    for turn in transcript.turns:
        normalized_text = normalize_text(turn.text)
        if normalized_text != turn.text:
            warnings.append(NormalizationWarning(code="text_normalized", turn_id=turn.turn_id))
        normalized_turns.append(turn.model_copy(update={"text": normalized_text}))

    normalized_transcript = transcript.model_copy(update={"turns": tuple(normalized_turns)})
    return TranscriptIngestionResult(
        validated_transcript=transcript,
        normalized_transcript=normalized_transcript,
        source_sha256=_source_hash(transcript, original_turn_order),
        normalized_text_sha256=normalized_text_sha256(normalized_transcript),
        accepted_turn_count=len(transcript.turns),
        normalization_warnings=tuple(warnings),
        schema_version=transcript.schema_version,
        original_turn_order=original_turn_order,
    )
