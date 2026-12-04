"""Typed output and warning models for transcript ingestion."""

from typing import Literal

from pydantic import Field, StrictInt, StrictStr

from voiceguard.domain.transcript import StrictModel, Transcript


class NormalizationWarning(StrictModel):
    """A non-fatal normalization note that contains no transcript content."""

    code: Literal["text_normalized"]
    turn_id: StrictStr


class TranscriptIngestionResult(StrictModel):
    """Validated and normalized transcript with deterministic provenance hashes."""

    validated_transcript: Transcript
    normalized_transcript: Transcript
    source_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_text_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    accepted_turn_count: StrictInt = Field(ge=1)
    normalization_warnings: tuple[NormalizationWarning, ...]
    schema_version: StrictStr
    original_turn_order: tuple[StrictStr, ...]
