"""Deterministic idempotency keys and explicit pre-pipeline version identifiers."""

from __future__ import annotations

import hashlib
import json
import unicodedata

from voiceguard.domain.ingestion import TranscriptIngestionResult

POLICY_VERSION_ID = "policy-not-implemented-v1"
POLICY_VERSION_HASH = hashlib.sha256(
    b"voiceguard:policy:not-implemented:v1"
).hexdigest()
MODEL_VERSION_ID = "contextual-model-not-implemented-v1"
MODEL_VERSION_HASH = hashlib.sha256(
    b"voiceguard:contextual-model:not-implemented:v1"
).hexdigest()
PROCESSING_SCHEMA_VERSION = "processing-v1"


def generate_submission_key(
    ingestion: TranscriptIngestionResult,
    *,
    policy_version_hash: str = POLICY_VERSION_HASH,
    model_version_hash: str = MODEL_VERSION_HASH,
    processing_schema_version: str = PROCESSING_SCHEMA_VERSION,
) -> str:
    """Hash canonical transcript content and processing-version identities."""
    transcript = ingestion.normalized_transcript
    canonical = {
        "conversation_id": unicodedata.normalize("NFC", transcript.conversation_id.strip()),
        "turns": [
            {
                "turn_id": turn.turn_id,
                "turn_index": turn.turn_index,
                "speaker_role": turn.speaker_role.value,
                "text": turn.text,
            }
            for turn in transcript.turns
        ],
        "source_sha256": ingestion.source_sha256,
        "policy_version_hash": policy_version_hash,
        "processing_schema_version": processing_schema_version,
        "model_version_hash": model_version_hash,
    }
    serialized = json.dumps(
        canonical,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8", errors="strict")
    return hashlib.sha256(serialized).hexdigest()
