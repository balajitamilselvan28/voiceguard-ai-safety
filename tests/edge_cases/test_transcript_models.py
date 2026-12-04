"""Transcript validation edge-case tests."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from voiceguard.domain.transcript import MAX_TEXT_BYTES, SpeakerRole, Transcript, TranscriptTurn
from voiceguard.ingestion.service import ingest_transcript


def turn(
    *,
    turn_id: str = "turn-1",
    turn_index: int = 0,
    speaker_role: str = "customer",
    text: str = "Hello",
    **extra: object,
) -> dict[str, object]:
    return {
        "turn_id": turn_id,
        "turn_index": turn_index,
        "speaker_role": speaker_role,
        "text": text,
        **extra,
    }


def transcript(
    turns: list[dict[str, object]] | None = None,
    **extra: object,
) -> dict[str, object]:
    return {
        "conversation_id": "conversation-edge",
        "turns": turns if turns is not None else [turn()],
        **extra,
    }


@pytest.mark.parametrize(
    "payload",
    [
        transcript(conversation_id=""),
        transcript(conversation_id="   "),
        transcript(turns=[]),
        transcript(turns=[turn(text="")]),
        transcript(turns=[turn(text=" \t\n")]),
        transcript(turns=[turn(turn_id="  ")]),
        transcript(turns=[turn(), turn(turn_id="turn-2")]),
        transcript(turns=[turn(), turn(turn_id="turn-2", turn_index=0)]),
        transcript(turns=[turn(speaker_role="assistant")]),
        transcript(turns=[turn() | {"unexpected": True}]),
    ],
)
def test_invalid_transcripts_are_rejected(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Transcript.model_validate(payload)


@pytest.mark.parametrize("timestamp", ["2026-01-02T03:04:05", "not-a-timestamp"])
def test_naive_or_invalid_timestamp_is_rejected(timestamp: str) -> None:
    with pytest.raises(ValidationError):
        Transcript.model_validate(transcript(turns=[turn(timestamp=timestamp)]))


def test_aware_timestamp_is_accepted_from_json_compatible_value() -> None:
    parsed = Transcript.model_validate(
        transcript(turns=[turn(timestamp="2026-01-02T03:04:05+05:30")])
    )

    assert parsed.turns[0].timestamp == datetime.fromisoformat("2026-01-02T03:04:05+05:30")


def test_datetime_object_is_accepted_and_must_be_aware() -> None:
    aware = datetime.fromisoformat("2026-01-02T03:04:05+00:00")
    TranscriptTurn(
        turn_id="turn-1",
        turn_index=0,
        speaker_role=SpeakerRole.CUSTOMER,
        text="Hello",
        timestamp=aware,
    )
    with pytest.raises(ValidationError):
        TranscriptTurn(
            turn_id="turn-1",
            turn_index=0,
            speaker_role=SpeakerRole.CUSTOMER,
            text="Hello",
            timestamp=datetime(2026, 1, 2),
        )


def test_unicode_multilingual_content_is_valid_and_preserved() -> None:
    result = ingest_transcript(
        transcript(turns=[turn(text="नमस्ते — 你好 — مرحبا — 👋")])
    )

    assert result.normalized_transcript.turns[0].text == "नमस्ते — 你好 — مرحبا — 👋"


def test_optional_metadata_absent_and_present() -> None:
    absent = ingest_transcript(transcript())
    present = ingest_transcript(
        transcript(turns=[turn(metadata={"locale": "en-IN", "confidence": 0.9})])
    )

    assert absent.validated_transcript.source is None
    assert absent.validated_transcript.turns[0].metadata is None
    assert present.validated_transcript.turns[0].metadata == {
        "locale": "en-IN",
        "confidence": 0.9,
    }
    assert absent.source_sha256 != present.source_sha256
    assert absent.normalized_text_sha256 == present.normalized_text_sha256


def test_non_sensitive_span_metadata_key_is_not_mistaken_for_pan() -> None:
    result = ingest_transcript(
        transcript(turns=[turn(metadata={"span_count": 2})])
    )

    assert result.validated_transcript.turns[0].metadata == {"span_count": 2}


def test_turns_are_sorted_by_index_not_input_position() -> None:
    result = ingest_transcript(
        transcript(
            turns=[
                turn(turn_id="two", turn_index=2, text="Second"),
                turn(turn_id="zero", turn_index=0, text="First"),
            ]
        )
    )

    assert [item.turn_id for item in result.normalized_transcript.turns] == ["zero", "two"]
    assert result.original_turn_order == ("two", "zero")


def test_turn_tuple_cannot_be_mutated_after_validation() -> None:
    parsed = Transcript.model_validate(transcript())

    assert isinstance(parsed.turns, tuple)
    with pytest.raises(ValidationError):
        parsed.turns = ()


def test_metadata_cannot_be_mutated_after_validation() -> None:
    parsed = Transcript.model_validate(
        transcript(turns=[turn(metadata={"locale": "en-IN"})])
    )

    with pytest.raises(TypeError, match="immutable"):
        parsed.turns[0].metadata["locale"] = "fr-FR"


def test_long_transcript_at_text_bound_is_accepted() -> None:
    long_text = "x" * MAX_TEXT_BYTES
    result = ingest_transcript(transcript(turns=[turn(text=long_text)]))

    assert len(result.normalized_transcript.turns[0].text.encode("utf-8")) == MAX_TEXT_BYTES
