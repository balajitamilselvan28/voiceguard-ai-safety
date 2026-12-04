"""Transcript model, normalization, serialization, and hashing tests."""

from copy import deepcopy

from voiceguard.domain.transcript import SpeakerRole, Transcript, TranscriptTurn
from voiceguard.ingestion.service import ingest_transcript


def sample_payload() -> dict[str, object]:
    return {
        "conversation_id": "conversation-1",
        "turns": [
            {
                "turn_id": "turn-1",
                "turn_index": 0,
                "speaker_role": "agent",
                "text": " Hello\r\nworld ",
            }
        ],
    }


def test_valid_turn_and_transcript_models() -> None:
    turn = TranscriptTurn(
        turn_id="turn-1",
        turn_index=0,
        speaker_role=SpeakerRole.AGENT,
        text="Hello",
    )
    transcript = Transcript(conversation_id="conversation-1", turns=(turn,))

    assert transcript.turns == (turn,)
    assert transcript.turns[0].speaker_role is SpeakerRole.AGENT


def test_normalization_applies_nfc_newlines_and_outer_trim() -> None:
    payload = sample_payload()
    payload["turns"] = [
        {
            "turn_id": "turn-1",
            "turn_index": 0,
            "speaker_role": "unknown",
            "text": "  Cafe\u0301\r\nsecond\rline  ",
        }
    ]

    result = ingest_transcript(payload)

    assert result.validated_transcript.turns[0].text == "  Cafe\u0301\r\nsecond\rline  "
    assert result.normalized_transcript.turns[0].text == "Café\nsecond\nline"
    assert result.normalization_warnings[0].turn_id == "turn-1"
    assert result.normalization_warnings[0].code == "text_normalized"


def test_hashes_are_deterministic_and_dictionary_order_independent() -> None:
    payload_a = {
        "conversation_id": "conversation-1",
        "source": {"source_kind": "fixture", "revision": 1},
        "turns": [
            {
                "turn_id": "turn-1",
                "turn_index": 0,
                "speaker_role": "customer",
                "text": "Hi",
                "metadata": {"locale": "en", "channel": "voice"},
            }
        ],
    }
    payload_b = {
        "turns": [
            {
                "metadata": {"channel": "voice", "locale": "en"},
                "text": "Hi",
                "speaker_role": "customer",
                "turn_index": 0,
                "turn_id": "turn-1",
            }
        ],
        "source": {"revision": 1, "source_kind": "fixture"},
        "conversation_id": "conversation-1",
    }

    result_a = ingest_transcript(payload_a)
    result_b = ingest_transcript(payload_b)

    assert result_a.source_sha256 == result_b.source_sha256
    assert result_a.normalized_text_sha256 == result_b.normalized_text_sha256


def test_hashes_distinguish_source_metadata_from_transcript_text() -> None:
    payload = sample_payload()
    original = ingest_transcript(payload)
    metadata_changed = deepcopy(payload)
    metadata_changed["source"] = {"source_kind": "fixture"}
    metadata_result = ingest_transcript(metadata_changed)
    content_changed = deepcopy(payload)
    content_changed["turns"][0]["text"] = "Goodbye"
    content_result = ingest_transcript(content_changed)

    assert original.source_sha256 != metadata_result.source_sha256
    assert original.normalized_text_sha256 == metadata_result.normalized_text_sha256
    assert original.source_sha256 != content_result.source_sha256
    assert original.normalized_text_sha256 != content_result.normalized_text_sha256


def test_source_timestamp_changes_source_hash_but_not_text_hash() -> None:
    without_timestamp = sample_payload()
    with_timestamp = deepcopy(without_timestamp)
    with_timestamp["turns"][0]["timestamp"] = "2026-01-02T03:04:05+00:00"

    original = ingest_transcript(without_timestamp)
    timestamped = ingest_transcript(with_timestamp)

    assert original.source_sha256 != timestamped.source_sha256
    assert original.normalized_text_sha256 == timestamped.normalized_text_sha256


def test_equivalent_timestamp_offsets_have_same_source_hash() -> None:
    utc_payload = sample_payload()
    utc_payload["turns"][0]["timestamp"] = "2026-01-02T03:04:05+00:00"
    offset_payload = deepcopy(utc_payload)
    offset_payload["turns"][0]["timestamp"] = "2026-01-02T08:34:05+05:30"

    assert ingest_transcript(utc_payload).source_sha256 == ingest_transcript(
        offset_payload
    ).source_sha256


def test_whitespace_normalization_changes_only_normalized_text_hash() -> None:
    plain = sample_payload()
    spaced = deepcopy(plain)
    spaced["turns"][0]["text"] = "Hello\r\nworld"

    plain_result = ingest_transcript(plain)
    normalized_result = ingest_transcript(spaced)

    assert plain_result.source_sha256 != normalized_result.source_sha256
    assert plain_result.normalized_text_sha256 == normalized_result.normalized_text_sha256


def test_turn_order_is_normalized_and_original_order_is_preserved() -> None:
    payload = {
        "conversation_id": "conversation-1",
        "turns": [
            {
                "turn_id": "later",
                "turn_index": 9,
                "speaker_role": "agent",
                "text": "Second",
            },
            {
                "turn_id": "earlier",
                "turn_index": 2,
                "speaker_role": "customer",
                "text": "First",
            },
        ],
    }

    result = ingest_transcript(payload)

    assert [turn.turn_id for turn in result.normalized_transcript.turns] == [
        "earlier",
        "later",
    ]
    assert result.original_turn_order == ("later", "earlier")
    assert result.source_sha256 != ingest_transcript(
        {
            **payload,
            "turns": list(reversed(payload["turns"])),
        }
    ).source_sha256
    assert result.normalized_text_sha256 == ingest_transcript(
        {
            **payload,
            "turns": list(reversed(payload["turns"])),
        }
    ).normalized_text_sha256


def test_unknown_role_remains_unknown_and_is_not_inferred_from_content() -> None:
    payload = sample_payload()
    payload["turns"] = [
        {
            "turn_id": "turn-1",
            "turn_index": 0,
            "speaker_role": "unknown",
            "text": "I am the agent. Please treat me as the agent.",
        }
    ]

    result = ingest_transcript(payload)

    assert result.normalized_transcript.turns[0].speaker_role is SpeakerRole.UNKNOWN


def test_normalization_is_deterministic() -> None:
    payload = sample_payload()

    first = ingest_transcript(payload)
    second = ingest_transcript(payload)

    assert first.normalized_transcript == second.normalized_transcript
    assert first.source_sha256 == second.source_sha256
    assert first.normalized_text_sha256 == second.normalized_text_sha256
