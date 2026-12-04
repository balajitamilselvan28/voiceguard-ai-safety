"""Machine-tested transcript ingestion invariants."""

import logging
from io import StringIO

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from voiceguard.config import Settings
from voiceguard.domain.transcript import SpeakerRole, Transcript
from voiceguard.ingestion.service import ingest_transcript
from voiceguard.main import create_app
from voiceguard.observability.logging import logger


def payload(text: str = "Sensitive marker account 12345678") -> dict[str, object]:
    return {
        "conversation_id": "conversation-invariant",
        "turns": [
            {
                "turn_id": "turn-a",
                "turn_index": 0,
                "speaker_role": "unknown",
                "text": text,
            }
        ],
    }


def test_invalid_transcript_never_reaches_normalization() -> None:
    with pytest.raises(ValidationError):
        ingest_transcript(payload("   "))


def test_accepted_turn_ids_and_indices_are_unique() -> None:
    result = ingest_transcript(payload())
    turns = result.normalized_transcript.turns

    assert all(turn.turn_id for turn in turns)
    assert len({turn.turn_id for turn in turns}) == len(turns)
    assert len({turn.turn_index for turn in turns}) == len(turns)


def test_unknown_role_never_changes_to_agent_or_customer() -> None:
    result = ingest_transcript(payload("The text says the speaker is an agent"))

    assert result.normalized_transcript.turns[0].speaker_role is SpeakerRole.UNKNOWN


def test_api_does_not_log_transcript_content(monkeypatch, caplog, tmp_path) -> None:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    monkeypatch.setattr(logger, "handlers", [handler])
    monkeypatch.setattr(logger, "level", logging.INFO)
    monkeypatch.setattr(logger, "propagate", False)
    sensitive_text = "Sensitive marker account 12345678"

    settings = Settings(database_path=str(tmp_path / "logging-test.sqlite3"))
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/transcripts/validate",
            json=payload(sensitive_text),
        )
        submission_response = client.post(
            "/v1/submissions",
            json=payload(sensitive_text),
        )

    assert response.status_code == 200
    assert submission_response.status_code == 201
    assert sensitive_text not in stream.getvalue()
    assert sensitive_text not in caplog.text


def test_transcript_rejects_duplicate_ids_and_indices() -> None:
    duplicate_id = payload()
    duplicate_id["turns"] = [
        {
            "turn_id": "duplicate",
            "turn_index": 0,
            "speaker_role": "agent",
            "text": "First",
        },
        {
            "turn_id": "duplicate",
            "turn_index": 1,
            "speaker_role": "customer",
            "text": "Second",
        },
    ]
    with pytest.raises(ValidationError):
        Transcript.model_validate(duplicate_id)

    duplicate_index = payload()
    duplicate_index["turns"] = [
        {
            "turn_id": "first",
            "turn_index": 0,
            "speaker_role": "agent",
            "text": "First",
        },
        {
            "turn_id": "second",
            "turn_index": 0,
            "speaker_role": "customer",
            "text": "Second",
        },
    ]
    with pytest.raises(ValidationError):
        Transcript.model_validate(duplicate_index)
