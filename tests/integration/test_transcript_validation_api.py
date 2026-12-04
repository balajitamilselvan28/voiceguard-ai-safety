"""Transcript-validation endpoint integration tests."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from voiceguard.api.routes import MAX_TRANSCRIPT_REQUEST_BYTES
from voiceguard.ingestion.service import ingest_transcript

SAMPLE_DIR = Path(__file__).parents[2] / "data" / "samples"


def valid_payload() -> dict[str, object]:
    return {
        "conversation_id": "conversation-api",
        "turns": [
            {
                "turn_id": "turn-0",
                "turn_index": 0,
                "speaker_role": "customer",
                "text": "Fictional account 00001234 is being discussed.",
            }
        ],
    }


def test_validate_endpoint_returns_metadata_without_transcript_text(client: TestClient) -> None:
    response = client.post("/v1/transcripts/validate", json=valid_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["accepted_turn_count"] == 1
    assert body["turn_order"] == [{"turn_id": "turn-0", "turn_index": 0}]
    assert "Fictional account" not in response.text
    assert len(body["source_sha256"]) == 64
    assert len(body["normalized_text_sha256"]) == 64


def test_invalid_transcript_returns_structured_validation_errors(
    client: TestClient,
) -> None:
    payload = valid_payload()
    payload["turns"] = []

    response = client.post("/v1/transcripts/validate", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_transcript"
    assert response.json()["error"]["details"]
    assert response.json().get("valid") is not True


def test_invalid_json_returns_client_error(client: TestClient) -> None:
    response = client.post(
        "/v1/transcripts/validate",
        content=b'{"conversation_id":',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_json"


def test_oversized_request_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/transcripts/validate",
        content=b" " * (MAX_TRANSCRIPT_REQUEST_BYTES + 1),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def test_large_transcript_below_request_limit_is_accepted(client: TestClient) -> None:
    payload = valid_payload()
    payload["turns"][0]["text"] = "x" * (60 * 1024)

    response = client.post("/v1/transcripts/validate", json=payload)

    assert response.status_code == 200
    assert response.json()["accepted_turn_count"] == 1


@pytest.mark.parametrize(
    "filename",
    [
        "normal_conversation.json",
        "fictional_customer_pii.json",
        "unknown_speaker.json",
        "safe_refusal.json",
    ],
)
def test_fictional_valid_sample_fixtures_are_accepted(filename: str) -> None:
    payload = json.loads((SAMPLE_DIR / filename).read_text(encoding="utf-8"))

    result = ingest_transcript(payload)

    assert result.accepted_turn_count >= 1


def test_invalid_sample_fixture_is_rejected() -> None:
    payload = json.loads((SAMPLE_DIR / "invalid_transcript.json").read_text(encoding="utf-8"))

    with pytest.raises(ValidationError):
        ingest_transcript(payload)
