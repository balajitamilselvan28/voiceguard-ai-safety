"""HTTP API integration tests."""

from fastapi.testclient import TestClient

from voiceguard.config import Settings
from voiceguard.main import create_app


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version_endpoint_returns_project_version(client: TestClient) -> None:
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {"version": "0.1.0"}


def test_openapi_document_is_available(tmp_path) -> None:
    settings = Settings(database_path=str(tmp_path / "openapi.sqlite3"))
    with TestClient(create_app(settings)) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "VoiceGuard"
    assert "/v1/transcripts/validate" in response.json()["paths"]
