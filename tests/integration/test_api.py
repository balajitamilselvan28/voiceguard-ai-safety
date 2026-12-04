"""HTTP API integration tests."""

from fastapi.testclient import TestClient

from voiceguard.config import Settings
from voiceguard.main import create_app


def test_root_redirects_to_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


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
        docs_response = client.get("/docs")
        response = client.get("/openapi.json")

    assert docs_response.status_code == 200
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "VoiceGuard"
    assert "/v1/transcripts/validate" in response.json()["paths"]
