"""Shared deterministic test fixtures."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from voiceguard.main import create_app


@pytest.fixture
def app(tmp_path) -> FastAPI:
    from voiceguard.config import Settings

    return create_app(Settings(database_path=str(tmp_path / "voiceguard-test.sqlite3")))


@pytest.fixture
def client(app: FastAPI):
    with TestClient(app) as test_client:
        yield test_client
