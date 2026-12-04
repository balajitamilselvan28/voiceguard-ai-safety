"""Package import and application construction tests."""

from fastapi import FastAPI

from voiceguard.main import app, create_app


def test_application_imports() -> None:
    assert isinstance(app, FastAPI)


def test_application_initializes() -> None:
    assert isinstance(create_app(), FastAPI)
