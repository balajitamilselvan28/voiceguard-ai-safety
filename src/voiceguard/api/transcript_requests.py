"""Shared bounded request parsing for transcript API endpoints."""

import json

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.ingestion.service import TranscriptPayloadError, ingest_transcript

MAX_TRANSCRIPT_REQUEST_BYTES = 256 * 1024


class TranscriptRequestError(ValueError):
    """Safe client-facing error raised while reading or validating a transcript."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: list[dict[str, object]] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.details = details


def transcript_request_error_response(error: TranscriptRequestError) -> JSONResponse:
    body: dict[str, object] = {
        "code": error.code,
        "message": str(error),
    }
    if error.details is not None:
        body["details"] = error.details
    return JSONResponse(
        status_code=error.status_code,
        content={"error": body},
    )


async def ingest_request(request: Request) -> TranscriptIngestionResult:
    """Read a bounded JSON body and run the existing transcript ingestion layer."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            length = int(content_length)
            if length < 0:
                raise TranscriptRequestError(
                    400,
                    "invalid_content_length",
                    "Content-Length must be a non-negative integer",
                )
            if length > MAX_TRANSCRIPT_REQUEST_BYTES:
                raise TranscriptRequestError(
                    413,
                    "request_too_large",
                    f"Request body must not exceed {MAX_TRANSCRIPT_REQUEST_BYTES} bytes",
                )
        except ValueError as error:
            if isinstance(error, TranscriptRequestError):
                raise
            raise TranscriptRequestError(
                400,
                "invalid_content_length",
                "Content-Length must be an integer",
            ) from error

    body = bytearray()
    request_too_large = False
    async for chunk in request.stream():
        if not request_too_large:
            if len(body) + len(chunk) > MAX_TRANSCRIPT_REQUEST_BYTES:
                body.clear()
                request_too_large = True
            else:
                body.extend(chunk)
    if request_too_large:
        raise TranscriptRequestError(
            413,
            "request_too_large",
            f"Request body must not exceed {MAX_TRANSCRIPT_REQUEST_BYTES} bytes",
        )

    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise TranscriptRequestError(
            400,
            "invalid_json",
            "Request body must be valid UTF-8 JSON",
        ) from error

    try:
        return ingest_transcript(payload)
    except TranscriptPayloadError as error:
        raise TranscriptRequestError(422, "invalid_transcript", str(error)) from error
    except ValidationError as error:
        details = [
            {
                "location": list(item["loc"]),
                "code": item["type"],
                "message": item["msg"],
            }
            for item in error.errors(
                include_input=False,
                include_context=False,
                include_url=False,
            )
        ]
        raise TranscriptRequestError(
            422,
            "invalid_transcript",
            "Transcript validation failed",
            details=details,
        ) from error
