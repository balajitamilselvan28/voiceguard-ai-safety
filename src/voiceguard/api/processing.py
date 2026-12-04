"""Metadata-only end-to-end transcript safety processing endpoint."""

import sqlite3

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from voiceguard.api.transcript_requests import (
    TranscriptRequestError,
    ingest_request,
    transcript_request_error_response,
)
from voiceguard.domain.transcript import Transcript
from voiceguard.processing.models import ProcessingStatus
from voiceguard.processing.service import PolicySetUnavailable
from voiceguard.storage.models import (
    DatabaseBusyError,
    IdempotencyConflict,
    InvalidIdempotencyKey,
)

router = APIRouter(tags=["processing"])


@router.post(
    "/v1/process",
    responses={
        503: {
            "description": (
                "Processing could not complete. The metadata response identifies the failure, "
                "whether analysis is complete, and any unavailable detector components."
            )
        }
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": Transcript.model_json_schema()}},
        }
    },
)
async def process_transcript(request: Request) -> JSONResponse:
    """Submit and process one transcript, returning metadata and counts only."""
    try:
        ingestion = await ingest_request(request)
    except TranscriptRequestError as error:
        return transcript_request_error_response(error)

    try:
        result = request.app.state.processing_service.process(
            ingestion,
            idempotency_key=request.headers.get("idempotency-key"),
        )
    except InvalidIdempotencyKey:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "invalid_idempotency_key",
                    "message": "Idempotency-Key must contain 1 to 128 safe characters",
                }
            },
        )
    except IdempotencyConflict:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "idempotency_conflict",
                    "message": "Idempotency-Key was already used for different input",
                }
            },
        )
    except PolicySetUnavailable:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "policy_set_unavailable",
                    "message": "The configured policy set is unavailable",
                }
            },
        )
    except (DatabaseBusyError, sqlite3.Error):
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "database_unavailable",
                    "message": "Processing storage is temporarily unavailable",
                }
            },
        )

    if result.processing_status is ProcessingStatus.COMPLETED:
        status_code = 200
    elif result.processing_status is ProcessingStatus.PROCESSING:
        status_code = 202
    else:
        status_code = 503
    return JSONResponse(status_code=status_code, content=result.metadata())
