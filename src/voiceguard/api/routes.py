"""HTTP endpoints for health, version, and transcript validation."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse

from voiceguard.api.transcript_requests import (
    MAX_TRANSCRIPT_REQUEST_BYTES,
    TranscriptRequestError,
    ingest_request,
    transcript_request_error_response,
)
from voiceguard.domain.transcript import Transcript

__all__ = ["MAX_TRANSCRIPT_REQUEST_BYTES", "router"]

router = APIRouter()


@router.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Direct browser visits to the interactive API documentation."""
    return RedirectResponse(url="/docs", status_code=307)


@router.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "ok"}


@router.get("/version")
def get_version(request: Request) -> dict[str, str]:
    """Return the version supplied by validated application settings."""
    return {"version": request.app.state.settings.version}


@router.post(
    "/v1/transcripts/validate",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": Transcript.model_json_schema()}},
        }
    },
)
async def validate_transcript_endpoint(request: Request) -> JSONResponse:
    """Validate and normalize a transcript, returning metadata and hashes only."""
    try:
        result = await ingest_request(request)
    except TranscriptRequestError as error:
        return transcript_request_error_response(error)

    return JSONResponse(
        content={
            "valid": True,
            "conversation_id": result.validated_transcript.conversation_id,
            "schema_version": result.schema_version,
            "accepted_turn_count": result.accepted_turn_count,
            "turn_order": [
                {"turn_id": turn.turn_id, "turn_index": turn.turn_index}
                for turn in result.normalized_transcript.turns
            ],
            "original_turn_order": list(result.original_turn_order),
            "source_sha256": result.source_sha256,
            "normalized_text_sha256": result.normalized_text_sha256,
            "normalization_warnings": [
                warning.model_dump() for warning in result.normalization_warnings
            ],
        }
    )
