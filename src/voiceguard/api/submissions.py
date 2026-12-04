"""Metadata-only submission endpoints backed by the SQLite repository."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from voiceguard.api.transcript_requests import (
    TranscriptRequestError,
    ingest_request,
    transcript_request_error_response,
)
from voiceguard.storage.models import SubmissionNotFound, SubmissionRecord

router = APIRouter(prefix="/v1/submissions", tags=["submissions"])


def _submission_response(
    submission: SubmissionRecord,
    *,
    duplicate: bool | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "submission_id": submission.submission_id,
        "state": submission.state.value,
        "attempt_count": submission.attempt_count,
        "created_at": submission.created_at,
        "updated_at": submission.updated_at,
        "source_sha256": submission.source_sha256,
        "normalized_text_sha256": submission.normalized_text_sha256,
        "transcript_schema_version": submission.transcript_schema_version,
        "policy_version_id": submission.policy_version_id,
        "model_version_id": submission.model_version_id,
        "audit_id": submission.audit_id,
        "failure_category": submission.failure_category,
        "next_retry_at": submission.next_retry_at,
    }
    if duplicate is not None:
        result["duplicate"] = duplicate
    return result


@router.post("")
async def create_submission(request: Request) -> JSONResponse:
    """Validate and durably accept a transcript without starting audit processing."""
    try:
        ingestion = await ingest_request(request)
    except TranscriptRequestError as error:
        return transcript_request_error_response(error)

    creation = request.app.state.repository.create_or_get_submission(ingestion)
    status_code = 200 if creation.duplicate else 201
    return JSONResponse(
        status_code=status_code,
        content=_submission_response(creation.submission, duplicate=creation.duplicate),
    )


@router.get("/{submission_id}")
def get_submission(submission_id: str, request: Request) -> JSONResponse:
    """Return submission state and audit metadata without exposing transcript payload."""
    try:
        submission = request.app.state.repository.get_submission(submission_id)
    except SubmissionNotFound:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "submission_not_found"}},
        )
    if submission is None:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "submission_not_found"}},
        )
    return JSONResponse(content=_submission_response(submission))
