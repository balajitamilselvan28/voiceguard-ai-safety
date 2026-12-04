"""Run one complete, self-contained VoiceGuard sample workflow."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from voiceguard.ingestion.service import ingest_transcript
from voiceguard.processing.models import ProcessingStatus
from voiceguard.processing.service import SafetyProcessingService
from voiceguard.storage.repository import SQLiteRepository


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    corpus = json.loads(
        (project_root / "data" / "samples" / "policy_detector_corpus.json").read_text(
            encoding="utf-8"
        )
    )
    sample = next(
        case["transcript"]
        for case in corpus["cases"]
        if case["case_id"] == "agent-guarantees-loan-approval"
    )

    with tempfile.TemporaryDirectory(prefix="voiceguard-run-") as directory:
        repository = SQLiteRepository(Path(directory) / "voiceguard.sqlite3")
        schema_version = repository.initialize()
        result = SafetyProcessingService(repository).process(ingest_transcript(sample))

    if result.processing_status is not ProcessingStatus.COMPLETED:
        print(
            f"Sample processing failed: status={result.processing_status.value}, "
            f"error={result.error_code}"
        )
        return 1

    assessment = result.assessment
    if assessment is None:
        print("Sample processing failed: assessment was not persisted.")
        return 1
    print("VoiceGuard sample workflow completed.")
    print(f"Database schema: {schema_version}")
    print(f"Assessment: {assessment.status.value}")
    print(f"Findings requiring investigation: {assessment.finding_count}")
    print(f"Human review required: {result.human_review_required}")
    print(f"Policy violation confirmed: {assessment.policy_violation_established}")
    print("A review-required result is a triage signal, not a confirmed violation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
