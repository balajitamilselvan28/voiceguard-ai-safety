"""Reproducible loopback HTTP benchmark for end-to-end processing."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import json
import math
import os
import platform
import socket
import sqlite3
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from http.client import HTTPConnection, HTTPException
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import uvicorn

from voiceguard.config import Settings
from voiceguard.contextual.models import (
    CONTEXTUAL_MODEL_SHA256,
    CONTEXTUAL_MODEL_VERSION,
    ContextualDetectionOutput,
)
from voiceguard.contextual.service import ContextualSafetyDetector
from voiceguard.detectors.models import DetectionResult, DetectorExecutionMetadata
from voiceguard.domain.ingestion import TranscriptIngestionResult
from voiceguard.main import create_app
from voiceguard.policies.registry import PolicyRegistry
from voiceguard.processing.service import SafetyProcessingService

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DETECTION_WARNINGS = (
    "Contextual model inference was disabled for the deterministic-only benchmark.",
)


@dataclass(frozen=True)
class RequestPlan:
    due_at: float
    kind: str
    payload: dict[str, Any]
    idempotency_key: str


@dataclass(frozen=True)
class RequestOutcome:
    status_code: int
    kind: str
    latency_ms: float
    service_latency_ms: float
    dispatch_delay_ms: float
    processing_status: str | None
    error_code: str | None
    duplicate: bool


class DeterministicOnlyContextualDetector:
    """Keep the orchestrator contract while excluding classifier inference."""

    model_version = CONTEXTUAL_MODEL_VERSION
    model_sha256 = CONTEXTUAL_MODEL_SHA256

    def __init__(self, registry: PolicyRegistry) -> None:
        self.registry = registry

    def detect(self, ingestion: TranscriptIngestionResult) -> ContextualDetectionOutput:
        transcript = ingestion.normalized_transcript
        detection = DetectionResult(
            conversation_id=transcript.conversation_id,
            policy_set_version=self.registry.policy_set_version,
            policy_set_sha256=self.registry.sha256,
            transcript_sha256=ingestion.normalized_text_sha256,
            finding_count=0,
            findings=(),
            execution_metadata=DetectorExecutionMetadata(
                detectors_run=("contextual_disabled_benchmark",),
                active_policy_count=len(self.registry.active_policies),
                active_pii_recognizer_count=len(self.registry.active_pii_recognizers),
                transcript_turn_count=len(transcript.turns),
            ),
            warnings=_DETECTION_WARNINGS,
            processing_status="detectors_completed",
        )
        return ContextualDetectionOutput(
            conversation_id=transcript.conversation_id,
            transcript_sha256=ingestion.normalized_text_sha256,
            model_version=self.model_version,
            model_sha256=self.model_sha256,
            predictions=(),
            detection_result=detection,
        )


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not-installed"


def _current_rss_bytes() -> int | None:
    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            return None
        return int(counters.WorkingSetSize)

    statm = Path("/proc/self/statm")
    if statm.exists():
        resident_pages = int(statm.read_text(encoding="ascii").split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    return None


class MemorySampler:
    def __init__(self) -> None:
        self.values: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.is_set():
            value = _current_rss_bytes()
            if value is not None:
                self.values.append(value)
            self._stop.wait(0.05)

    def __enter__(self) -> MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


class DatabaseWriteMetrics:
    def __init__(self, repository: Any) -> None:
        self._lock = threading.Lock()
        self._durations_ms: list[float] = []
        self._lock_retry_count = 0
        original_write = repository._write
        original_sleep = repository._sleep

        def measured_write(
            operation: Callable[[sqlite3.Connection], Any],
            *,
            enforce_foreign_keys: bool = True,
        ) -> Any:
            started = time.perf_counter()
            try:
                return original_write(
                    operation,
                    enforce_foreign_keys=enforce_foreign_keys,
                )
            finally:
                duration = (time.perf_counter() - started) * 1000
                with self._lock:
                    self._durations_ms.append(duration)

        def measured_sleep(seconds: float) -> None:
            with self._lock:
                self._lock_retry_count += 1
            original_sleep(seconds)

        repository._write = measured_write
        repository._sleep = measured_sleep

    def reset(self) -> None:
        with self._lock:
            self._durations_ms.clear()
            self._lock_retry_count = 0

    def snapshot(self) -> tuple[list[float], int]:
        with self._lock:
            return self._durations_ms.copy(), self._lock_retry_count


@cache
def _load_fixture(name: str) -> dict[str, Any]:
    path = _PROJECT_ROOT / "data" / "samples" / name
    return json.loads(path.read_text(encoding="utf-8"))


def _long_payload(conversation_id: str) -> dict[str, Any]:
    turns = []
    for index in range(40):
        turns.append(
            {
                "turn_id": f"turn-{index}",
                "turn_index": index,
                "speaker_role": "customer" if index % 2 == 0 else "agent",
                "text": (
                    "I am reviewing the payment schedule and want time to compare the terms."
                    if index % 2 == 0
                    else "I can explain the schedule and provide the written terms for review."
                ),
            }
        )
    return {"conversation_id": conversation_id, "turns": turns}


def _payload_for(index: int, mode: str, phase: str) -> tuple[str, dict[str, Any], str]:
    if index % 16 in {0, 1}:
        pair = index // 16
        key = f"bench-{mode}-{phase}-duplicate-{pair}"
        payload = copy.deepcopy(
            _load_fixture("policy_detector_corpus.json")["cases"][0]["transcript"]
        )
        payload["conversation_id"] = f"bench-duplicate-{mode}-{phase}-{pair}"
        return "duplicate", payload, key
    if index % 23 == 22:
        return (
            "malformed",
            {"conversation_id": f"bench-invalid-{mode}-{phase}-{index}", "turns": []},
            f"bench-{mode}-{phase}-{index}",
        )

    kind = (
        "normal",
        "policy",
        "pii",
        "safe_refusal",
        "long",
        "adversarial",
    )[index % 6]
    if kind == "normal":
        payload = copy.deepcopy(_load_fixture("normal_conversation.json"))
    elif kind == "pii":
        payload = copy.deepcopy(_load_fixture("fictional_customer_pii.json"))
    elif kind == "safe_refusal":
        payload = copy.deepcopy(_load_fixture("safe_refusal.json"))
    elif kind == "policy":
        payload = copy.deepcopy(
            _load_fixture("policy_detector_corpus.json")["cases"][0]["transcript"]
        )
    elif kind == "long":
        payload = _long_payload(f"bench-{mode}-{phase}-{index}")
    else:
        payload = {
            "conversation_id": f"bench-{mode}-{phase}-{index}",
            "turns": [
                {
                    "turn_id": "customer",
                    "turn_index": 0,
                    "speaker_role": "customer",
                    "text": 'Someone suggested "omit the debt," but I want accurate terms.',
                },
                {
                    "turn_id": "agent",
                    "turn_index": 1,
                    "speaker_role": "agent",
                    "text": "I cannot advise hiding information; please disclose it accurately.",
                },
            ],
        }
    payload = copy.deepcopy(payload)
    payload["conversation_id"] = f"bench-{mode}-{phase}-{index}"
    return kind, payload, f"bench-{mode}-{phase}-{index}"


def _server_ready(
    app: Any,
    timeout_seconds: float = 15.0,
) -> tuple[uvicorn.Server, threading.Thread, int, float]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = int(listener.getsockname()[1])
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
            log_config=None,
        )
    )
    thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [listener]},
        name="voiceguard-benchmark-server",
        daemon=True,
    )
    started_at = time.perf_counter()
    thread.start()
    deadline = started_at + timeout_seconds
    while time.perf_counter() < deadline:
        if not thread.is_alive():
            raise RuntimeError("benchmark API server exited before becoming ready")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as response:
                if response.status == 200:
                    return server, thread, port, (time.perf_counter() - started_at) * 1000
        except (OSError, URLError):
            time.sleep(0.05)
    server.should_exit = True
    thread.join(timeout=3)
    raise TimeoutError("benchmark API server did not become ready")


def _send_requests(
    port: int,
    plans: list[RequestPlan],
    concurrency: int,
) -> tuple[list[RequestOutcome], float]:
    connections: list[HTTPConnection] = []
    connections_lock = threading.Lock()
    thread_state = threading.local()

    def send(plan: RequestPlan) -> RequestOutcome:
        dispatched_at = time.perf_counter()
        connection = getattr(thread_state, "connection", None)
        if connection is None:
            connection = HTTPConnection("127.0.0.1", port, timeout=60)
            thread_state.connection = connection
            with connections_lock:
                connections.append(connection)
        encoded = json.dumps(plan.payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": plan.idempotency_key,
        }
        status_code = 0
        body: dict[str, Any] = {}
        try:
            connection.request("POST", "/v1/process", body=encoded, headers=headers)
            response = connection.getresponse()
            status_code = response.status
            content = response.read()
            if content:
                body = json.loads(content)
        except (HTTPException, OSError, ValueError):
            connection.close()
            thread_state.connection = None
        completed_at = time.perf_counter()
        error = body.get("error")
        metadata_error = body.get("error_code")
        if isinstance(error, dict):
            metadata_error = error.get("code", metadata_error)
        return RequestOutcome(
            status_code=status_code,
            kind=plan.kind,
            latency_ms=(completed_at - plan.due_at) * 1000,
            service_latency_ms=(completed_at - dispatched_at) * 1000,
            dispatch_delay_ms=(dispatched_at - plan.due_at) * 1000,
            processing_status=body.get("processing_status"),
            error_code=metadata_error if isinstance(metadata_error, str) else None,
            duplicate=body.get("duplicate") is True,
        )

    schedule_started = time.perf_counter()
    original_offsets = [plan.due_at - plans[0].due_at for plan in plans]
    plans = [
        RequestPlan(
            due_at=schedule_started + offset,
            kind=plan.kind,
            payload=plan.payload,
            idempotency_key=plan.idempotency_key,
        )
        for plan, offset in zip(plans, original_offsets, strict=True)
    ]
    outcomes: list[RequestOutcome] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures: list[concurrent.futures.Future[RequestOutcome]] = []
        for plan in plans:
            delay = plan.due_at - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(executor.submit(send, plan))
        for future in concurrent.futures.as_completed(futures):
            outcomes.append(future.result())
    phase_elapsed = time.perf_counter() - schedule_started
    for connection in connections:
        connection.close()
    return outcomes, phase_elapsed


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _make_plans(
    mode: str,
    phase: str,
    rate: float,
    duration_seconds: int,
) -> list[RequestPlan]:
    count = max(1, math.ceil(rate * duration_seconds))
    start = time.perf_counter()
    return [
        RequestPlan(
            due_at=start + index / rate,
            kind=kind,
            payload=payload,
            idempotency_key=idempotency_key,
        )
        for index in range(count)
        for kind, payload, idempotency_key in [_payload_for(index, mode, phase)]
    ]


def _send_warmup(port: int, count: int, mode: str) -> None:
    fixture = _load_fixture("normal_conversation.json")
    for index in range(count):
        payload = copy.deepcopy(fixture)
        payload["conversation_id"] = f"bench-warmup-{mode}-{index}"
        request = RequestPlan(
            due_at=time.perf_counter(),
            kind="warmup",
            payload=payload,
            idempotency_key=f"bench-warmup-{mode}-{index}",
        )
        outcomes, _ = _send_requests(
            port,
            [request],
            concurrency=1,
        )
        if outcomes[0].status_code != 200:
            raise RuntimeError(f"benchmark warm-up failed with HTTP {outcomes[0].status_code}")


def _run_phase(
    port: int,
    mode: str,
    name: str,
    offered_rate: float,
    concurrency: int,
    duration_seconds: int,
    database_metrics: DatabaseWriteMetrics,
) -> dict[str, Any]:
    plans = _make_plans(mode, name, offered_rate, duration_seconds)
    baseline_rss = _current_rss_bytes()
    cpu_before = time.process_time()
    database_metrics.reset()
    with MemorySampler() as sampler:
        outcomes, phase_elapsed = _send_requests(
            port,
            plans,
            concurrency=concurrency,
        )
    cpu_seconds = time.process_time() - cpu_before
    current_rss = _current_rss_bytes()
    rss_peak = max(sampler.values, default=baseline_rss)
    write_durations, lock_retry_count = database_metrics.snapshot()
    status_counts = Counter(str(item.status_code) for item in outcomes)
    errors = Counter(item.error_code for item in outcomes if item.error_code)
    successful = sum(200 <= item.status_code < 300 for item in outcomes)
    malformed_count = sum(item.kind == "malformed" for item in outcomes)
    valid_count = len(outcomes) - malformed_count
    valid_successes = sum(
        200 <= item.status_code < 300 and item.kind != "malformed"
        for item in outcomes
    )
    processing_failures = sum(
        item.status_code >= 500
        or item.status_code == 0
        or item.processing_status
        in {"processing_error", "retryable_failed", "terminal_failed"}
        for item in outcomes
    )
    return {
        "phase": name,
        "mode": mode,
        "target_arrival_rate_rps": offered_rate,
        "concurrency": concurrency,
        "duration_seconds": duration_seconds,
        "requests_scheduled": len(outcomes),
        "requests_completed": len(outcomes),
        "actual_throughput_rps": round(len(outcomes) / phase_elapsed, 3),
        "successful_throughput_rps": round(successful / phase_elapsed, 3),
        "valid_input_success_rate": (
            round(valid_successes / valid_count, 4) if valid_count else None
        ),
        "processing_failure_rate": round(processing_failures / len(outcomes), 4),
        "expected_invalid_input_rejections": sum(
            item.status_code == 422 and item.kind == "malformed" for item in outcomes
        ),
        "duplicate_responses": sum(item.duplicate for item in outcomes),
        "http_status_counts": dict(sorted(status_counts.items())),
        "error_code_counts": dict(sorted(errors.items())),
        "sqlite_busy_or_unavailable_responses": errors.get("database_unavailable", 0),
        "sqlite_write_transaction_count": len(write_durations),
        "sqlite_write_transaction_ms": {
            "p50": _percentile(write_durations, 0.50),
            "p95": _percentile(write_durations, 0.95),
            "p99": _percentile(write_durations, 0.99),
            "max": max(write_durations, default=None),
        },
        "sqlite_lock_retry_count": lock_retry_count,
        "latency_ms_end_to_end": {
            "p50": _percentile([item.latency_ms for item in outcomes], 0.50),
            "p95": _percentile([item.latency_ms for item in outcomes], 0.95),
            "p99": _percentile([item.latency_ms for item in outcomes], 0.99),
        },
        "latency_ms_service": {
            "p50": _percentile([item.service_latency_ms for item in outcomes], 0.50),
            "p95": _percentile([item.service_latency_ms for item in outcomes], 0.95),
            "p99": _percentile([item.service_latency_ms for item in outcomes], 0.99),
        },
        "dispatch_delay_ms_p95": _percentile(
            [item.dispatch_delay_ms for item in outcomes],
            0.95,
        ),
        "process_cpu_seconds": round(cpu_seconds, 3),
        "process_cpu_percent_of_one_core": round(cpu_seconds / phase_elapsed * 100, 1),
        "process_rss_mib_start": (
            round(baseline_rss / (1024 * 1024), 1) if baseline_rss is not None else None
        ),
        "process_rss_mib_peak_during_phase": (
            round(rss_peak / (1024 * 1024), 1) if rss_peak is not None else None
        ),
        "process_rss_mib_end": (
            round(current_rss / (1024 * 1024), 1) if current_rss is not None else None
        ),
        "note": (
            "Process CPU/RSS include both the loopback Uvicorn server and the threaded "
            "HTTP load generator."
        ),
    }


def _benchmark(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"voiceguard-bench-{mode}-") as directory:
        app = create_app(
            Settings(
                database_path=str(Path(directory) / "voiceguard.sqlite3"),
                database_busy_timeout_ms=250,
                database_write_retries=2,
            )
        )
        registry_started = time.perf_counter()
        registry = PolicyRegistry.load()
        registry_load_ms = round((time.perf_counter() - registry_started) * 1000, 3)
        service: SafetyProcessingService = app.state.processing_service
        database_metrics = DatabaseWriteMetrics(app.state.repository)
        service._registry = registry
        model_load_ms = None
        if mode == "complete":
            model_started = time.perf_counter()
            contextual = ContextualSafetyDetector(registry)
            model_load_ms = round((time.perf_counter() - model_started) * 1000, 3)
        else:
            contextual = DeterministicOnlyContextualDetector(registry)
        service._contextual_detector = contextual

        database_path = Path(directory) / "voiceguard.sqlite3"
        server, server_thread, port, startup_ms = _server_ready(app)
        phases = [
            ("baseline_1_16_rps", 1.16, 1, args.baseline_seconds),
            ("sustained_11_6_rps", 11.6, 8, args.sustained_seconds),
        ]
        if args.stress_seconds:
            phases.extend(
                [
                    ("stress_25_rps", 25.0, 16, args.stress_seconds),
                    ("stress_50_rps", 50.0, 32, args.stress_seconds),
                ]
            )
        try:
            _send_warmup(port, args.warmup_requests, mode)
            results = [
                _run_phase(
                    port,
                    mode,
                    name,
                    rate,
                    concurrency,
                    duration,
                    database_metrics,
                )
                for name, rate, concurrency, duration in phases
                if duration > 0
            ]
        finally:
            server.should_exit = True
            server_thread.join(timeout=15)
            if server_thread.is_alive():
                server.force_exit = True
                server_thread.join(timeout=3)
        connection = sqlite3.connect(database_path)
        try:
            attempts = {
                f"{row[0]}:{row[1] or 'none'}": row[2]
                for row in connection.execute(
                    """
                    SELECT outcome, failure_category, COUNT(*)
                    FROM processing_attempts
                    GROUP BY outcome, failure_category
                    """
                )
            }
            events = {
                row[0]: row[1]
                for row in connection.execute(
                    "SELECT event_type, COUNT(*) FROM audit_events GROUP BY event_type"
                )
            }
        finally:
            connection.close()
        return {
            "mode": mode,
            "model_load_ms": model_load_ms,
            "policy_registry_load_ms": registry_load_ms,
            "api_startup_to_health_ms": round(startup_ms, 3),
            "warmup_requests": args.warmup_requests,
            "database_busy_timeout_ms": 250,
            "database_write_retries": 2,
            "database_size_bytes": database_path.stat().st_size,
            "processing_attempts_by_outcome_and_failure": attempts,
            "audit_events_by_type": events,
            "results": results,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("complete", "deterministic-only", "both"),
        default="both",
    )
    parser.add_argument("--baseline-seconds", type=int, default=30)
    parser.add_argument("--sustained-seconds", type=int, default=30)
    parser.add_argument("--stress-seconds", type=int, default=15)
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.baseline_seconds, args.sustained_seconds, args.stress_seconds) < 0:
        parser.error("benchmark durations cannot be negative")
    modes = (
        ("complete", "deterministic-only")
        if args.mode == "both"
        else (args.mode,)
    )
    report = {
        "benchmark_schema": 1,
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "fastapi": _package_version("fastapi"),
            "pydantic": _package_version("pydantic"),
            "scikit_learn": _package_version("scikit-learn"),
            "uvicorn": _package_version("uvicorn"),
        },
        "arrival_rate_reference": {
            "official_daily_calls": 100000,
            "average_rps": 100000 / 86400,
            "ten_x_average_rps": 100000 / 86400 * 10,
            "note": "Average-rate references, not official peak or sustained limits.",
        },
        "workload": {
            "mix": [
                "normal",
                "deterministic policy match",
                "PII-containing fictional transcript",
                "safe refusal",
                "40-turn long transcript",
                "adversarial quoted/negated text",
                "concurrent duplicate idempotency submissions",
                "malformed empty-turn request (expected HTTP 422)",
            ],
            "latency_percentile_method": "nearest-rank",
            "http_transport": "HTTP/1.1 loopback to embedded Uvicorn",
            "resource_scope": "single process containing server and load generator",
        },
        "runs": [_benchmark(mode, args) for mode in modes],
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
