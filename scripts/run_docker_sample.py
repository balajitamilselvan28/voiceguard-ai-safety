"""Build the runtime image, process one sample over HTTP, and clean up."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_IMAGE = "voiceguard:runtime"
SAMPLE_CASE_ID = "agent-guarantees-loan-approval"
MAX_WORKFLOW_SECONDS = 180
CLEANUP_COMMAND_TIMEOUT_SECONDS = 10
CONTAINER_REMOVAL_TIMEOUT_SECONDS = 20
CLEANUP_POLL_INTERVAL_SECONDS = 0.5
PERSISTENT_CONTAINER_NAME = "voiceguard-review"
PERSISTENT_VOLUME_NAME = "voiceguard-data"


def docker_executable() -> str:
    """Find Docker on PATH or in the standard Docker Desktop install locations."""
    executable = shutil.which("docker")
    if executable is not None:
        return executable

    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Docker"
            / "Docker"
            / "resources"
            / "bin"
            / "docker.exe",
        ]
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidates.append(
                Path(local_app_data)
                / "Programs"
                / "DockerDesktop"
                / "resources"
                / "bin"
                / "docker.exe"
            )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)

    raise RuntimeError("Docker CLI was not found on PATH or in Docker Desktop's install path.")


def run_docker(
    executable: str,
    arguments: list[str],
    *,
    capture_output: bool = False,
    check: bool = True,
    verbose: bool = True,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    command = [executable, *arguments]
    if verbose:
        print("$ " + subprocess.list2cmdline(command), flush=True)
    environment = os.environ.copy()
    docker_directory = str(Path(executable).resolve().parent)
    environment["PATH"] = docker_directory + os.pathsep + environment.get("PATH", "")
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        text=True,
        capture_output=capture_output,
        check=False,
        timeout=timeout,
    )
    if check and result.returncode:
        if result.stdout:
            print(result.stdout, file=sys.stdout, end="")
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        raise RuntimeError(f"Docker command failed with exit code {result.returncode}.")
    return result


def docker_resource_names(executable: str, resource: str) -> set[str]:
    if resource == "container":
        arguments = ["container", "ls", "--all", "--format", "{{.Names}}"]
    elif resource == "volume":
        arguments = ["volume", "ls", "--format", "{{.Name}}"]
    else:
        raise ValueError(f"Unsupported Docker resource type: {resource}")

    result = run_docker(
        executable,
        arguments,
        capture_output=True,
        check=False,
        verbose=False,
        timeout=CLEANUP_COMMAND_TIMEOUT_SECONDS,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"Could not list Docker {resource}s (exit code {result.returncode}): "
            f"{detail or 'no diagnostic output'}"
        )
    return {name.strip() for name in result.stdout.splitlines() if name.strip()}


def cleanup_command(
    executable: str,
    operation: str,
    arguments: list[str],
) -> subprocess.CompletedProcess[str] | None:
    try:
        result = run_docker(
            executable,
            arguments,
            capture_output=True,
            check=False,
            verbose=False,
            timeout=CLEANUP_COMMAND_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Cleanup command {operation!r} failed: {error}", file=sys.stderr)
        return None

    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        print(
            f"Cleanup command {operation!r} exited {result.returncode}: "
            f"{detail or 'no diagnostic output'}",
            file=sys.stderr,
        )
    return result


def wait_for_resource_removal(
    executable: str,
    resource: str,
    name: str,
    timeout_seconds: float,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            if name not in docker_resource_names(executable, resource):
                return True
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            print(
                f"Could not verify removal of temporary Docker {resource} "
                f"{name!r}: {error}",
                file=sys.stderr,
            )
            return False

        if time.monotonic() >= deadline:
            return False
        time.sleep(CLEANUP_POLL_INTERVAL_SECONDS)


def remove_temporary_container(executable: str, container_name: str) -> bool:
    if container_name == PERSISTENT_CONTAINER_NAME:
        print("Refusing to remove the persistent reviewer container.", file=sys.stderr)
        return False

    try:
        if container_name not in docker_resource_names(executable, "container"):
            print(f"Temporary container {container_name} was already absent.")
            return True
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Could not inspect temporary container before cleanup: {error}", file=sys.stderr)
        return False

    stopped = cleanup_command(
        executable,
        f"stop container {container_name}",
        ["stop", "-t", "5", container_name],
    )
    if stopped is not None and stopped.returncode == 0:
        if wait_for_resource_removal(
            executable,
            "container",
            container_name,
            CONTAINER_REMOVAL_TIMEOUT_SECONDS,
        ):
            print(f"Temporary container {container_name} was removed.")
            return True
        print(
            f"Container {container_name} remained after docker stop; trying forced removal.",
            file=sys.stderr,
        )
    else:
        try:
            if container_name not in docker_resource_names(executable, "container"):
                print(f"Temporary container {container_name} was removed during cleanup.")
                return True
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"Could not verify container state after stop failure: {error}", file=sys.stderr)
            return False
        print(
            f"Trying forced removal of temporary container {container_name}.",
            file=sys.stderr,
        )

    removed = cleanup_command(
        executable,
        f"force-remove container {container_name}",
        ["rm", "--force", container_name],
    )
    if removed is None or removed.returncode:
        if wait_for_resource_removal(executable, "container", container_name, 2):
            print(f"Temporary container {container_name} was removed despite the command failure.")
            return True
        print(f"Failed to remove temporary container {container_name}.", file=sys.stderr)
        return False

    if not wait_for_resource_removal(
        executable,
        "container",
        container_name,
        CONTAINER_REMOVAL_TIMEOUT_SECONDS,
    ):
        print(
            f"Docker did not confirm removal of temporary container {container_name} "
            f"within {CONTAINER_REMOVAL_TIMEOUT_SECONDS}s.",
            file=sys.stderr,
        )
        return False
    print(f"Temporary container {container_name} was removed.")
    return True


def remove_temporary_volume(
    executable: str,
    volume_name: str,
    container_name: str,
    container_removed: bool,
) -> bool:
    if volume_name == PERSISTENT_VOLUME_NAME:
        print("Refusing to remove the persistent reviewer volume.", file=sys.stderr)
        return False
    if not container_removed:
        print(
            f"Skipping volume {volume_name}: temporary container removal was not confirmed.",
            file=sys.stderr,
        )
        return False

    try:
        if container_name in docker_resource_names(executable, "container"):
            print(
                f"Skipping volume {volume_name}: container {container_name} still exists.",
                file=sys.stderr,
            )
            return False
        if volume_name not in docker_resource_names(executable, "volume"):
            print(f"Temporary volume {volume_name} was already absent.")
            return True
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Could not inspect temporary volume before cleanup: {error}", file=sys.stderr)
        return False

    removed = cleanup_command(
        executable,
        f"remove volume {volume_name}",
        ["volume", "rm", volume_name],
    )
    if removed is None or removed.returncode:
        if wait_for_resource_removal(executable, "volume", volume_name, 2):
            print(f"Temporary volume {volume_name} was removed despite the command failure.")
            return True
        print(f"Failed to remove temporary volume {volume_name}.", file=sys.stderr)
        return False

    if not wait_for_resource_removal(executable, "volume", volume_name, 2):
        print(
            f"Docker did not confirm removal of temporary volume {volume_name}.",
            file=sys.stderr,
        )
        return False
    print(f"Temporary volume {volume_name} was removed.")
    return True


def request_json(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    request = urllib.request.Request(
        url,
        data=body,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        message = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} returned HTTP {error.code}: {message}") from error


def wait_for_healthy(
    executable: str,
    container_name: str,
    base_url: str,
    timeout_seconds: float = 60,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            status, health = request_json(f"{base_url}/health")
            health_check = run_docker(
                executable,
                ["inspect", "--format", "{{.State.Health.Status}}", container_name],
                capture_output=True,
                verbose=False,
            ).stdout.strip()
            if status == 200 and health == {"status": "ok"} and health_check == "healthy":
                print("Container health check: healthy")
                return
            last_error = RuntimeError(f"health endpoint={health}, Docker health={health_check}")
        except (OSError, RuntimeError, urllib.error.URLError) as error:
            last_error = error
        time.sleep(1)
    raise RuntimeError(f"Container did not become healthy within {timeout_seconds}s: {last_error}")


def load_sample_transcript() -> dict[str, Any]:
    corpus_path = PROJECT_ROOT / "data" / "samples" / "policy_detector_corpus.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    sample_case = next(
        (case for case in corpus["cases"] if case["case_id"] == SAMPLE_CASE_ID),
        None,
    )
    if sample_case is None:
        raise RuntimeError(f"Sample case {SAMPLE_CASE_ID!r} is missing from {corpus_path}.")
    return sample_case["transcript"]


def main() -> int:
    started_at = time.monotonic()
    executable = ""
    container_name = f"voiceguard-sample-{uuid.uuid4().hex[:12]}"
    volume_name = f"voiceguard-sample-{uuid.uuid4().hex[:12]}"
    container_creation_attempted = False
    volume_creation_attempted = False
    failed = False

    try:
        executable = docker_executable()
        engine = run_docker(
            executable,
            ["info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
        ).stdout.strip()
        print(f"Docker Engine: {engine}")

        run_docker(
            executable,
            ["build", "--target", "runtime", "-t", RUNTIME_IMAGE, "."],
        )

        existing_containers = docker_resource_names(executable, "container")
        existing_volumes = docker_resource_names(executable, "volume")
        if container_name in existing_containers or container_name == PERSISTENT_CONTAINER_NAME:
            raise RuntimeError(f"Refusing to reuse existing container name {container_name!r}.")
        if volume_name in existing_volumes or volume_name == PERSISTENT_VOLUME_NAME:
            raise RuntimeError(f"Refusing to reuse existing volume name {volume_name!r}.")

        volume_creation_attempted = True
        run_docker(executable, ["volume", "create", volume_name], capture_output=True)
        container_creation_attempted = True
        run_docker(
            executable,
            [
                "run",
                "--rm",
                "-d",
                "--name",
                container_name,
                "-p",
                "127.0.0.1::8000",
                "-e",
                "VOICEGUARD_DATABASE_PATH=/data/voiceguard.sqlite3",
                "--mount",
                f"type=volume,source={volume_name},target=/data",
                RUNTIME_IMAGE,
            ],
            capture_output=True,
        )

        published_port = run_docker(
            executable,
            ["port", container_name, "8000/tcp"],
            capture_output=True,
        ).stdout.strip()
        if not published_port:
            raise RuntimeError("Docker did not publish the container's port 8000.")
        host_port = published_port.rsplit(":", 1)[-1]
        base_url = f"http://127.0.0.1:{host_port}"

        wait_for_healthy(executable, container_name, base_url)
        openapi_status, openapi = request_json(f"{base_url}/openapi.json")
        docs_request = urllib.request.Request(f"{base_url}/docs")
        with urllib.request.urlopen(docs_request, timeout=10) as response:
            docs_status = response.status
        if (
            openapi_status != 200
            or "/v1/process" not in openapi.get("paths", {})
            or docs_status != 200
        ):
            raise RuntimeError("OpenAPI or Swagger UI was not available.")

        sample = load_sample_transcript()
        response_status, metadata = request_json(
            f"{base_url}/v1/process",
            method="POST",
            body=json.dumps(sample, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Idempotency-Key": f"docker-sample-{uuid.uuid4().hex}",
            },
        )
        if (
            response_status != 200
            or metadata.get("processing_status") != "completed"
            or metadata.get("assessment_classification") != "review_required"
            or metadata.get("finding_count", 0) < 1
            or metadata.get("human_review_required") is not True
            or metadata.get("analysis_complete") is not True
        ):
            raise RuntimeError(f"Sample produced an unexpected processing result: {metadata}")

        retrieval_status, submission = request_json(
            f"{base_url}/v1/submissions/{metadata['submission_id']}"
        )
        if retrieval_status != 200 or not submission.get("audit_id"):
            raise RuntimeError(f"Submission retrieval was incomplete: {submission}")

        print("Swagger UI: available")
        print("OpenAPI: available")
        print(
            json.dumps(
                {
                    "processing_status": metadata["processing_status"],
                    "assessment_classification": metadata["assessment_classification"],
                    "finding_count": metadata["finding_count"],
                    "human_review_required": metadata["human_review_required"],
                    "submission_id": metadata["submission_id"],
                    "audit_id": submission["audit_id"],
                },
                indent=2,
            )
        )
        print("review_required is a triage signal, not proof of a policy violation.")
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        failed = True
        print(f"Docker sample workflow failed: {error}", file=sys.stderr)
        if executable and container_creation_attempted:
            try:
                logs = run_docker(
                    executable,
                    ["logs", "--tail", "100", container_name],
                    check=False,
                    timeout=CLEANUP_COMMAND_TIMEOUT_SECONDS,
                )
                if logs.returncode:
                    print(
                        f"Could not retrieve container logs (exit code {logs.returncode}).",
                        file=sys.stderr,
                    )
            except (OSError, subprocess.SubprocessError) as log_error:
                print(f"Could not retrieve container logs: {log_error}", file=sys.stderr)
    finally:
        container_removed = not container_creation_attempted
        if executable and container_creation_attempted:
            container_removed = remove_temporary_container(executable, container_name)
            if not container_removed:
                failed = True
        if executable and volume_creation_attempted:
            volume_removed = remove_temporary_volume(
                executable,
                volume_name,
                container_name,
                container_removed,
            )
            if not volume_removed:
                failed = True
        elapsed = time.monotonic() - started_at
        print(f"Elapsed including image build, sample request, and cleanup: {elapsed:.2f}s")
        if elapsed > MAX_WORKFLOW_SECONDS:
            failed = True
            print(
                f"FAILED: workflow exceeded the {MAX_WORKFLOW_SECONDS}s requirement.",
                file=sys.stderr,
            )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
