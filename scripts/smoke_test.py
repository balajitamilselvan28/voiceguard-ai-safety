"""Exercise the local ASGI application without external services."""

from fastapi.testclient import TestClient

from voiceguard.main import app


def main() -> int:
    with TestClient(app) as client:
        root = client.get("/", follow_redirects=False)
        health = client.get("/health")
        version = client.get("/version")

    if root.status_code != 307 or root.headers.get("location") != "/docs":
        print(f"Root redirect failed: HTTP {root.status_code}")
        return 1

    if health.status_code != 200 or health.json() != {"status": "ok"}:
        print(f"Health check failed: HTTP {health.status_code}")
        return 1

    if version.status_code != 200 or version.json() != {"version": "0.1.0"}:
        print(f"Version check failed: HTTP {version.status_code}")
        return 1

    print("VoiceGuard smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
