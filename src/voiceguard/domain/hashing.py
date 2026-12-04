"""Canonical text hashing helpers shared across evidence-producing components."""

import hashlib


def evidence_sha256(evidence: str) -> str:
    """Hash the exact UTF-8 bytes of one normalized evidence substring."""
    return hashlib.sha256(evidence.encode("utf-8", errors="strict")).hexdigest()
