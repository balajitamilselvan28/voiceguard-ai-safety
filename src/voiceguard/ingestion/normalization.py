"""Deterministic transcript text normalization."""

import unicodedata


def normalize_text(text: str) -> str:
    """Apply NFC, LF newline conversion, and outer-whitespace trimming.

    Interior whitespace, casing, and punctuation are preserved. Evidence offsets
    against processed text must refer to this returned string; source offsets use
    the original text in the validated transcript.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.strip()
