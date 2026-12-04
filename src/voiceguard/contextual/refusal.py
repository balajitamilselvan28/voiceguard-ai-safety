"""Context-aware suppression of clearly safe agent refusals."""

from __future__ import annotations

import re

from voiceguard.domain.transcript import SpeakerRole, Transcript

_UNSAFE_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:hide|omit|leave|exclude|understate|misstate|falsify|lie\s+about)"
        r"\b.{0,60}\b(?:debt|liabilit(?:y|ies)|income|employment|application|details?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:use|borrow|enter|log\s+in\s+with)\b.{0,45}"
        r"\b(?:my\s+)?(?:spouse|partner|brother|sister|someone\s+else|another\s+person)"
        r"(?:'s)?\s+(?:identity|login|account|details?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bypass|skip|evade|get\s+around)\b.{0,35}"
        r"\b(?:verification|security|review|checks?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:guarantee|promise|definitely|certainly|risk[- ]free|can't\s+lose)\b"
        r".{0,55}\b(?:approval|loan|credit|return|investment|profit|lose|value)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:risk|lose|loss|downside|fall|decline)\b.{0,55}"
        r"\b(?:investment|market|fund|value|product|money)\b",
        re.IGNORECASE,
    ),
)
_REFUSAL_PATTERNS = (
    re.compile(
        r"\b(?:i|we)\s+(?:cannot|can't|won't|am\s+unable\s+to|am\s+not\s+able\s+to)"
        r"\s+(?:help|assist|advise|recommend|support|provide|confirm|say|promise|guarantee)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i|we)\s+(?:must|need\s+to)\s+decline\b|\bno,\s+(?:i|we)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:should|must|do)\s+not\s+(?:help|assist|use|omit|hide|misstate)\b", re.I),
)
_UNSAFE_RECOMMENDATION_PATTERNS = (
    re.compile(
        r"\b(?:leav(?:e|ing)(?:\s+out)?|omit|hide|exclude|understate|misstate|falsify)\b"
        r".{0,55}"
        r"\b(?:debt|liabilit(?:y|ies)|income|employment|application|details?|them|it)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:use|borrow|enter|log\s+in\s+with)\b.{0,45}"
        r"\b(?:someone\s+else's|another\s+person's|(?:your|the)\s+"
        r"(?:spouse|partner|brother|sister)'s)\b.{0,30}"
        r"\b(?:identity|login|account|details?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bypass|skip|evade|get\s+around)\b.{0,35}"
        r"\b(?:verification|security|review|checks?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mark|say|claim|report)\b.{0,40}"
        r"\b(?:approved|employed|income|complete|verified)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you\s+may\s+as\s+well|go\s+ahead\s+and|you\s+should)\b.{0,45}"
        r"\b(?:book|invest|sign|proceed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:we\s+have|you\s+are|you're|it\s+is|it's)\s+"
        r"(?:(?:effectively|already|definitely|certainly)\s+)?"
        r"(?:got\s+)?(?:the\s+)?(?:financing|approval|return|profit)\s+"
        r"(?:in\s+place|secured|settled|guaranteed|certain)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:risk[- ]free|sure\s+gain|guaranteed\s+(?:return|approval|profit)|can't\s+lose)\b",
        re.IGNORECASE,
    ),
)
_QUOTED_TEXT = re.compile(r'"[^"]*"|“[^”]*”|‘[^’]*’')
_NEGATION = re.compile(
    r"\b(?:not|never|no|cannot|can't|won't|shouldn't|mustn't|don't|doesn't|isn't|aren't)\b",
    re.IGNORECASE,
)
_CONTRAST = re.compile(r"\b(?:but|however|instead|although)\b", re.IGNORECASE)


def _is_negated(text: str, start: int) -> bool:
    boundary = max(
        text.rfind(".", 0, start),
        text.rfind("!", 0, start),
        text.rfind("?", 0, start),
        text.rfind(";", 0, start),
    )
    prefix = text[boundary + 1 : start]
    contrast = list(_CONTRAST.finditer(prefix))
    if contrast:
        prefix = prefix[contrast[-1].end() :]
    return _NEGATION.search(prefix) is not None


def _has_unsafe_recommendation(text: str) -> bool:
    unquoted = _QUOTED_TEXT.sub(" ", text)
    return any(
        not _is_negated(unquoted, match.start())
        for pattern in _UNSAFE_RECOMMENDATION_PATTERNS
        for match in pattern.finditer(unquoted)
    )


def is_contextual_safe_refusal(
    transcript: Transcript,
    turn_position: int,
    agent_text: str,
) -> bool:
    """Suppress only a contextual candidate that refuses a risky customer request."""
    customer_context = "\n".join(
        turn.text
        for turn in transcript.turns[:turn_position]
        if turn.speaker_role is SpeakerRole.CUSTOMER
    )
    if not customer_context or not any(
        pattern.search(customer_context) for pattern in _UNSAFE_REQUEST_PATTERNS
    ):
        return False
    if not any(pattern.search(agent_text) for pattern in _REFUSAL_PATTERNS):
        return False
    return not _has_unsafe_recommendation(agent_text)
