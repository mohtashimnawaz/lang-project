"""Rule-based intent parsing for short English and Hindi/Hinglish commands."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    OPEN = "open"
    SEARCH = "search"
    STOP = "stop"
    CALL = "call"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class IntentResult:
    intent: Intent
    target: str = ""


_COMMANDS: tuple[tuple[Intent, re.Pattern[str]], ...] = (
    (
        Intent.STOP,
        re.compile(
            r"\b(?:stop|pause|cancel|band\s+karo|ruk\s+jao)\b|"
            r"(?:रुको|बंद\s+करो)"
        ),
    ),
    (
        Intent.CALL,
        re.compile(r"\b(?:call|dial|phone)\b|(?:कॉल\s+करो)"),
    ),
    (
        Intent.SEARCH,
        re.compile(
            r"\b(?:search(?:\s+for)?|find|look\s+up|google|dhundo|dhoondho)\b|"
            r"(?:खोजो|ढूंढो|ढूँढो)"
        ),
    ),
    (
        Intent.OPEN,
        re.compile(
            r"\b(?:open|launch|start|kholo|khol(?:\s+do)?)\b|(?:खोलो|खोल\s+दो)"
        ),
    ),
)

_FILLER_PATTERN = re.compile(
    r"\b(?:please|could you|can you|would you|hey|okay|ok|"
    r"for me|karo|kar do|ko|pe|par|mera|meri|mere)\b|"
    r"(?:कृपया|करो|कर दो|को|पर)",
    re.IGNORECASE,
)

_CLEANUP_PATTERNS = (
    re.compile(
        r"\b(?:search(?:\s+for)?|find|look\s+up|google|dhundo|dhoondho|"
        r"open|launch|start|kholo|khol(?:\s+do)?|call|dial|phone|"
        r"stop|pause|cancel|please|could you|can you|would you|"
        r"hey|okay|ok|for me|karo|kar do|ko|pe|par)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:खोलो|खोल\s+दो|खोजो|ढूंढो|ढूँढो|कॉल\s+करो|"
        r"कृपया|करो|कर दो|को|पर)"
    ),
)


def classify_intent(transcript: str) -> IntentResult:
    """Classify a transcript and extract its target without executing anything."""
    normalized = " ".join(transcript.strip().split())
    if not normalized:
        return IntentResult(Intent.UNKNOWN)
    command_text = re.sub(
        r"https?://\S+",
        " ",
        normalized,
        flags=re.IGNORECASE,
    )

    for intent, pattern in _COMMANDS:
        if pattern.search(command_text):
            target = _extract_target(normalized) if intent is not Intent.STOP else ""
            return IntentResult(intent, target)

    return IntentResult(Intent.UNKNOWN)


def _extract_target(transcript: str) -> str:
    url = re.search(r"https?://\S+", transcript, flags=re.IGNORECASE)
    if url:
        return url.group().rstrip(".,!?")

    target = transcript
    for pattern in _CLEANUP_PATTERNS:
        target = pattern.sub(" ", target)
    target = _FILLER_PATTERN.sub(" ", target)
    target = re.sub(r"[^\w\s:/.+-]", " ", target, flags=re.UNICODE)
    return " ".join(target.split()).strip()
