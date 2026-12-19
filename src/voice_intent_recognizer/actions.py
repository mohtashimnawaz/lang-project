"""Explicit, opt-in action dispatch for recognized commands."""

from __future__ import annotations

import re
import urllib.parse
import webbrowser
from dataclasses import dataclass

from .intent import Intent, IntentResult

_KNOWN_DESTINATIONS = {
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "google": "https://www.google.com",
    "maps": "https://maps.google.com",
}


@dataclass(frozen=True)
class ActionResult:
    message: str
    executed: bool = False


def dispatch_action(result: IntentResult, execute: bool = False) -> ActionResult:
    """Preview an action by default; execute only supported, explicit actions."""
    if result.intent is Intent.UNKNOWN:
        return ActionResult("No action: the command intent was not recognized.")
    if result.intent is Intent.STOP:
        return ActionResult(
            "Stop intent recognized. Connect a playback controller to perform it."
        )
    if not result.target:
        return ActionResult(f"No action: '{result.intent.value}' needs a target.")

    if result.intent is Intent.CALL:
        number = re.sub(r"[\s().-]", "", result.target)
        if not re.fullmatch(r"\+?\d{5,15}", number):
            return ActionResult(
                "No action: calling is limited to an explicit phone number."
            )
        uri = f"tel:{number}"
        if not execute:
            return ActionResult(f"Would open {uri}; pass --execute to continue.")
    elif result.intent is Intent.OPEN:
        destination = _open_destination(result.target)
        if destination is None:
            return ActionResult(
                "No action: use a known destination "
                "(YouTube, Gmail, Google, Maps) or an http(s) URL."
            )
        uri = destination
        if not execute:
            return ActionResult(f"Would open {uri}; pass --execute to continue.")
    elif result.intent is Intent.SEARCH:
        query = urllib.parse.urlencode({"q": result.target})
        uri = f"https://www.google.com/search?{query}"
        if not execute:
            return ActionResult(f"Would search for '{result.target}'.")
    else:
        return ActionResult(f"No action is configured for '{result.intent.value}'.")

    opened = webbrowser.open(uri)
    if not opened:
        return ActionResult(f"Could not hand off the action to a browser: {uri}")
    return ActionResult(f"Opened {uri}", executed=True)


def _open_destination(target: str) -> str | None:
    known = _KNOWN_DESTINATIONS.get(target.casefold())
    if known:
        return known
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return target
    return None
