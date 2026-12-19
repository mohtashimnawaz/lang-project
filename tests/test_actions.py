import unittest
from unittest.mock import patch

from voice_intent_recognizer.actions import dispatch_action
from voice_intent_recognizer.intent import Intent, IntentResult


class DispatchActionTests(unittest.TestCase):
    def test_preview_does_not_open_browser(self) -> None:
        with patch("voice_intent_recognizer.actions.webbrowser.open") as open_browser:
            result = dispatch_action(IntentResult(Intent.OPEN, "YouTube"))
        open_browser.assert_not_called()
        self.assertIn("Would open https://www.youtube.com", result.message)

    def test_call_requires_explicit_number(self) -> None:
        result = dispatch_action(IntentResult(Intent.CALL, "mom"), execute=True)
        self.assertFalse(result.executed)
        self.assertIn("explicit phone number", result.message)

    def test_search_encodes_query_before_browser_handoff(self) -> None:
        with patch(
            "voice_intent_recognizer.actions.webbrowser.open", return_value=True
        ) as open_browser:
            result = dispatch_action(
                IntentResult(Intent.SEARCH, "weather in Pune"),
                execute=True,
            )
        open_browser.assert_called_once_with(
            "https://www.google.com/search?q=weather+in+Pune"
        )
        self.assertTrue(result.executed)


if __name__ == "__main__":
    unittest.main()
