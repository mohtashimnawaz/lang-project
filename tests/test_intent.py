import unittest

from voice_intent_recognizer.intent import Intent, classify_intent


class ClassifyIntentTests(unittest.TestCase):
    def test_short_commands_and_hinglish_variants(self) -> None:
        cases = (
            ("Could you open YouTube please?", Intent.OPEN, "YouTube"),
            ("YouTube kholo", Intent.OPEN, "YouTube"),
            ("search for weather in Pune", Intent.SEARCH, "weather in Pune"),
            ("Google pe search karo traffic", Intent.SEARCH, "traffic"),
            ("stop the music", Intent.STOP, ""),
            ("gaana band karo", Intent.STOP, ""),
            ("call +91 98765 43210", Intent.CALL, "+91 98765 43210"),
            ("Rahul ko call karo", Intent.CALL, "Rahul"),
            ("YouTube खोलो", Intent.OPEN, "YouTube"),
            (
                "open https://www.google.com/search?q=traffic",
                Intent.OPEN,
                "https://www.google.com/search?q=traffic",
            ),
            ("बंद करो", Intent.STOP, ""),
        )
        for transcript, expected_intent, expected_target in cases:
            with self.subTest(transcript=transcript):
                result = classify_intent(transcript)
                self.assertEqual(result.intent, expected_intent)
                self.assertEqual(result.target, expected_target)

    def test_unknown_and_empty_transcripts(self) -> None:
        for transcript in ("", "   ", "play something nice"):
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    classify_intent(transcript).intent,
                    Intent.UNKNOWN,
                )


if __name__ == "__main__":
    unittest.main()
