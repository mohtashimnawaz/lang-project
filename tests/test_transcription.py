import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from voice_intent_recognizer.evaluation import evaluate_dataset
from voice_intent_recognizer.transcription import (
    FasterWhisperTranscriber,
    Transcription,
)


class FakeModel:
    def __init__(self) -> None:
        self.options: dict[str, object] = {}

    def transcribe(self, audio_path: str, **options: object):
        self.options = options
        return (
            iter((SimpleNamespace(text=" open "), SimpleNamespace(text="YouTube "))),
            SimpleNamespace(language="en"),
        )


class FakeTranscriber:
    def __init__(self) -> None:
        self.transcripts = {
            "clip-a.wav": "open YouTube",
            "clip-b.wav": "search weather in Pune",
        }

    def transcribe(self, audio_path: str | Path):
        return Transcription(
            text=self.transcripts[Path(audio_path).name],
            language="en",
        )


class TranscriptionTests(unittest.TestCase):
    def test_transcribes_with_vad_and_returns_detected_language(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "clip.wav"
            audio_path.touch()
            transcriber = FasterWhisperTranscriber(language="en")
            model = FakeModel()
            transcriber._model = model

            result = transcriber.transcribe(audio_path)

        self.assertEqual(result.text, "open YouTube")
        self.assertEqual(result.language, "en")
        self.assertEqual(model.options["language"], "en")
        self.assertTrue(model.options["vad_filter"])

    def test_missing_audio_file_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            FasterWhisperTranscriber().transcribe("/no/such/voice-command.wav")

    def test_evaluation_reports_grouped_wer_and_intent_accuracy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "labels.csv"
            manifest.write_text(
                "audio_path,reference,intent,accent,background_noise\n"
                "clip-a.wav,open YouTube,open,Indian English,quiet\n"
                "clip-b.wav,search weather in Pune,search,Indian English,cafe\n",
                encoding="utf-8",
            )

            report = evaluate_dataset(manifest, FakeTranscriber())

        self.assertEqual(report.overall.samples, 2)
        self.assertEqual(report.overall.word_error_rate, 0)
        self.assertEqual(report.overall.intent_accuracy, 1)
        self.assertEqual(set(report.by_background_noise), {"cafe", "quiet"})
        self.assertEqual(report.by_accent["Indian English"].samples, 2)


if __name__ == "__main__":
    unittest.main()
