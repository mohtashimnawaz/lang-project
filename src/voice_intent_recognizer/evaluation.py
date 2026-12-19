"""Dataset evaluation for transcription and intent recognition."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .intent import Intent, classify_intent
from .transcription import Transcription

_REQUIRED_COLUMNS = {
    "audio_path",
    "reference",
    "intent",
    "accent",
    "background_noise",
}


class Transcriber(Protocol):
    def transcribe(self, audio_path: str | Path) -> Transcription: ...


@dataclass(frozen=True)
class EvaluationScore:
    samples: int
    word_error_rate: float
    intent_accuracy: float


@dataclass(frozen=True)
class EvaluationReport:
    overall: EvaluationScore
    by_accent: dict[str, EvaluationScore]
    by_background_noise: dict[str, EvaluationScore]


@dataclass(frozen=True)
class _Sample:
    audio_path: Path
    reference: str
    expected_intent: Intent
    accent: str
    background_noise: str


@dataclass
class _Counts:
    samples: int = 0
    word_errors: int = 0
    reference_words: int = 0
    correct_intents: int = 0

    def add(self, reference: str, hypothesis: str, expected_intent: Intent) -> None:
        self.samples += 1
        self.word_errors += _word_errors(reference, hypothesis)
        self.reference_words += len(_tokens(reference))
        self.correct_intents += classify_intent(hypothesis).intent is expected_intent

    def score(self) -> EvaluationScore:
        denominator = self.reference_words or 1
        return EvaluationScore(
            samples=self.samples,
            word_error_rate=self.word_errors / denominator,
            intent_accuracy=self.correct_intents / self.samples,
        )


def evaluate_dataset(
    csv_path: str | Path,
    transcriber: Transcriber,
) -> EvaluationReport:
    """Evaluate a labeled CSV and group results by accent and noise condition."""
    manifest_path = Path(csv_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    samples = _read_samples(manifest_path)
    overall = _Counts()
    by_accent: dict[str, _Counts] = defaultdict(_Counts)
    by_noise: dict[str, _Counts] = defaultdict(_Counts)

    for sample in samples:
        try:
            hypothesis = transcriber.transcribe(sample.audio_path).text
        except (FileNotFoundError, RuntimeError) as error:
            raise RuntimeError(f"Failed to transcribe {sample.audio_path}: {error}") from error
        for counts in (overall, by_accent[sample.accent], by_noise[sample.background_noise]):
            counts.add(sample.reference, hypothesis, sample.expected_intent)

    return EvaluationReport(
        overall=overall.score(),
        by_accent={group: counts.score() for group, counts in sorted(by_accent.items())},
        by_background_noise={
            group: counts.score() for group, counts in sorted(by_noise.items())
        },
    )


def _read_samples(manifest_path: Path) -> list[_Sample]:
    with manifest_path.open(encoding="utf-8", newline="") as manifest:
        reader = csv.DictReader(manifest)
        columns = set(reader.fieldnames or ())
        missing = _REQUIRED_COLUMNS - columns
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"Dataset manifest is missing required columns: {names}")

        samples: list[_Sample] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                expected_intent = Intent(row["intent"].strip().casefold())
            except ValueError as error:
                allowed = ", ".join(intent.value for intent in Intent)
                raise ValueError(
                    f"Invalid intent on CSV line {line_number}; use one of: {allowed}"
                ) from error
            audio_path = row["audio_path"].strip()
            reference = row["reference"].strip()
            accent = row["accent"].strip()
            background_noise = row["background_noise"].strip()
            if not all((audio_path, reference, accent, background_noise)):
                raise ValueError(
                    f"CSV line {line_number} has an empty required value."
                )
            path = Path(audio_path)
            if not path.is_absolute():
                path = manifest_path.parent / path
            samples.append(
                _Sample(
                    audio_path=path,
                    reference=reference,
                    expected_intent=expected_intent,
                    accent=accent,
                    background_noise=background_noise,
                )
            )

    if not samples:
        raise ValueError("Dataset manifest contains no evaluation samples.")
    return samples


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _word_errors(reference: str, hypothesis: str) -> int:
    reference_tokens = _tokens(reference)
    hypothesis_tokens = _tokens(hypothesis)
    previous = list(range(len(hypothesis_tokens) + 1))
    for index, reference_token in enumerate(reference_tokens, start=1):
        current = [index]
        for hypothesis_index, hypothesis_token in enumerate(hypothesis_tokens, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1]
                    + (reference_token != hypothesis_token),
                )
            )
        previous = current
    return previous[-1]
