"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from .actions import dispatch_action
from .evaluation import EvaluationReport, EvaluationScore, evaluate_dataset
from .intent import classify_intent
from .transcription import FasterWhisperTranscriber


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-intent",
        description="Transcribe a short clip and recognize its voice-command intent.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_parser = subparsers.add_parser(
        "classify", help="classify already-transcribed text"
    )
    classify_parser.add_argument("text", help="recognized or typed command")
    classify_parser.add_argument(
        "--execute",
        action="store_true",
        help="perform supported browser actions; calls require confirmation",
    )

    transcribe_parser = subparsers.add_parser(
        "transcribe", help="transcribe an audio clip and classify its intent"
    )
    transcribe_parser.add_argument("audio", help="path to a local audio file")
    transcribe_parser.add_argument("--model", default="base", help="Whisper model size")
    transcribe_parser.add_argument(
        "--language",
        default=None,
        help="language code such as en or hi; omit for automatic detection",
    )
    transcribe_parser.add_argument(
        "--execute",
        action="store_true",
        help="perform supported browser actions; calls require confirmation",
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="measure results from a labeled audio CSV manifest"
    )
    evaluate_parser.add_argument("manifest", help="path to the evaluation CSV")
    evaluate_parser.add_argument("--model", default="base", help="Whisper model size")
    evaluate_parser.add_argument(
        "--language",
        default=None,
        help="language code such as en or hi; omit for automatic detection",
    )
    return parser


def _print_score(label: str, score: EvaluationScore) -> None:
    print(
        f"{label}: samples={score.samples}, "
        f"WER={score.word_error_rate:.3f}, "
        f"intent_accuracy={score.intent_accuracy:.1%}"
    )


def _print_report(report: EvaluationReport) -> None:
    _print_score("Overall", report.overall)
    for accent, score in report.by_accent.items():
        _print_score(f"Accent [{accent}]", score)
    for noise, score in report.by_background_noise.items():
        _print_score(f"Background noise [{noise}]", score)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "evaluate":
            transcriber = FasterWhisperTranscriber(
                model_size=args.model,
                language=args.language,
            )
            _print_report(evaluate_dataset(args.manifest, transcriber))
            return 0
        if args.command == "classify":
            transcript = args.text
            language = None
        else:
            transcription = FasterWhisperTranscriber(
                model_size=args.model,
                language=args.language,
            ).transcribe(args.audio)
            transcript = transcription.text
            language = transcription.language
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    result = classify_intent(transcript)
    print(f"Transcript: {transcript}")
    if language:
        print(f"Detected language: {language}")
    print(f"Intent: {result.intent.value}")
    if result.target:
        print(f"Target: {result.target}")

    if result.intent.value == "call" and args.execute:
        try:
            confirmation = input("Open the phone handler for this number? [y/N] ")
        except EOFError:
            confirmation = ""
        if confirmation.strip().casefold() not in {"y", "yes"}:
            print("Call cancelled.")
            return 0

    action = dispatch_action(result, execute=args.execute)
    print(action.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
