"""Optional local speech-to-text adapter using faster-whisper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str | None


class FasterWhisperTranscriber:
    """Transcribe audio locally; the model is loaded only when first used."""

    def __init__(
        self,
        model_size: str = "base",
        language: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self._model: Any | None = None

    def transcribe(self, audio_path: str | Path) -> Transcription:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        model = self._get_model()
        segments, info = model.transcribe(
            str(path),
            language=self.language,
            beam_size=5,
            vad_filter=True,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not text:
            raise RuntimeError("No speech was detected in the audio.")
        return Transcription(text=text, language=getattr(info, "language", None))

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise RuntimeError(
                    "Audio transcription requires faster-whisper. "
                    "Install it with: pip install '.[audio]'"
                ) from error
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model
