# Voice Command Intent Recogniser

A small Python CLI that transcribes local audio clips, classifies short commands
as `open`, `search`, `stop`, or `call`, and previews a corresponding action.
The intent parser handles common English and Hindi/Hinglish command forms; it
does not claim to be an accent-specific acoustic model.

## Setup

```sh
python -m pip install -e ".[audio]"
```

The audio extra uses the multilingual `faster-whisper` model locally. The first
transcription downloads the selected model (default: `base`); model size affects
speed, memory use, and recognition quality. Specify `--language en` or `--language
hi` to guide decoding, or omit it for language detection.

## Use

Classify text without installing the audio extra:

```sh
voice-intent classify "YouTube kholo"
voice-intent classify "search for weather in Pune"
```

Transcribe and classify an audio file:

```sh
voice-intent transcribe command.wav
voice-intent transcribe command.wav --model small --language en
```

Actions are previews unless `--execute` is passed. Search opens a Google results
page; open supports YouTube, Gmail, Google, Maps, and explicit `http(s)` URLs.
Calls are limited to explicit phone numbers and require a second confirmation.
`stop` is recognized but requires an application-specific playback controller,
which is intentionally not assumed by this standalone CLI.

## Accent and noise evaluation

Prepare a CSV manifest with one consented recording per row:

```csv
audio_path,reference,intent,accent,background_noise
clips/speaker-01.wav,open YouTube,open,Indian English,quiet
clips/speaker-02.wav,search weather in Pune,search,Indian English,cafe
```

Paths are relative to the manifest. `accent` and `background_noise` are labels
you choose consistently for the dataset (for example, an accent label and
`quiet`, `street`, or `cafe`). Run:

```sh
voice-intent evaluate dataset.csv --model base
```

The report includes word error rate (WER) and intent accuracy overall and
grouped by accent and noise condition. Use the same split and labeling rules
when comparing models; do not treat text-only unit tests as acoustic results.

## Testing

Run the dependency-free test suite with:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover noisy/colloquial transcript variations and action safety. Real
accent and background-noise evaluation should use consented recordings from
speakers with varied Indian English accents and report transcription errors
separately from intent accuracy; the current tests use representative text
transcripts and do not claim acoustic benchmarking.
