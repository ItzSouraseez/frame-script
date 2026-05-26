# FrameScript 🎬

**Offline, production-quality video transcription with accurate timestamps.**

FrameScript uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2 backend) and `ffmpeg` to transcribe local video files into multiple machine-readable and human-readable formats — with no cloud APIs, no data leaving your machine.

---

## Features

| Feature | Detail |
|---|---|
| **Local-only** | No API keys, no internet required after model download |
| **VAD filtering** | Removes silence/non-speech before Whisper; preserves original timestamps |
| **Word timestamps** | Per-word start/end with confidence scores |
| **Multiple outputs** | JSON, TXT, SRT, VTT |
| **GPU + CPU** | float16 on CUDA, int8 on CPU, automatic fallback |
| **Beam search** | Configurable beam size for accuracy vs speed trade-off |
| **EBU R128** | Optional two-pass loudness normalisation |
| **Long videos** | Streaming generator — no memory spikes |

---

## Requirements

- Python ≥ 3.9
- [ffmpeg](https://ffmpeg.org/download.html) on your `PATH`

---

## Installation

### 1. Install ffmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
```

### 2. Clone and install Python dependencies

```bash
git clone https://github.com/your-org/frame-script.git
cd frame-script

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate    # macOS / Linux
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Or install as an editable package (gives you the `framescript` CLI command)
pip install -e ".[dev]"
```

### 3. (Optional) GPU support

```bash
# CUDA 12.x
pip install faster-whisper[gpu]
```

---

## Quick Start

```bash
python transcribe_video.py \
  --input /path/to/your/video.mp4 \
  --output ./transcript_output
```

This runs with sensible defaults: `large-v3` model, VAD enabled, word timestamps, EBU R128 normalisation.

---

## Full CLI Reference

```
python transcribe_video.py [OPTIONS]

Required:
  --input  / -i   PATH   Path to the input video file.
  --output / -o   DIR    Directory to write output files.

Model / Device:
  --model         STR    Whisper model size. Default: large-v3
                         Options: tiny, base, small, medium, large-v1,
                                  large-v2, large-v3, distil-large-v2
  --device        STR    auto | cuda | cpu. Default: auto
  --compute-type  STR    float32 | float16 | int8_float16 | int8
                         Default: int8 (CPU), float16 (CUDA)
  --cpu-threads   INT    CPU inference threads (0=all). Default: 0

Accuracy:
  --beam-size     INT    Beam width. Higher = more accurate. Default: 5
  --best-of       INT    Sampling candidates (temp>0). Default: 5
  --language      STR    Language code e.g. en, fr. Default: auto-detect
  --temperature   FLOAT  Sampling temperature. 0=beam search. Default: 0
  --no-condition-on-previous-text
                         Disable context conditioning. Helps with noisy audio.

VAD:
  --vad-filter / --no-vad-filter     Enable/disable VAD. Default: on
  --vad-min-silence-ms   INT         Silence to split at (ms). Default: 500
  --vad-threshold        FLOAT       Voice probability threshold. Default: 0.5
  --vad-speech-pad-ms    INT         Padding around speech (ms). Default: 400

Timestamps:
  --word-timestamps / --no-word-timestamps   Default: on

Audio:
  --no-normalize         Skip loudness normalisation. Default: normalise
  --audio-codec          pcm_s16le | flac. Default: pcm_s16le

Output:
  --no-word-timestamps-in-json   Smaller JSON, omits word array.
  --keep-audio                   Keep extracted audio file.

Misc:
  --verbose / -v         Debug logging.
  --help                 Show this message and exit.
```

---

## Examples

### Accurate transcription with GPU

```bash
python transcribe_video.py \
  --input lecture.mp4 \
  --output ./out \
  --model large-v3 \
  --device cuda \
  --compute-type float16 \
  --beam-size 5 \
  --word-timestamps
```

### Fast draft with small model on CPU

```bash
python transcribe_video.py \
  --input interview.mov \
  --output ./out \
  --model small \
  --device cpu \
  --compute-type int8 \
  --beam-size 1 \
  --no-word-timestamps
```

### French video, no VAD

```bash
python transcribe_video.py \
  --input film.mkv \
  --output ./out \
  --language fr \
  --no-vad-filter
```

### Programmatic use

```python
from pathlib import Path
from framescript import (
    AudioConfig, TranscriptionConfig, PipelineConfig,
    extract_audio, get_duration, load_model, transcribe, export_all,
)

video = Path("my_video.mp4")
out_dir = Path("./output")

# Build config
cfg = PipelineConfig()
cfg.transcription.model_size = "large-v3"
cfg.transcription.word_timestamps = True

# Run pipeline
duration = get_duration(video)
audio_path = extract_audio(video, out_dir / ".tmp", cfg.audio)
model = load_model(cfg.transcription)
transcript = transcribe(audio_path, video, duration, cfg.transcription, model)

# Export
paths = export_all(transcript, out_dir)
print(paths)
```

---

## Output Files

| File | Description |
|---|---|
| `transcript.json` | Full machine-readable transcript with all metadata |
| `transcript.txt` | Human-readable text with timestamps |
| `subtitles.srt` | SubRip subtitles — compatible with all video players |
| `subtitles.vtt` | WebVTT subtitles — compatible with HTML5 `<video>` |

### `transcript.json` schema

```jsonc
{
  "source_file": "/path/to/video.mp4",
  "duration": 123.456,
  "language": "en",
  "language_probability": 0.9987,
  "segments": [
    {
      "id": 0,
      "start": 1.234,
      "end": 4.567,
      "text": "Hello, world.",
      "avg_logprob": -0.142,
      "confidence": 0.8676,
      "no_speech_prob": 0.012,
      "compression_ratio": 1.15,
      "words": [
        { "word": "Hello,", "start": 1.234, "end": 1.780, "probability": 0.97 },
        { "word": "world.", "start": 1.840, "end": 2.300, "probability": 0.96 }
      ]
    }
  ],
  "words": [ ... ]  // flat list of all words
}
```

---

## Models

| Model | Size | VRAM | Relative Speed | Notes |
|---|---|---|---|---|
| `tiny` | 39 M | ~1 GB | ~32× | Quick drafts |
| `base` | 74 M | ~1 GB | ~16× | |
| `small` | 244 M | ~2 GB | ~6× | |
| `medium` | 769 M | ~5 GB | ~2× | |
| `large-v3` | 1550 M | ~10 GB | 1× | **Recommended** |
| `distil-large-v2` | 756 M | ~5 GB | ~6× | Distilled, English-only |

Models are downloaded automatically on first run and cached in `~/.cache/huggingface/hub/`.

---

## Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# With coverage
pytest --cov=framescript --cov-report=term-missing
```

---

## Architecture

```
framescript/
├── __init__.py          Public API surface
├── config.py            Configuration dataclasses (VADConfig, TranscriptionConfig, …)
├── audio_extraction.py  ffmpeg audio extraction + EBU R128 normalisation
├── transcription.py     faster-whisper inference, model loading, GPU fallback
├── timestamps.py        Segment / WordTimestamp types, formatting, validation
└── exporters.py         JSON, TXT, SRT, VTT writers
transcribe_video.py      Convenience entry point
tests/
├── test_timestamps.py   Unit tests for timestamp utilities
└── test_exporters.py    Integration tests for all exporters
```

### Timestamp Accuracy

FrameScript does **not** manually offset timestamps. faster-whisper's VAD filter works internally on the raw audio and returns segment timestamps that are already relative to the **full audio timeline** (not trimmed chunks). This means word-level and segment-level timestamps map directly to the original video time — no offset math needed.

### Extending FrameScript

- **Speaker diarization**: Replace `transcription.py`'s `transcribe()` with a pyannote.audio pipeline feeding speaker labels into each `Segment`.
- **Custom VAD**: Pass your own `vad_parameters` dict through `VADConfig`.
- **Alternative models**: Drop in any CTranslate2-compatible Whisper checkpoint by setting `model_size` to a local path.

---

## License

MIT — see `LICENSE` for details.