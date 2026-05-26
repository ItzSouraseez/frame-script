#!/usr/bin/env python3
"""
examples/generate_test_fixture.py

Generates a short synthetic audio file (silence + sine tone bursts) and a
dummy video wrapping it, so you can test FrameScript without a real video.

Requirements (in addition to framescript deps):
    pip install numpy

Usage:
    python examples/generate_test_fixture.py
    # Writes: examples/fixtures/test_video.mp4

Then transcribe it:
    python transcribe_video.py \
        --input examples/fixtures/test_video.mp4 \
        --output examples/fixtures/output \
        --model tiny \
        --device cpu \
        --compute-type int8
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent / "fixtures"
OUTPUT_VIDEO = FIXTURE_DIR / "test_video.mp4"
FIXTURE_DIR.mkdir(parents=True, exist_ok=True)


def _write_wav(path: Path, samples: list[float], sample_rate: int = 16_000) -> None:
    """Write raw PCM samples as a 16-bit mono WAV file (no numpy needed)."""
    num_samples = len(samples)
    data_size = num_samples * 2  # 2 bytes per int16 sample
    with open(path, "wb") as f:
        # RIFF header
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        # fmt chunk
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))           # chunk size
        f.write(struct.pack("<H", 1))            # PCM
        f.write(struct.pack("<H", 1))            # mono
        f.write(struct.pack("<I", sample_rate))  # sample rate
        f.write(struct.pack("<I", sample_rate * 2))  # byte rate
        f.write(struct.pack("<H", 2))            # block align
        f.write(struct.pack("<H", 16))           # bits per sample
        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        for s in samples:
            # Clamp and convert to int16
            val = max(-32768, min(32767, int(s * 32767)))
            f.write(struct.pack("<h", val))


def generate_fixture() -> None:
    import math

    sample_rate = 16_000
    duration_s = 15  # total fixture length

    # Build signal: alternating silence and 440 Hz sine tone bursts.
    # Pattern: 0.5s silence, 2s tone, 1s silence, 2s tone, 0.5s silence, …
    pattern = [
        (0.5, 0.0),   # silence
        (2.0, 440.0), # tone (simulates speech)
        (1.0, 0.0),   # silence
        (2.0, 880.0), # tone
        (0.5, 0.0),   # silence
        (2.0, 440.0), # tone
        (1.0, 0.0),   # silence
        (2.0, 220.0), # tone
        (3.5, 0.0),   # trailing silence
    ]

    samples: list[float] = []
    t = 0.0
    for seg_dur, freq in pattern:
        n = int(seg_dur * sample_rate)
        for i in range(n):
            if freq > 0:
                val = 0.3 * math.sin(2 * math.pi * freq * (t + i / sample_rate))
            else:
                val = 0.0
            samples.append(val)
        t += seg_dur

    print(f"Generated {len(samples)} samples ({len(samples)/sample_rate:.1f}s audio)")

    # Write WAV to a temp file.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    _write_wav(wav_path, samples, sample_rate)
    print(f"WAV written → {wav_path}")

    # Wrap in an MP4 container using ffmpeg.
    # We add a black video stream to make it a proper video file.
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=black:s=320x240:r=10:d={sum(d for d, _ in pattern)}",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
        "-c:a", "aac", "-b:a", "64k",
        "-shortest",
        str(OUTPUT_VIDEO),
    ]
    print("Creating test MP4 with ffmpeg …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ffmpeg error:", result.stderr)
        sys.exit(1)

    wav_path.unlink()
    print(f"\n✅ Test fixture created: {OUTPUT_VIDEO}")
    print("\nTranscribe it with:")
    print(
        f"  python transcribe_video.py \\\n"
        f"    --input {OUTPUT_VIDEO} \\\n"
        f"    --output {FIXTURE_DIR / 'output'} \\\n"
        f"    --model tiny \\\n"
        f"    --device cpu \\\n"
        f"    --compute-type int8"
    )


if __name__ == "__main__":
    generate_fixture()
