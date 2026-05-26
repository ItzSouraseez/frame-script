"""
config.py — Central configuration for FrameScript transcription pipeline.

All tuneable parameters live here. CLI arguments override these defaults at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

DeviceType = Literal["auto", "cuda", "cpu"]
ComputeType = Literal["float32", "float16", "int8_float16", "int8"]
ModelSize = Literal[
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3",
    "distil-large-v2", "distil-medium.en", "distil-small.en",
]


# ---------------------------------------------------------------------------
# VAD parameters
# ---------------------------------------------------------------------------

@dataclass
class VADConfig:
    """Parameters forwarded directly to faster-whisper's VAD filter."""

    # Minimum duration of silence (ms) to split a segment at.
    min_silence_duration_ms: int = 500

    # Threshold for voice activity detection (0–1). Lower = more aggressive.
    threshold: float = 0.5

    # Padding added to the start/end of each detected speech segment (ms).
    speech_pad_ms: int = 400

    def as_dict(self) -> dict:
        return {
            "min_silence_duration_ms": self.min_silence_duration_ms,
            "threshold": self.threshold,
            "speech_pad_ms": self.speech_pad_ms,
        }


# ---------------------------------------------------------------------------
# Transcription parameters
# ---------------------------------------------------------------------------

@dataclass
class TranscriptionConfig:
    """Parameters passed to faster-whisper's WhisperModel.transcribe()."""

    # Whisper model identifier.
    model_size: ModelSize = "large-v3"

    # Execution device. "auto" will prefer CUDA if available.
    device: DeviceType = "auto"

    # Numeric precision. int8 is fastest on CPU; float16 is best on CUDA.
    compute_type: ComputeType = "int8"

    # Beam size — higher values improve accuracy at the cost of speed.
    beam_size: int = 5

    # Best-of for random sampling (used when temperature > 0).
    best_of: int = 5

    # Language code (e.g. "en"). None = auto-detect.
    language: Optional[str] = None

    # When True, each segment's context is fed into the next decode step.
    # Setting False significantly reduces repetition loops (hallucinations) 
    # on noisy or silent sections.
    condition_on_previous_text: bool = False

    # Enable word-level timestamps.
    word_timestamps: bool = True

    # VAD filter — removes non-speech before feeding to Whisper.
    vad_filter: bool = True

    # VAD-specific settings.
    vad: VADConfig = field(default_factory=VADConfig)

    # Threads used for CPU inference (0 = all available).
    cpu_threads: int = 0

    # Number of workers for parallel decoding (leave at 1 for most cases).
    num_workers: int = 1

    # Temperature for sampling. 0 = greedy/beam.
    temperature: float = 0.0

    # Compression ratio threshold — segments above this are considered
    # hallucinations and are retried with higher temperature.
    compression_ratio_threshold: float = 2.4

    # Log-probability threshold for segment acceptance.
    log_prob_threshold: float = -1.0

    # Probability below which a segment is considered silent / no-speech.
    no_speech_threshold: float = 0.5

    # Maximum tokens per segment. None = Whisper default.
    max_new_tokens: Optional[int] = None


# ---------------------------------------------------------------------------
# Audio extraction parameters
# ---------------------------------------------------------------------------

@dataclass
class AudioConfig:
    """Parameters controlling ffmpeg audio extraction."""

    # Output sample rate expected by Whisper.
    sample_rate: int = 16_000

    # Mono channel (required by Whisper).
    channels: int = 1

    # Codec to use for intermediate audio file.
    codec: Literal["pcm_s16le", "flac"] = "pcm_s16le"

    # File extension matching the codec.
    @property
    def extension(self) -> str:
        return "wav" if self.codec == "pcm_s16le" else "flac"

    # Apply loudnorm filter (EBU R128). Helps with quiet or inconsistent audio.
    normalize: bool = True

    # Target integrated loudness (LUFS). Only used when normalize=True.
    target_lufs: float = -23.0


# ---------------------------------------------------------------------------
# Pipeline / output parameters
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """Top-level pipeline settings."""

    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)

    # Supported input video extensions.
    supported_extensions: tuple[str, ...] = (
        ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".flv",
    )

    # Enable verbose/debug logging.
    verbose: bool = False
