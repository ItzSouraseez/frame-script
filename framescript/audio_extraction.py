"""
audio_extraction.py — Extract and normalise audio from video files using ffmpeg.

Responsibilities:
  - Validate that ffmpeg is present on PATH.
  - Convert any supported video format to mono 16 kHz PCM WAV / FLAC.
  - Optionally apply EBU R128 loudness normalisation.
  - Report useful errors for missing files, unsupported formats, and
    unreadable media.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from .config import AudioConfig, PipelineConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def _require_ffmpeg() -> str:
    """Return the absolute path to the ffmpeg binary, or raise RuntimeError."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError(
            "ffmpeg was not found on your PATH. "
            "Install it with: brew install ffmpeg  (macOS) | "
            "sudo apt install ffmpeg  (Debian/Ubuntu) | "
            "https://ffmpeg.org/download.html  (Windows)"
        )
    return binary


def _require_ffprobe() -> str:
    """Return the absolute path to the ffprobe binary, or raise RuntimeError."""
    binary = shutil.which("ffprobe")
    if binary is None:
        raise RuntimeError(
            "ffprobe was not found on your PATH. "
            "It is bundled with ffmpeg — please ensure a complete ffmpeg build is installed."
        )
    return binary


# ---------------------------------------------------------------------------
# Media inspection
# ---------------------------------------------------------------------------

def probe_media(video_path: Path) -> dict:
    """
    Run ffprobe on *video_path* and return parsed JSON metadata.

    Raises
    ------
    FileNotFoundError  : video_path does not exist.
    ValueError         : ffprobe returned a non-zero exit code (unreadable file).
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Input file not found: {video_path}")

    ffprobe = _require_ffprobe()
    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]

    logger.debug("ffprobe command: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            f"ffprobe could not read '{video_path}': {exc.stderr.strip()}"
        ) from exc

    return json.loads(result.stdout)


def get_duration(video_path: Path) -> float:
    """Return the duration (seconds) of a media file."""
    info = probe_media(video_path)
    try:
        return float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Could not determine duration of '{video_path}'. "
            "File may be corrupted or have no duration metadata."
        ) from exc


def has_audio_stream(video_path: Path) -> bool:
    """Return True if the file contains at least one audio stream."""
    info = probe_media(video_path)
    streams = info.get("streams", [])
    return any(s.get("codec_type") == "audio" for s in streams)


# ---------------------------------------------------------------------------
# Loudness normalisation (two-pass EBU R128)
# ---------------------------------------------------------------------------

def _measure_loudness(ffmpeg: str, audio_path: Path) -> dict:
    """
    First pass: measure the integrated loudness of *audio_path*.
    Returns a dict with keys: input_i, input_tp, input_lra, input_thresh.
    """
    cmd = [
        ffmpeg,
        "-i", str(audio_path),
        "-af", "loudnorm=print_format=json",
        "-f", "null", "-",
    ]
    logger.debug("Loudness measurement command: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    # ffmpeg writes loudnorm JSON to stderr
    stderr = result.stderr
    # Extract the JSON blob from the stderr output
    start = stderr.rfind("{")
    end = stderr.rfind("}") + 1
    if start == -1 or end == 0:
        logger.warning("Could not parse loudnorm measurement output; skipping normalisation.")
        return {}

    try:
        return json.loads(stderr[start:end])
    except json.JSONDecodeError:
        logger.warning("loudnorm JSON parse error; skipping normalisation.")
        return {}


def _apply_normalisation(
    ffmpeg: str,
    input_path: Path,
    output_path: Path,
    cfg: AudioConfig,
    measurements: dict,
) -> None:
    """
    Second pass: apply EBU R128 normalisation using the pre-measured values.
    Falls back to simple single-pass loudnorm if measurements are empty.
    """
    if measurements:
        af = (
            f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11:"
            f"measured_I={measurements.get('input_i', -23)}:"
            f"measured_TP={measurements.get('input_tp', -2)}:"
            f"measured_LRA={measurements.get('input_lra', 7)}:"
            f"measured_thresh={measurements.get('input_thresh', -33)}:"
            f"linear=true:print_format=none"
        )
    else:
        af = f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"

    cmd = [
        ffmpeg, "-y",
        "-i", str(input_path),
        "-af", af,
        "-ar", str(cfg.sample_rate),
        "-ac", str(cfg.channels),
        "-acodec", cfg.codec,
        str(output_path),
    ]
    logger.debug("Normalisation command: %s", " ".join(cmd))

    subprocess.run(cmd, capture_output=True, check=True)


# ---------------------------------------------------------------------------
# Core extraction function
# ---------------------------------------------------------------------------

def extract_audio(
    video_path: Path,
    output_dir: Path,
    cfg: Optional[AudioConfig] = None,
    temp_dir: Optional[Path] = None,
) -> Path:
    """
    Extract audio from *video_path* and write an intermediate audio file.

    Parameters
    ----------
    video_path  : Path to the input video file.
    output_dir  : Directory where the extracted audio file is saved.
    cfg         : AudioConfig instance. Defaults to AudioConfig().
    temp_dir    : Optional temporary directory for multi-pass processing.

    Returns
    -------
    Path to the extracted audio file (WAV or FLAC).

    Raises
    ------
    FileNotFoundError : Input file missing.
    ValueError        : No audio stream or unreadable file.
    RuntimeError      : ffmpeg not found.
    subprocess.CalledProcessError : ffmpeg command failed.
    """
    if cfg is None:
        cfg = AudioConfig()

    ffmpeg = _require_ffmpeg()

    # --- Validate input -------------------------------------------------------
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    if not has_audio_stream(video_path):
        raise ValueError(
            f"The file '{video_path.name}' contains no audio streams. "
            "Cannot produce a transcript."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_filename = video_path.stem + f"_audio.{cfg.extension}"
    audio_path = output_dir / audio_filename

    logger.info("Extracting audio from '%s' …", video_path.name)

    if cfg.normalize:
        # --- Two-pass loudness normalisation ----------------------------------
        # Pass 1: raw extraction to a temp file.
        _tmp_dir = temp_dir or Path(tempfile.mkdtemp())
        raw_audio = _tmp_dir / ("raw_" + audio_filename)

        raw_cmd = [
            ffmpeg, "-y",
            "-i", str(video_path),
            "-vn",                         # drop video stream
            "-ar", str(cfg.sample_rate),
            "-ac", str(cfg.channels),
            "-acodec", cfg.codec,
            str(raw_audio),
        ]
        logger.debug("Raw extraction command: %s", " ".join(raw_cmd))

        try:
            subprocess.run(raw_cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            raise subprocess.CalledProcessError(
                exc.returncode, exc.cmd,
                output=exc.stdout,
                stderr=f"ffmpeg audio extraction failed: {exc.stderr.strip()}",
            ) from exc

        # Pass 1b: measure loudness.
        logger.info("Measuring loudness for normalisation …")
        measurements = _measure_loudness(ffmpeg, raw_audio)

        # Pass 2: write normalised output.
        logger.info("Applying loudness normalisation (target: %s LUFS) …", cfg.target_lufs)
        _apply_normalisation(ffmpeg, raw_audio, audio_path, cfg, measurements)

        # Clean up raw temp file.
        try:
            raw_audio.unlink()
        except OSError:
            pass

    else:
        # --- Single-pass extraction -------------------------------------------
        cmd = [
            ffmpeg, "-y",
            "-i", str(video_path),
            "-vn",
            "-ar", str(cfg.sample_rate),
            "-ac", str(cfg.channels),
            "-acodec", cfg.codec,
            str(audio_path),
        ]
        logger.debug("Extraction command: %s", " ".join(cmd))

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            raise subprocess.CalledProcessError(
                exc.returncode, exc.cmd,
                output=exc.stdout,
                stderr=f"ffmpeg audio extraction failed: {exc.stderr.strip()}",
            ) from exc

    if not audio_path.exists() or audio_path.stat().st_size == 0:
        raise ValueError(
            "ffmpeg produced an empty audio file. "
            "The video may have a silent or corrupted audio track."
        )

    logger.info(
        "Audio extracted → %s  (%.1f MB)",
        audio_path,
        audio_path.stat().st_size / 1_048_576,
    )
    return audio_path


# ---------------------------------------------------------------------------
# Validation helper (used by CLI)
# ---------------------------------------------------------------------------

def validate_input_file(video_path: Path, pipeline_cfg: PipelineConfig) -> None:
    """
    Raise a descriptive error if *video_path* is not a valid, supported input.
    Does *not* extract audio — use for early CLI validation only.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Input file not found: {video_path}")

    if not video_path.is_file():
        raise ValueError(f"'{video_path}' is not a regular file.")

    suffix = video_path.suffix.lower()
    if suffix not in pipeline_cfg.supported_extensions:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported types: {', '.join(pipeline_cfg.supported_extensions)}"
        )
