"""
framescript — Offline video transcription with accurate timestamps.

Package layout:
    framescript/
        __init__.py      — Public API surface.
        config.py        — Configuration dataclasses.
        audio_extraction.py — ffmpeg-based audio extraction.
        transcription.py — faster-whisper transcription engine.
        timestamps.py    — Timestamp data structures and utilities.
        exporters.py     — Output formatters (JSON, TXT, SRT, VTT).
        cli.py           — Command-line interface.
"""

from .config import (
    AudioConfig,
    PipelineConfig,
    TranscriptionConfig,
    VADConfig,
)
from .timestamps import Segment, Transcript, WordTimestamp
from .audio_extraction import extract_audio, get_duration, validate_input_file
from .transcription import load_model, transcribe
from .exporters import export_all, export_json, export_srt, export_txt, export_vtt

__version__ = "1.0.0"
__author__ = "FrameScript"

__all__ = [
    # Config
    "AudioConfig",
    "PipelineConfig",
    "TranscriptionConfig",
    "VADConfig",
    # Data structures
    "Segment",
    "Transcript",
    "WordTimestamp",
    # Pipeline functions
    "extract_audio",
    "get_duration",
    "validate_input_file",
    "load_model",
    "transcribe",
    # Exporters
    "export_all",
    "export_json",
    "export_srt",
    "export_txt",
    "export_vtt",
]
