"""
transcription.py — Speech-to-text transcription using faster-whisper.

Responsibilities:
  - Load the WhisperModel with graceful GPU → CPU fallback.
  - Run transcription with VAD filtering and beam search.
  - Map raw faster-whisper output into our clean Segment / WordTimestamp types.
  - Log progress for long files via a lightweight callback mechanism.
  - Expose a high-level `transcribe()` function for the pipeline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Generator, List, Optional, Tuple

from .config import TranscriptionConfig
from .timestamps import (
    Segment,
    Transcript,
    WordTimestamp,
    clamp_word_timestamps,
    sort_and_renumber,
    validate_timeline,
)

logger = logging.getLogger(__name__)

# Lazy import so that the module loads even without faster-whisper installed.
# We raise a friendly error at call-time if missing.
try:
    from faster_whisper import WhisperModel  # type: ignore
    from faster_whisper.transcribe import Segment as FWSegment  # type: ignore
    _FASTER_WHISPER_AVAILABLE = True
except ImportError:
    _FASTER_WHISPER_AVAILABLE = False


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(cfg: TranscriptionConfig) -> "WhisperModel":
    """
    Load a WhisperModel.

    If the requested device is "cuda" (or "auto" with a CUDA device available)
    but loading fails (e.g. out of VRAM), automatically falls back to CPU/int8.

    Parameters
    ----------
    cfg : TranscriptionConfig

    Returns
    -------
    WhisperModel instance ready for inference.
    """
    if not _FASTER_WHISPER_AVAILABLE:
        raise ImportError(
            "faster-whisper is not installed. "
            "Run: pip install faster-whisper"
        )

    device = cfg.device
    compute_type = cfg.compute_type

    # Resolve "auto" device.
    if device == "auto":
        try:
            import torch  # type: ignore
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    logger.info(
        "Loading Whisper model '%s' on %s with compute_type=%s …",
        cfg.model_size, device, compute_type,
    )

    try:
        model = WhisperModel(
            cfg.model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cfg.cpu_threads,
            num_workers=cfg.num_workers,
        )
        logger.info("Model loaded successfully on %s.", device)
        return model

    except Exception as gpu_exc:
        if device != "cpu":
            logger.warning(
                "Failed to load model on %s (%s). "
                "Falling back to CPU with int8 compute type.",
                device, gpu_exc,
            )
            model = WhisperModel(
                cfg.model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=cfg.cpu_threads,
                num_workers=cfg.num_workers,
            )
            logger.info("Model loaded on CPU (fallback).")
            return model
        raise


# ---------------------------------------------------------------------------
# Raw segment conversion
# ---------------------------------------------------------------------------

def _convert_segment(fw_seg: "FWSegment", seg_id: int, word_timestamps: bool) -> Segment:
    """
    Convert a faster-whisper Segment (named tuple) to our Segment dataclass.

    faster-whisper already accounts for VAD offsets internally and returns
    timestamps relative to the full audio timeline, so no manual offset
    adjustment is needed.
    """
    words: List[WordTimestamp] = []

    if word_timestamps and fw_seg.words:
        for fw_word in fw_seg.words:
            words.append(
                WordTimestamp(
                    word=fw_word.word,
                    start=float(fw_word.start),
                    end=float(fw_word.end),
                    probability=float(fw_word.probability),
                )
            )

    seg = Segment(
        id=seg_id,
        start=float(fw_seg.start),
        end=float(fw_seg.end),
        text=fw_seg.text.strip(),
        avg_logprob=float(fw_seg.avg_logprob),
        no_speech_prob=float(fw_seg.no_speech_prob),
        compression_ratio=float(fw_seg.compression_ratio),
        words=words,
    )

    # Clamp word timestamps to segment boundaries.
    if words:
        seg = clamp_word_timestamps(seg)

    return seg


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

class ProgressTracker:
    """
    Lightweight progress reporter for long transcription jobs.

    Calls *callback* at most once per *report_interval_s* seconds.
    """

    def __init__(
        self,
        duration: float,
        callback: Optional[Callable[[float, float], None]] = None,
        report_interval_s: float = 15.0,
    ) -> None:
        self.duration = max(duration, 0.001)
        self.callback = callback
        self.report_interval_s = report_interval_s
        self._last_report_wall: float = time.monotonic()
        self._last_report_media: float = 0.0

    def update(self, current_media_time: float) -> None:
        """Call this after each decoded segment with its end timestamp."""
        now = time.monotonic()
        if now - self._last_report_wall >= self.report_interval_s:
            pct = min(100.0, current_media_time / self.duration * 100)
            logger.info("  Transcription progress: %.1f%% (%.1fs / %.1fs)", pct, current_media_time, self.duration)
            if self.callback:
                self.callback(current_media_time, self.duration)
            self._last_report_wall = now
            self._last_report_media = current_media_time


# ---------------------------------------------------------------------------
# Core transcription function
# ---------------------------------------------------------------------------

def transcribe(
    audio_path: Path,
    source_video_path: Path,
    duration: float,
    cfg: Optional[TranscriptionConfig] = None,
    model: Optional["WhisperModel"] = None,
    progress_callback: Optional[Callable[[float, float], None]] = None,
) -> Transcript:
    """
    Transcribe *audio_path* and return a :class:`Transcript`.

    Parameters
    ----------
    audio_path       : Path to the extracted audio file (WAV/FLAC, 16 kHz mono).
    source_video_path: Original video path — stored in the transcript metadata.
    duration         : Duration (seconds) of the original video.
    cfg              : TranscriptionConfig. Defaults to TranscriptionConfig().
    model            : Pre-loaded WhisperModel (avoids reloading between calls).
    progress_callback: Optional ``fn(current_s, total_s)`` called during transcription.

    Returns
    -------
    Transcript object with all segments and (optionally) word timestamps.
    """
    if not _FASTER_WHISPER_AVAILABLE:
        raise ImportError(
            "faster-whisper is not installed. Run: pip install faster-whisper"
        )

    if cfg is None:
        from .config import TranscriptionConfig as _TC
        cfg = _TC()

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    # Load model if not provided.
    if model is None:
        model = load_model(cfg)

    # Build transcription kwargs.
    transcribe_kwargs: dict = {
        "beam_size": cfg.beam_size,
        "best_of": cfg.best_of,
        "temperature": cfg.temperature,
        "condition_on_previous_text": cfg.condition_on_previous_text,
        "word_timestamps": cfg.word_timestamps,
        "vad_filter": cfg.vad_filter,
        "compression_ratio_threshold": cfg.compression_ratio_threshold,
        "log_prob_threshold": cfg.log_prob_threshold,
        "no_speech_threshold": cfg.no_speech_threshold,
    }

    if cfg.language:
        transcribe_kwargs["language"] = cfg.language

    if cfg.max_new_tokens is not None:
        transcribe_kwargs["max_new_tokens"] = cfg.max_new_tokens

    if cfg.vad_filter:
        transcribe_kwargs["vad_parameters"] = cfg.vad.as_dict()

    logger.info("Starting transcription (model=%s, beam_size=%d, vad=%s) …",
                cfg.model_size, cfg.beam_size, cfg.vad_filter)

    start_wall = time.monotonic()

    # --- Run transcription ---------------------------------------------------
    try:
        segments_generator, info = model.transcribe(
            str(audio_path),
            **transcribe_kwargs,
        )
    except Exception as exc:
        raise RuntimeError(f"Transcription failed: {exc}") from exc

    detected_language = info.language
    lang_prob = float(info.language_probability)
    logger.info(
        "Detected language: %s (probability: %.2f%%)",
        detected_language, lang_prob * 100,
    )

    # --- Consume generator with progress tracking ----------------------------
    tracker = ProgressTracker(duration, callback=progress_callback)
    raw_segments: List[Segment] = []
    seg_id = 0

    for fw_seg in segments_generator:
        seg = _convert_segment(fw_seg, seg_id, cfg.word_timestamps)

        # Filter out near-empty segments (whitespace only).
        if not seg.text:
            logger.debug("Skipping empty segment at %.3fs.", seg.start)
            continue

        raw_segments.append(seg)
        seg_id += 1
        tracker.update(seg.end)

    elapsed = time.monotonic() - start_wall
    logger.info(
        "Transcription complete: %d segments in %.1fs (%.1f× real-time).",
        len(raw_segments), elapsed,
        duration / max(elapsed, 0.001),
    )

    # --- Post-process --------------------------------------------------------
    segments = sort_and_renumber(raw_segments)

    warnings = validate_timeline(segments)
    for w in warnings:
        logger.warning("Timeline: %s", w)

    return Transcript(
        source_file=str(source_video_path),
        duration=duration,
        language=detected_language,
        language_probability=lang_prob,
        segments=segments,
    )
