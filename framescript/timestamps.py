"""
timestamps.py — Timestamp data structures and alignment utilities.

faster-whisper returns timestamps that are already aligned to the original
audio timeline (including VAD offsets) when vad_filter=True. This module
provides clean data structures, helpers to convert float seconds to
human-readable time formats, and post-processing to ensure consistency
between segment and word timestamps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class WordTimestamp:
    """A single word with its start/end timestamps and optional probability."""

    word: str
    start: float          # seconds, relative to original video
    end: float            # seconds, relative to original video
    probability: float    # Whisper's token-level confidence (0–1)

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": round(self.probability, 4),
        }


@dataclass
class Segment:
    """
    A contiguous speech segment from the transcript.

    All timestamps are in seconds relative to the *original video timeline*
    (not relative to any VAD-trimmed chunk).
    """

    id: int
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0          # average log-probability of tokens
    no_speech_prob: float = 0.0       # probability that segment is silence
    compression_ratio: float = 0.0    # compression ratio (hallucination proxy)
    words: List[WordTimestamp] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def confidence(self) -> float:
        """Approximate confidence in [0, 1] from avg_logprob."""
        # logprob is in (−∞, 0]; map to probability space.
        return round(math.exp(self.avg_logprob), 4)

    def to_dict(self, include_words: bool = True) -> dict:
        result: dict = {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "avg_logprob": round(self.avg_logprob, 4),
            "confidence": self.confidence,
            "no_speech_prob": round(self.no_speech_prob, 4),
            "compression_ratio": round(self.compression_ratio, 4),
        }
        if include_words and self.words:
            result["words"] = [w.to_dict() for w in self.words]
        return result


@dataclass
class Transcript:
    """Full transcript produced by the pipeline."""

    source_file: str
    duration: float
    language: str
    language_probability: float
    segments: List[Segment] = field(default_factory=list)

    @property
    def words(self) -> List[WordTimestamp]:
        """Flatten all word timestamps from all segments."""
        return [w for seg in self.segments for w in seg.words]

    @property
    def full_text(self) -> str:
        return " ".join(seg.text.strip() for seg in self.segments)

    def to_dict(self, include_words: bool = True) -> dict:
        result: dict = {
            "source_file": self.source_file,
            "duration": round(self.duration, 3),
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "segments": [seg.to_dict(include_words=include_words) for seg in self.segments],
        }
        if include_words:
            flat_words = self.words
            if flat_words:
                result["words"] = [w.to_dict() for w in flat_words]
        return result


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def seconds_to_srt_timestamp(seconds: float) -> str:
    """Convert a float number of seconds to SRT timestamp HH:MM:SS,mmm."""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = round((seconds - int(seconds)) * 1000)
    # Guard against rounding to 1000 ms
    if millis >= 1000:
        millis = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def seconds_to_vtt_timestamp(seconds: float) -> str:
    """Convert a float number of seconds to WebVTT timestamp HH:MM:SS.mmm."""
    srt = seconds_to_srt_timestamp(seconds)
    return srt.replace(",", ".")


def seconds_to_readable(seconds: float) -> str:
    """Human-readable format: [HH:]MM:SS.mmm"""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
    return f"{minutes:02d}:{secs:06.3f}"


# ---------------------------------------------------------------------------
# Post-processing / validation
# ---------------------------------------------------------------------------

def clamp_word_timestamps(segment: Segment) -> Segment:
    """
    Ensure every word's timestamps fall within the enclosing segment's range.
    faster-whisper can occasionally produce word timestamps slightly outside
    the segment boundary due to beam search edge effects.
    """
    for word in segment.words:
        word.start = max(segment.start, min(word.start, segment.end))
        word.end = max(word.start, min(word.end, segment.end))
    return segment


def sort_and_renumber(segments: List[Segment]) -> List[Segment]:
    """Sort segments by start time and re-assign sequential IDs."""
    segments = sorted(segments, key=lambda s: s.start)
    for idx, seg in enumerate(segments):
        seg.id = idx
    return segments


def validate_timeline(segments: List[Segment]) -> List[str]:
    """
    Perform basic sanity checks on the transcript timeline.

    Returns a list of human-readable warning strings. An empty list means
    the timeline is clean.
    """
    warnings: List[str] = []

    for i, seg in enumerate(segments):
        if seg.start < 0:
            warnings.append(f"Segment {i} has negative start time ({seg.start:.3f}s).")
        if seg.end <= seg.start:
            warnings.append(
                f"Segment {i} has end ≤ start ({seg.start:.3f}s – {seg.end:.3f}s)."
            )
        if i > 0 and seg.start < segments[i - 1].end - 0.01:
            warnings.append(
                f"Segments {i-1} and {i} overlap: "
                f"{segments[i-1].end:.3f}s > {seg.start:.3f}s."
            )

        for j, word in enumerate(seg.words):
            if word.start < seg.start - 0.01 or word.end > seg.end + 0.01:
                warnings.append(
                    f"Word '{word.word}' in segment {i} has timestamps "
                    f"({word.start:.3f}–{word.end:.3f}s) outside segment "
                    f"({seg.start:.3f}–{seg.end:.3f}s)."
                )

    return warnings
