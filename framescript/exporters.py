"""
exporters.py — Write transcripts to disk in multiple output formats.

Supported formats:
  - transcript.json  : Machine-readable full transcript with all metadata.
  - transcript.txt   : Human-readable plain text.
  - subtitles.srt    : SubRip subtitle format.
  - subtitles.vtt    : WebVTT subtitle format.
"""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import Optional

from .timestamps import (
    Segment,
    Transcript,
    seconds_to_srt_timestamp,
    seconds_to_vtt_timestamp,
    seconds_to_readable,
)

logger = logging.getLogger(__name__)

# Maximum characters per subtitle line (SRT/VTT).
_MAX_SUBTITLE_LINE_LEN = 80

# Maximum characters per line in TXT output.
_TXT_LINE_WIDTH = 90


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wrap_subtitle_text(text: str, max_len: int = _MAX_SUBTITLE_LINE_LEN) -> str:
    """
    Wrap long subtitle text across multiple lines without breaking words.
    If the text fits on a single line it is returned unchanged.
    """
    if len(text) <= max_len:
        return text
    lines = textwrap.wrap(text, width=max_len)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON exporter
# ---------------------------------------------------------------------------

def export_json(
    transcript: Transcript,
    output_dir: Path,
    filename: str = "transcript.json",
    include_words: bool = True,
    indent: int = 2,
) -> Path:
    """
    Write the full transcript as JSON.

    Parameters
    ----------
    transcript  : The Transcript object to serialise.
    output_dir  : Directory where the file will be written.
    filename    : Output filename. Default: transcript.json.
    include_words: Whether to embed word-level timestamps.
    indent      : JSON indentation level.

    Returns
    -------
    Path to the written JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    data = transcript.to_dict(include_words=include_words)

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=indent)

    logger.info("JSON transcript written → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Plain-text exporter
# ---------------------------------------------------------------------------

def export_txt(
    transcript: Transcript,
    output_dir: Path,
    filename: str = "transcript.txt",
    show_timestamps: bool = True,
) -> Path:
    """
    Write a human-readable plain-text transcript.

    Each segment is preceded by its timestamp range when *show_timestamps*
    is True.

    Returns
    -------
    Path to the written TXT file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    lines: list[str] = []

    # Header
    lines.append("=" * _TXT_LINE_WIDTH)
    lines.append(f"TRANSCRIPT — {Path(transcript.source_file).name}")
    lines.append(f"Duration   : {seconds_to_readable(transcript.duration)}")
    lines.append(f"Language   : {transcript.language.upper()} "
                 f"(confidence {transcript.language_probability * 100:.1f}%)")
    lines.append(f"Segments   : {len(transcript.segments)}")
    lines.append("=" * _TXT_LINE_WIDTH)
    lines.append("")

    for seg in transcript.segments:
        if show_timestamps:
            ts = f"[{seconds_to_readable(seg.start)} → {seconds_to_readable(seg.end)}]"
            lines.append(ts)

        # Wrap long text.
        wrapped = textwrap.fill(seg.text, width=_TXT_LINE_WIDTH)
        lines.append(wrapped)
        lines.append("")   # blank line between segments

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    logger.info("TXT transcript written → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# SRT exporter
# ---------------------------------------------------------------------------

def export_srt(
    transcript: Transcript,
    output_dir: Path,
    filename: str = "subtitles.srt",
) -> Path:
    """
    Write an SRT subtitle file.

    Format:
        <index>
        HH:MM:SS,mmm --> HH:MM:SS,mmm
        <text>
        <blank line>

    Returns
    -------
    Path to the written SRT file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    blocks: list[str] = []

    for idx, seg in enumerate(transcript.segments, start=1):
        start_ts = seconds_to_srt_timestamp(seg.start)
        end_ts = seconds_to_srt_timestamp(seg.end)
        text = _wrap_subtitle_text(seg.text.strip())

        block = f"{idx}\n{start_ts} --> {end_ts}\n{text}"
        blocks.append(block)

    content = "\n\n".join(blocks) + "\n"

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(content)

    logger.info("SRT subtitles written → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# WebVTT exporter
# ---------------------------------------------------------------------------

def export_vtt(
    transcript: Transcript,
    output_dir: Path,
    filename: str = "subtitles.vtt",
) -> Path:
    """
    Write a WebVTT subtitle file.

    Format:
        WEBVTT
        <blank line>
        [optional cue id]
        HH:MM:SS.mmm --> HH:MM:SS.mmm
        <text>
        <blank line>

    Returns
    -------
    Path to the written VTT file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    lines: list[str] = ["WEBVTT", ""]

    for idx, seg in enumerate(transcript.segments, start=1):
        start_ts = seconds_to_vtt_timestamp(seg.start)
        end_ts = seconds_to_vtt_timestamp(seg.end)
        text = _wrap_subtitle_text(seg.text.strip())

        lines.append(str(idx))
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(text)
        lines.append("")

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    logger.info("VTT subtitles written → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Convenience: export all formats at once
# ---------------------------------------------------------------------------

def export_all(
    transcript: Transcript,
    output_dir: Path,
    include_words: bool = True,
    show_timestamps_in_txt: bool = True,
) -> dict[str, Path]:
    """
    Export the transcript in all supported formats.

    Returns
    -------
    A dict mapping format names to their output paths:
        {"json": ..., "txt": ..., "srt": ..., "vtt": ...}
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    return {
        "json": export_json(transcript, output_dir, include_words=include_words),
        "txt": export_txt(transcript, output_dir, show_timestamps=show_timestamps_in_txt),
        "srt": export_srt(transcript, output_dir),
        "vtt": export_vtt(transcript, output_dir),
    }
