"""
tests/test_exporters.py — Integration tests for all output format exporters.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from framescript.exporters import export_all, export_json, export_srt, export_txt, export_vtt
from framescript.timestamps import Segment, Transcript, WordTimestamp


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_transcript() -> Transcript:
    segs = [
        Segment(id=0, start=0.0, end=2.5, text="Hello world.",
                avg_logprob=-0.1, no_speech_prob=0.01, compression_ratio=1.1),
        Segment(id=1, start=3.0, end=6.5, text="This is a test of FrameScript.",
                avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.2),
    ]
    segs[0].words = [
        WordTimestamp("Hello", 0.1, 0.6, 0.97),
        WordTimestamp("world.", 0.7, 1.2, 0.95),
    ]
    segs[1].words = [
        WordTimestamp("This", 3.1, 3.3, 0.98),
        WordTimestamp("is", 3.4, 3.5, 0.99),
        WordTimestamp("a", 3.6, 3.7, 0.98),
        WordTimestamp("test", 3.8, 4.2, 0.97),
    ]
    return Transcript(
        source_file="/tmp/test_video.mp4",
        duration=10.0,
        language="en",
        language_probability=0.99,
        segments=segs,
    )


# ---------------------------------------------------------------------------
# JSON exporter
# ---------------------------------------------------------------------------

class TestExportJSON:
    def test_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_json(t, Path(tmpdir))
            assert path.exists()

    def test_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_json(t, Path(tmpdir))
            data = json.loads(path.read_text())
            assert "segments" in data
            assert "source_file" in data

    def test_includes_words_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_json(t, Path(tmpdir), include_words=True)
            data = json.loads(path.read_text())
            assert "words" in data["segments"][0]

    def test_excludes_words_when_requested(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_json(t, Path(tmpdir), include_words=False)
            data = json.loads(path.read_text())
            assert "words" not in data["segments"][0]

    def test_segment_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_json(t, Path(tmpdir))
            data = json.loads(path.read_text())
            seg = data["segments"][0]
            for field in ("id", "start", "end", "text", "avg_logprob", "confidence"):
                assert field in seg, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# TXT exporter
# ---------------------------------------------------------------------------

class TestExportTXT:
    def test_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_txt(t, Path(tmpdir))
            assert path.exists()

    def test_contains_transcript_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_txt(t, Path(tmpdir))
            content = path.read_text()
            assert "Hello world." in content
            assert "FrameScript" in content

    def test_contains_timestamps_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_txt(t, Path(tmpdir), show_timestamps=True)
            content = path.read_text()
            assert "→" in content

    def test_no_timestamps_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_txt(t, Path(tmpdir), show_timestamps=False)
            content = path.read_text()
            assert "→" not in content

    def test_has_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_txt(t, Path(tmpdir))
            content = path.read_text()
            assert "TRANSCRIPT" in content


# ---------------------------------------------------------------------------
# SRT exporter
# ---------------------------------------------------------------------------

class TestExportSRT:
    def test_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_srt(t, Path(tmpdir))
            assert path.exists()

    def test_srt_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_srt(t, Path(tmpdir))
            content = path.read_text()
            # First block should start with "1"
            lines = content.strip().splitlines()
            assert lines[0] == "1"
            # Second line should be a timestamp with " --> " and commas
            assert " --> " in lines[1]
            assert "," in lines[1]

    def test_segment_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_srt(t, Path(tmpdir))
            content = path.read_text()
            # Count numeric-only lines (block indices)
            indices = [ln for ln in content.splitlines() if ln.strip().isdigit()]
            assert len(indices) == 2

    def test_text_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_srt(t, Path(tmpdir))
            content = path.read_text()
            assert "Hello world." in content


# ---------------------------------------------------------------------------
# VTT exporter
# ---------------------------------------------------------------------------

class TestExportVTT:
    def test_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_vtt(t, Path(tmpdir))
            assert path.exists()

    def test_webvtt_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_vtt(t, Path(tmpdir))
            content = path.read_text()
            assert content.startswith("WEBVTT")

    def test_uses_dot_separator(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            path = export_vtt(t, Path(tmpdir))
            content = path.read_text()
            # Timestamps use '.' not ','
            for line in content.splitlines():
                if " --> " in line:
                    assert "," not in line
                    assert "." in line


# ---------------------------------------------------------------------------
# export_all
# ---------------------------------------------------------------------------

class TestExportAll:
    def test_all_files_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            t = make_transcript()
            paths = export_all(t, Path(tmpdir))
            assert set(paths.keys()) == {"json", "txt", "srt", "vtt"}
            for fmt, path in paths.items():
                assert path.exists(), f"{fmt} file not created"
