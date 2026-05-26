"""
tests/test_timestamps.py — Unit tests for timestamp utilities.

Run with:
    python -m pytest tests/ -v
"""

from __future__ import annotations

import pytest
from framescript.timestamps import (
    Segment,
    Transcript,
    WordTimestamp,
    clamp_word_timestamps,
    seconds_to_srt_timestamp,
    seconds_to_vtt_timestamp,
    seconds_to_readable,
    sort_and_renumber,
    validate_timeline,
)


# ---------------------------------------------------------------------------
# Timestamp formatting
# ---------------------------------------------------------------------------

class TestSRTTimestamp:
    def test_zero(self):
        assert seconds_to_srt_timestamp(0.0) == "00:00:00,000"

    def test_one_hour(self):
        assert seconds_to_srt_timestamp(3600.0) == "01:00:00,000"

    def test_with_millis(self):
        assert seconds_to_srt_timestamp(61.5) == "00:01:01,500"

    def test_negative_clamped_to_zero(self):
        assert seconds_to_srt_timestamp(-1.0) == "00:00:00,000"

    def test_large_value(self):
        # 2h 30m 15.123s
        ts = seconds_to_srt_timestamp(2 * 3600 + 30 * 60 + 15.123)
        assert ts == "02:30:15,123"

    def test_millis_999_boundary(self):
        # 999 ms should not round up to 1000
        result = seconds_to_srt_timestamp(0.9994)
        assert ",999" in result or ",999" in result


class TestVTTTimestamp:
    def test_uses_dot_separator(self):
        ts = seconds_to_vtt_timestamp(61.5)
        assert "." in ts
        assert "," not in ts

    def test_matches_srt_except_separator(self):
        srt = seconds_to_srt_timestamp(90.25)
        vtt = seconds_to_vtt_timestamp(90.25)
        assert srt.replace(",", ".") == vtt


class TestReadableTimestamp:
    def test_no_hours(self):
        result = seconds_to_readable(90.5)
        assert result.startswith("01:")  # 01:30.500

    def test_with_hours(self):
        result = seconds_to_readable(3661.0)
        assert result.startswith("01:01:")


# ---------------------------------------------------------------------------
# WordTimestamp
# ---------------------------------------------------------------------------

class TestWordTimestamp:
    def test_to_dict_rounds(self):
        w = WordTimestamp(word="hello", start=1.0001, end=1.4999, probability=0.99999)
        d = w.to_dict()
        assert d["start"] == 1.0
        assert d["end"] == 1.5
        assert d["probability"] == 1.0

    def test_to_dict_keys(self):
        w = WordTimestamp(word="world", start=2.0, end=2.5, probability=0.9)
        d = w.to_dict()
        assert set(d.keys()) == {"word", "start", "end", "probability"}


# ---------------------------------------------------------------------------
# Segment
# ---------------------------------------------------------------------------

class TestSegment:
    def _make_segment(self, start=0.0, end=5.0, avg_logprob=-0.1):
        return Segment(
            id=0, start=start, end=end,
            text="Hello world.",
            avg_logprob=avg_logprob,
        )

    def test_duration(self):
        seg = self._make_segment(1.0, 4.5)
        assert abs(seg.duration - 3.5) < 1e-9

    def test_confidence_range(self):
        seg = self._make_segment(avg_logprob=-0.5)
        assert 0.0 < seg.confidence <= 1.0

    def test_to_dict_no_words(self):
        seg = self._make_segment()
        d = seg.to_dict(include_words=True)
        assert "words" not in d  # no words list set

    def test_to_dict_with_words(self):
        seg = self._make_segment()
        seg.words = [WordTimestamp("Hello", 0.0, 0.5, 0.9),
                     WordTimestamp("world", 0.6, 1.0, 0.8)]
        d = seg.to_dict(include_words=True)
        assert "words" in d
        assert len(d["words"]) == 2

    def test_to_dict_without_words(self):
        seg = self._make_segment()
        seg.words = [WordTimestamp("Hello", 0.0, 0.5, 0.9)]
        d = seg.to_dict(include_words=False)
        assert "words" not in d


# ---------------------------------------------------------------------------
# clamp_word_timestamps
# ---------------------------------------------------------------------------

class TestClampWordTimestamps:
    def test_words_within_bounds_unchanged(self):
        seg = Segment(id=0, start=1.0, end=5.0, text="ok")
        seg.words = [WordTimestamp("ok", 1.5, 2.5, 0.9)]
        result = clamp_word_timestamps(seg)
        assert result.words[0].start == 1.5
        assert result.words[0].end == 2.5

    def test_word_start_before_segment(self):
        seg = Segment(id=0, start=2.0, end=5.0, text="hi")
        seg.words = [WordTimestamp("hi", 1.0, 2.5, 0.9)]
        result = clamp_word_timestamps(seg)
        assert result.words[0].start == 2.0  # clamped

    def test_word_end_after_segment(self):
        seg = Segment(id=0, start=1.0, end=4.0, text="bye")
        seg.words = [WordTimestamp("bye", 3.5, 5.0, 0.9)]
        result = clamp_word_timestamps(seg)
        assert result.words[0].end == 4.0  # clamped


# ---------------------------------------------------------------------------
# sort_and_renumber
# ---------------------------------------------------------------------------

class TestSortAndRenumber:
    def test_renumbers_sequentially(self):
        segs = [
            Segment(id=99, start=5.0, end=7.0, text="b"),
            Segment(id=0, start=1.0, end=3.0, text="a"),
        ]
        result = sort_and_renumber(segs)
        assert result[0].start == 1.0
        assert result[0].id == 0
        assert result[1].start == 5.0
        assert result[1].id == 1


# ---------------------------------------------------------------------------
# validate_timeline
# ---------------------------------------------------------------------------

class TestValidateTimeline:
    def test_clean_timeline_no_warnings(self):
        segs = [
            Segment(id=0, start=0.0, end=2.0, text="a"),
            Segment(id=1, start=2.5, end=5.0, text="b"),
        ]
        assert validate_timeline(segs) == []

    def test_overlap_detected(self):
        segs = [
            Segment(id=0, start=0.0, end=3.0, text="a"),
            Segment(id=1, start=2.0, end=5.0, text="b"),
        ]
        warnings = validate_timeline(segs)
        assert any("overlap" in w.lower() for w in warnings)

    def test_negative_start_detected(self):
        segs = [Segment(id=0, start=-1.0, end=2.0, text="a")]
        warnings = validate_timeline(segs)
        assert any("negative" in w.lower() for w in warnings)

    def test_end_le_start_detected(self):
        segs = [Segment(id=0, start=3.0, end=2.0, text="a")]
        warnings = validate_timeline(segs)
        assert len(warnings) > 0


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------

class TestTranscript:
    def _make_transcript(self):
        segs = [
            Segment(id=0, start=0.0, end=2.0, text="Hello"),
            Segment(id=1, start=2.5, end=5.0, text="world"),
        ]
        segs[0].words = [WordTimestamp("Hello", 0.1, 0.9, 0.95)]
        return Transcript(
            source_file="test.mp4",
            duration=10.0,
            language="en",
            language_probability=0.99,
            segments=segs,
        )

    def test_full_text(self):
        t = self._make_transcript()
        assert t.full_text == "Hello world"

    def test_words_flattened(self):
        t = self._make_transcript()
        assert len(t.words) == 1  # only seg[0] has words

    def test_to_dict_keys(self):
        t = self._make_transcript()
        d = t.to_dict()
        for key in ("source_file", "duration", "language", "language_probability", "segments"):
            assert key in d

    def test_to_dict_segments_count(self):
        t = self._make_transcript()
        d = t.to_dict()
        assert len(d["segments"]) == 2
