"""Tests for transcript cleanup (src/transcription/postprocess.py)."""

from __future__ import annotations

import pytest

from transcription.models import Segment, Transcript, TranscriptMeta
from transcription.postprocess import clean_text, is_hallucination, postprocess


def seg(i, text, confidence=0.9, no_speech=0.01, start=None):
    start = float(i * 2) if start is None else start
    return Segment(
        id=i, start=start, end=start + 1.5, text=text, confidence=confidence, no_speech_prob=no_speech
    )


def transcript(segments):
    meta = TranscriptMeta(
        source_file="x.wav", source_container="wav", source_codec="pcm_s16le",
        source_sample_rate=16000, source_channels=1, model="fake", device="cpu",
        compute_type="int8", chunks=1, processing_time_s=1.0, real_time_factor=0.1,
    )
    return Transcript(
        language="en", language_probability=0.99, duration=60.0,
        text=" ".join(s.text for s in segments), segments=segments, meta=meta,
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  Hello   world  ", "Hello world"),
        ("Wait , what ?", "Wait, what?"),
        ("It grew by 30 %.", "It grew by 30%."),
        ("Revenue was 1,000,000 dollars,roughly.", "Revenue was 1,000,000 dollars, roughly."),
        ("the the the the the report is ready", "the report is ready"),
        ("I mean, I mean, I mean, I mean, I mean it.", "I mean it."),
        ("no, no, no, that is wrong", "no, no, no, that is wrong"),  # natural repetition kept
        ("Thank you. Thank you.", "Thank you. Thank you."),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_stock_phrase_dropped_only_when_model_is_unsure():
    assert is_hallucination(seg(0, "Thank you for watching!", no_speech=0.8))
    assert is_hallucination(seg(0, "Thanks for watching.", confidence=0.3))
    assert not is_hallucination(seg(0, "Thank you for watching!", confidence=0.95, no_speech=0.02))
    assert not is_hallucination(seg(0, "The release is on Friday.", confidence=0.2, no_speech=0.9))


def test_postprocess_cleans_drops_and_renumbers():
    t = postprocess(
        transcript(
            [
                seg(0, "Good  morning ,everyone."),
                seg(1, "Thank you for watching.", no_speech=0.9),  # hallucination on silence
                seg(2, "   "),
                seg(3, "The meeting starts now."),
            ]
        )
    )
    assert [s.text for s in t.segments] == ["Good morning, everyone.", "The meeting starts now."]
    assert [s.id for s in t.segments] == [0, 1]
    assert [s.start for s in t.segments] == [0.0, 6.0], "timestamps are untouched"
    assert t.text == "Good morning, everyone. The meeting starts now."
