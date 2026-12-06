"""Tests for output formats (src/transcription/exporters.py)."""

from __future__ import annotations

import json
import re

import pytest

from test_postprocess import transcript
from transcription.exporters import (
    MAX_CUE_CHARS,
    MAX_CUE_SECONDS,
    MAX_LINE_CHARS,
    cues,
    export,
    timestamp,
    to_json,
    to_srt,
    to_txt,
    to_vtt,
)
from transcription.models import Segment, Word


def segment(i, start, end, text, words=None):
    return Segment(
        id=i, start=start, end=end, text=text, confidence=0.9, no_speech_prob=0.01, words=words
    )


def words_for(text: str, start: float, seconds_per_word: float = 0.4) -> list[Word]:
    out = []
    for k, token in enumerate(text.split()):
        t0 = start + k * seconds_per_word
        out.append(Word(start=t0, end=t0 + seconds_per_word * 0.9, text=" " + token, probability=0.9))
    return out


LONG = (
    "First, the mobile release is on track for Friday, and the team fixed the login bug, "
    "improved the loading time, and updated the onboarding guide for new customers in Berlin."
)


@pytest.mark.parametrize(
    "seconds,srt,vtt",
    [
        (0, "00:00:00,000", "00:00:00.000"),
        (3.2567, "00:00:03,257", "00:00:03.257"),
        (3725.5, "01:02:05,500", "01:02:05.500"),
        (59.9996, "00:01:00,000", "00:01:00.000"),  # rounding carries into minutes
    ],
)
def test_timestamp_formats(seconds, srt, vtt):
    assert timestamp(seconds) == srt
    assert timestamp(seconds, ".") == vtt


def test_srt_structure():
    t = transcript([segment(0, 0.0, 2.5, "Hello there."), segment(1, 3.0, 5.0, "Second line.")])
    assert to_srt(t) == (
        "1\n00:00:00,000 --> 00:00:02,500\nHello there.\n\n"
        "2\n00:00:03,000 --> 00:00:05,000\nSecond line.\n"
    )


def test_vtt_structure():
    t = transcript([segment(0, 0.0, 2.5, "Hello there.")])
    assert to_vtt(t) == "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nHello there.\n"


def test_long_segment_is_split_into_subtitle_sized_cues():
    t = transcript([segment(0, 10.0, 21.0, LONG, words=words_for(LONG, 10.0))])
    result = cues(t)

    assert len(result) > 1
    assert " ".join(c.text for c in result) == LONG, "no words lost or duplicated"
    for c in result:
        assert len(c.text) <= MAX_CUE_CHARS
        assert c.end - c.start <= MAX_CUE_SECONDS
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))
    assert sum(c.text.endswith((",", ".")) for c in result) >= len(result) - 1, \
        "breaks should prefer punctuation"

    for block in to_srt(t).strip().split("\n\n"):
        text_lines = block.split("\n")[2:]
        assert 1 <= len(text_lines) <= 2
        assert all(len(line) <= MAX_LINE_CHARS for line in text_lines)


def test_long_segment_without_words_stays_one_cue():
    t = transcript([segment(0, 0.0, 12.0, LONG)])
    assert len(cues(t)) == 1
    assert re.sub(r"\s+", " ", to_srt(t).split("\n", 2)[2]).strip() == LONG


def test_txt_plain_and_with_timestamps():
    t = transcript([segment(0, 0.0, 2.0, "Hi."), segment(1, 65.4, 67.0, "Bye.")])
    assert to_txt(t) == "Hi. Bye.\n"
    assert to_txt(t, timestamps=True) == "[00:00:00] Hi.\n[00:01:05] Bye.\n"


def test_json_round_trip_and_word_toggle():
    t = transcript([segment(0, 0.0, 2.0, "Hi there.", words=words_for("Hi there.", 0.0))])
    full = json.loads(to_json(t))
    assert full["segments"][0]["words"][1]["text"] == " there."
    slim = json.loads(to_json(t, include_words=False))
    assert "words" not in slim["segments"][0]
    assert slim["segments"][0]["text"] == "Hi there."


def test_unknown_format():
    with pytest.raises(ValueError, match="choose from json, srt, vtt, txt"):
        export(transcript([]), "docx")
