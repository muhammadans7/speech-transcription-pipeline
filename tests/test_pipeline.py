"""Pipeline tests with a fake engine: fast, no model download needed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from audio_factory import make_audio
from transcription.audio import prepared_audio, read_wav
from transcription.config import Settings
from transcription.engine import EngineResult, EngineSegment
from transcription.pipeline import to_segments, transcribe_file


class FakeEngine:
    name = "fake"

    def __init__(self, segments: list[EngineSegment]):
        self.segments = segments
        self.received: np.ndarray | None = None

    def transcribe(self, audio, language=None):
        self.received = audio
        return EngineResult("en", 0.99, self.segments)


def test_pipeline_feeds_engine_16k_float_audio(tmp_path):
    src = make_audio(tmp_path / "in.mp3", "libmp3lame", 44_100, 2, 2.0)
    engine = FakeEngine([EngineSegment(0.0, 1.0, " hello", -0.1, 0.01)])

    transcript = transcribe_file(src, Settings(), engine=engine)

    assert engine.received.dtype == np.float32
    assert abs(len(engine.received) / 16_000 - 2.0) < 0.15
    assert np.abs(engine.received).max() <= 1.0
    assert transcript.text == "hello"
    assert transcript.meta.source_codec.startswith("mp3")
    assert transcript.meta.source_sample_rate == 44_100
    assert transcript.meta.model == "fake"


def test_to_segments_cleans_engine_output():
    raw = [
        EngineSegment(-0.2, 1.5, "  First sentence. ", math.log(0.9), 0.02),
        EngineSegment(1.6, 2.0, "   ", -0.5, 0.9),  # empty: dropped
        EngineSegment(2.1, 9.9, "Runs past the end.", 0.0, 0.0),  # end clamped
    ]
    segs = to_segments(raw, duration_s=5.0)

    assert [s.id for s in segs] == [0, 1]
    assert segs[0].start == 0.0  # negative start clamped
    assert segs[0].text == "First sentence."
    assert segs[0].confidence == pytest.approx(0.9, abs=1e-3)
    assert segs[1].end == 5.0
    assert segs[1].confidence == 1.0


def test_read_wav_returns_requested_window(tmp_path):
    src = make_audio(tmp_path / "in.wav", "pcm_s16le", 16_000, 1, 3.0)
    with prepared_audio(src, Settings()) as audio:
        full = read_wav(audio.path)
        window = read_wav(audio.path, 1.0, 2.5)
        past_end = read_wav(audio.path, 10.0, 12.0)

    assert len(full) == 48_000
    assert len(window) == 24_000
    np.testing.assert_array_equal(window, full[16_000:40_000])
    assert len(past_end) == 0
