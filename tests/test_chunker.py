"""Tests for long-audio chunking and merging (src/transcription/chunker.py)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from audio_factory import make_audio
from transcription.audio import prepared_audio, read_wav
from transcription.chunker import (
    Chunk,
    _quietest_point,
    plan_chunks,
    remove_boundary_duplicates,
    shift_and_select,
    silence_finder,
)
from transcription.config import Settings
from transcription.engine import EngineResult, EngineSegment, EngineWord
from transcription.pipeline import transcribe_file

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
CFG = Settings(chunk_target_s=600, chunk_search_s=30, chunk_overlap_s=2.0)


def seg(start, end, text, logprob=-0.2):
    return EngineSegment(start, end, text, logprob, 0.01)


# ------------------------------------------------------------------ planning
def test_short_audio_is_one_chunk():
    chunks = plan_chunks(125.0, lambda lo, hi: pytest.fail("no cut needed"), CFG)
    assert chunks == [Chunk(0, 0.0, 125.0, 0.0, 125.0, last=True)]


def test_remainder_up_to_target_plus_search_is_not_split():
    assert len(plan_chunks(629.0, lambda lo, hi: hi, CFG)) == 1
    assert len(plan_chunks(631.0, lambda lo, hi: hi, CFG)) == 2


def test_long_audio_chunks_cover_file_without_gaps():
    duration = 3 * 60 * 60 + 17.5  # 3 h 17.5 s
    chunks = plan_chunks(duration, lambda lo, hi: hi - 5, CFG)

    assert chunks[0].core_start == 0 and chunks[-1].core_end == duration
    for a, b in zip(chunks, chunks[1:]):
        assert a.core_end == b.core_start, "core ranges must tile the file exactly"
        assert a.end == pytest.approx(a.core_end + 2.0)
        assert b.start == pytest.approx(b.core_start - 2.0)
    assert all(c.duration <= 600 + 30 + 4 for c in chunks), "memory per chunk stays bounded"
    assert [c.last for c in chunks] == [False] * (len(chunks) - 1) + [True]


def test_cut_finder_result_is_clamped_to_search_window():
    chunks = plan_chunks(2000.0, lambda lo, hi: 99999.0, CFG)
    assert chunks[0].core_end == 600.0  # clamped to hi
    chunks = plan_chunks(2000.0, lambda lo, hi: -5.0, CFG)
    assert chunks[0].core_end == 570.0  # clamped to lo


# --------------------------------------------------------------- cut finding
def test_quietest_point_finds_the_gap():
    sr = 16_000
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr * 2) / sr).astype(np.float32)
    window = np.concatenate([tone, np.zeros(sr // 2, np.float32), tone])  # gap at 2.0-2.5 s
    assert 2.0 <= _quietest_point(window, sr) <= 2.5


@pytest.mark.slow
def test_silence_finder_cuts_inside_a_pause_in_real_speech():
    path = SAMPLES / "meeting_en.aiff"
    if not path.exists():
        pytest.skip("run python scripts/make_samples.py")
    with prepared_audio(path, Settings()) as audio:
        find_cut = silence_finder(audio.path)
        for lo, hi in [(2.0, 6.0), (6.0, 10.0), (10.0, 14.0), (14.0, 18.0)]:
            cut = find_cut(lo, hi)
            assert lo <= cut <= hi
            around = read_wav(audio.path, cut - 0.1, cut + 0.1)
            assert np.sqrt(np.mean(around**2)) < 0.01, f"cut at {cut:.2f}s is not in a pause"


# ------------------------------------------------------------------- merging
def test_shift_and_select_moves_timestamps_and_keeps_owned_segments():
    chunk = Chunk(index=1, core_start=600.0, core_end=1200.0, start=598.0, end=1202.0)
    out = shift_and_select(
        chunk,
        [
            seg(0.0, 1.5, "tail of previous chunk"),  # 598.0-599.5, mid 598.75: not owned
            seg(1.0, 4.0, "straddles the cut"),  # 599.0-602.0, mid 600.5: owned
            seg(300.0, 305.0, "middle"),  # owned
            seg(601.0, 603.5, "head of next chunk"),  # 1199-1201.5, mid 1200.25: not owned
        ],
    )
    assert [s.text for s in out] == ["straddles the cut", "middle"]
    assert out[0].start == 599.0 and out[1].start == 898.0


def test_words_picked_up_from_the_overlap_are_trimmed():
    """Real case: chunk 2 (core 7.632-12.448, decoded 6.632-13.448) heard the end of
    the previous sentence and the start of the next one inside its overlap."""
    chunk = Chunk(index=1, core_start=7.632, core_end=12.448, start=6.632, end=13.448)
    words = [  # chunk-relative times
        EngineWord(0.6, 1.3, " Friday.", 0.9),  # 7.23-7.93, mid 7.58 < 7.632: previous chunk's
        EngineWord(1.7, 1.9, " The", 0.9),
        EngineWord(1.9, 2.2, " team", 0.9),
        EngineWord(2.2, 2.5, " fixed", 0.9),
        EngineWord(5.6, 5.8, " 30%.", 0.9),
        EngineWord(6.0, 6.6, " Second.", 0.9),  # 12.63-13.23: next chunk's
    ]
    raw = EngineSegment(0.0, 6.7, " Friday. The team fixed 30%. Second.", -0.2, 0.0, tuple(words))

    [out] = shift_and_select(chunk, [raw])

    assert out.text == "The team fixed 30%."
    assert out.start == pytest.approx(8.332) and out.end == pytest.approx(12.432)
    assert [w.text for w in out.words] == [" The", " team", " fixed", " 30%."]


def test_first_and_last_chunk_keep_edge_segments():
    first = Chunk(0, 0.0, 600.0, 0.0, 602.0)
    last = Chunk(1, 600.0, 700.0, 598.0, 700.0, last=True)
    assert shift_and_select(first, [seg(-0.4, 0.2, "drift before zero")])
    assert shift_and_select(last, [seg(101.0, 103.0, "drift past the end")])


def test_boundary_duplicate_is_removed_keeping_more_confident_copy():
    merged = remove_boundary_duplicates(
        [
            seg(595.0, 600.4, "the release is on track for Friday", logprob=-0.6),
            seg(599.9, 600.6, "release is on track for Friday", logprob=-0.1),
            seg(601.0, 604.0, "next topic"),
        ]
    )
    assert [s.text for s in merged] == ["release is on track for Friday", "next topic"]


def test_implausibly_short_repeat_is_removed():
    """Real case from the 36 min benchmark: "month." emitted twice at a decoder window seam."""
    merged = remove_boundary_duplicates(
        [
            seg(718.95, 722.79, "The main risk is that the team is short of people this"),
            seg(722.79, 723.15, "month.", logprob=-0.125),
            seg(723.15, 723.21, "month.", logprob=-0.117),  # 60 ms: not real speech
            seg(723.69, 727.83, "David will travel to Dublin on Friday."),
        ]
    )
    assert [s.text for s in merged].count("month.") == 1
    assert len(merged) == 3


def test_repeated_phrase_that_does_not_overlap_in_time_is_kept():
    merged = remove_boundary_duplicates([seg(10, 11, "Thank you."), seg(11.5, 12.5, "Thank you.")])
    assert len(merged) == 2


# --------------------------------------------------------------- integration
class ChunkEchoEngine:
    """Fake engine: one segment covering whatever audio it is given."""

    name = "echo"

    def __init__(self):
        self.calls: list[float] = []

    def transcribe(self, audio, language=None):
        seconds = len(audio) / 16_000
        self.calls.append(seconds)
        return EngineResult("en", 0.9, [seg(0.0, seconds, f"part {len(self.calls)}")])


def test_pipeline_processes_long_file_chunk_by_chunk(tmp_path):
    src = make_audio(tmp_path / "long.flac", "flac", 16_000, 1, 25.0)
    cfg = Settings(chunk_target_s=8, chunk_search_s=2, chunk_overlap_s=0.5)
    engine, progress = ChunkEchoEngine(), []

    t = transcribe_file(src, cfg, engine=engine, on_progress=lambda *p: progress.append(p))

    n = t.meta.chunks
    assert n >= 3 and len(engine.calls) == n
    assert max(engine.calls) <= 8 + 2 * 0.5 + 0.01, "engine never sees more than one chunk"
    assert [p[:2] for p in progress] == [(i, n) for i in range(1, n + 1)]
    assert progress[-1][2] == pytest.approx(t.duration)
    assert [s.text for s in t.segments] == [f"part {i}" for i in range(1, n + 1)]
    assert all(a.start <= b.start for a, b in zip(t.segments, t.segments[1:]))
