"""End-to-end tests with the real Whisper model on speech samples.

Slow (loads the model). Skip with:  pytest -m "not slow"
Needs the samples from scripts/make_samples.py (macOS) in samples/.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from transcription.config import Settings
from transcription.metrics import word_error_rate
from transcription.pipeline import transcribe_file

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
pytestmark = pytest.mark.slow


def sample(name: str) -> Path:
    path = SAMPLES / name
    if not path.exists():
        pytest.skip(f"{name} missing: run python scripts/make_samples.py")
    return path


@pytest.mark.parametrize(
    "audio_file", ["meeting_en.mp3", "meeting_en.m4a", "support_call_en.aiff"]
)
def test_transcript_matches_reference(audio_file):
    path = sample(audio_file)
    reference = (SAMPLES / f"{path.stem}.txt").read_text()

    t = transcribe_file(path, Settings())

    assert t.language == "en"
    wer = word_error_rate(reference, t.text)
    assert wer < 0.15, f"WER {wer:.1%}\nref: {reference}\nhyp: {t.text}"


def test_forced_chunking_gives_same_transcript_without_duplicates():
    """Cut a 24 s clip into ~8 s chunks: cuts land in real pauses between sentences,
    and the merged transcript must still match the reference with nothing repeated."""
    path = sample("meeting_en.mp3")
    reference = (SAMPLES / "meeting_en.txt").read_text()
    cfg = Settings(chunk_target_s=8, chunk_search_s=4, chunk_overlap_s=1.0)

    t = transcribe_file(path, cfg)

    assert t.meta.chunks >= 3
    assert word_error_rate(reference, t.text) < 0.15, t.text
    texts = [s.text for s in t.segments]
    assert len(texts) == len(set(texts)), f"duplicate segments: {texts}"
    assert all(a.end <= b.start + 0.5 for a, b in zip(t.segments, t.segments[1:]))


def test_segments_have_valid_ordered_timestamps():
    t = transcribe_file(sample("meeting_en.mp3"), Settings())

    assert len(t.segments) >= 3, "six sentences separated by pauses should give several segments"
    for seg in t.segments:
        assert 0 <= seg.start < seg.end <= t.duration
        assert 0 < seg.confidence <= 1
    for a, b in zip(t.segments, t.segments[1:]):
        assert a.start <= b.start, "segments must be in time order"
    assert t.segments[-1].end > t.duration * 0.8, "timestamps should cover the whole clip"
