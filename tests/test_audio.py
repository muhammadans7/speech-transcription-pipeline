"""Tests for input-format handling (src/transcription/audio.py)."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from audio_factory import make_audio, make_video_only, make_video_with_audio
from transcription.audio import (
    AudioNotFoundError,
    AudioTooLargeError,
    AudioTooLongError,
    EmptyAudioError,
    UnsupportedAudioError,
    prepared_audio,
    probe,
)
from transcription.config import Settings

CLIP_SECONDS = 3.0

# (file name, encoder, sample rate, channels, container format override)
FORMATS = [
    ("pcm_44k_stereo.wav", "pcm_s16le", 44_100, 2, None),
    ("phone_8k_mono.wav", "pcm_s16le", 8_000, 1, None),
    ("music.mp3", "libmp3lame", 44_100, 2, None),
    ("voice_memo.m4a", "aac", 48_000, 1, None),
    ("lossless.flac", "flac", 22_050, 1, None),
    ("voip.ogg", "libopus", 48_000, 2, None),
    ("apple.aiff", "pcm_s16be", 44_100, 2, None),
    ("legacy.mp3_inside_wav", "libmp3lame", 16_000, 1, "wav"),  # misleading extension
]


@pytest.fixture
def cfg() -> Settings:
    return Settings()


def assert_canonical_wav(path: Path, expected_seconds: float, tolerance: float = 0.15) -> None:
    with wave.open(str(path), "rb") as wav:
        assert wav.getframerate() == 16_000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        seconds = wav.getnframes() / wav.getframerate()
    assert abs(seconds - expected_seconds) <= tolerance, seconds


@pytest.mark.parametrize("name,codec,sr,ch,fmt", FORMATS, ids=[f[0] for f in FORMATS])
def test_every_format_normalizes_to_16k_mono_wav(tmp_path, cfg, name, codec, sr, ch, fmt):
    src = make_audio(tmp_path / name, codec, sr, ch, CLIP_SECONDS, container_format=fmt)

    info = probe(src)
    assert info.sample_rate == sr
    assert info.channels == ch

    with prepared_audio(src, cfg) as audio:
        assert audio.path.exists()
        assert abs(audio.duration_s - CLIP_SECONDS) <= 0.15
        assert_canonical_wav(audio.path, CLIP_SECONDS)
        temp_file = audio.path

    assert not temp_file.exists(), "temporary WAV must be cleaned up"


def test_audio_track_is_extracted_from_video(tmp_path, cfg):
    src = make_video_with_audio(tmp_path / "meeting_recording.mp4", seconds=2.0)
    with prepared_audio(src, cfg) as audio:
        assert_canonical_wav(audio.path, 2.0)


def test_video_without_audio_is_rejected(tmp_path, cfg):
    src = make_video_only(tmp_path / "silent_screen_capture.mp4")
    with pytest.raises(UnsupportedAudioError, match="no audio stream"):
        with prepared_audio(src, cfg):
            pass


def test_non_audio_file_is_rejected(tmp_path, cfg):
    fake = tmp_path / "not_really.mp3"
    fake.write_text("this is a text file pretending to be an mp3 " * 50)
    with pytest.raises(UnsupportedAudioError):
        with prepared_audio(fake, cfg):
            pass


def test_truncated_file_is_rejected_or_partially_decoded(tmp_path, cfg):
    """A download cut off mid-way should not crash the pipeline."""
    full = make_audio(tmp_path / "full.mp3", "libmp3lame", 44_100, 2, CLIP_SECONDS)
    cut = tmp_path / "cut.mp3"
    cut.write_bytes(full.read_bytes()[: full.stat().st_size // 2])
    try:
        with prepared_audio(cut, cfg) as audio:
            assert 0 < audio.duration_s < CLIP_SECONDS
    except UnsupportedAudioError:
        pass  # rejecting cleanly is also acceptable


def test_missing_file(cfg):
    with pytest.raises(AudioNotFoundError):
        with prepared_audio("does/not/exist.wav", cfg):
            pass


def test_empty_file(tmp_path, cfg):
    empty = tmp_path / "empty.wav"
    empty.touch()
    with pytest.raises(EmptyAudioError):
        with prepared_audio(empty, cfg):
            pass


def test_file_size_limit(tmp_path):
    src = make_audio(tmp_path / "big.wav", "pcm_s16le", 44_100, 2, CLIP_SECONDS)
    tiny_limit = Settings(max_file_mb=0)
    with pytest.raises(AudioTooLargeError):
        with prepared_audio(src, tiny_limit):
            pass


def test_duration_limit_from_header(tmp_path):
    src = make_audio(tmp_path / "long.flac", "flac", 16_000, 1, CLIP_SECONDS)
    with pytest.raises(AudioTooLongError):
        with prepared_audio(src, Settings(max_duration_s=1)):
            pass


def test_duration_limit_enforced_while_decoding(tmp_path):
    """Headers can lie or be missing: the limit is also enforced on decoded samples."""
    src = make_audio(tmp_path / "raw.mp3", "libmp3lame", 16_000, 1, CLIP_SECONDS)
    info = probe(src)
    from transcription.audio import normalize

    no_header_duration = type(info)(**{**info.__dict__, "duration_s": None})
    with pytest.raises(AudioTooLongError):
        normalize(no_header_duration, tmp_path / "out.wav", Settings(max_duration_s=1))
