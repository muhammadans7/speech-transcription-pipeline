"""Audio input handling: probe, validate and normalize any input format.

Design
------
Every input, whatever its container or codec (WAV, MP3, M4A/AAC, FLAC, OGG/Opus,
even the audio track of a video file), is converted to one canonical format:

    16 kHz, mono, 16-bit signed PCM WAV

Everything downstream (chunking, transcription) only ever sees that format,
so supporting a new input format requires no new code: if FFmpeg can decode
it, the pipeline accepts it.

Decoding uses PyAV, the Python binding to the FFmpeg libraries. Its wheels
ship with FFmpeg built in, so no system-wide ffmpeg install is required.

Validation happens in order of cost, so bad input fails as early and as
cheaply as possible:

    1. file exists and is non-empty           (stat, no I/O)
    2. file size under the limit              (stat, no I/O)
    3. container readable, has audio stream   (header read only)
    4. declared duration under the limit      (header read only)
    5. decoded duration under the limit       (enforced while decoding, because
                                               headers can be missing or wrong)

The normalized audio is streamed frame by frame to a WAV file on disk instead
of being held in memory, so memory use stays flat regardless of input length.
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .config import Settings, settings as default_settings

SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM


# --------------------------------------------------------------------------- #
# Errors: each carries an HTTP status so the API layer can map them directly. #
# --------------------------------------------------------------------------- #
class AudioError(Exception):
    """Base class for all input-audio problems."""

    http_status = 400


class AudioNotFoundError(AudioError):
    http_status = 404


class EmptyAudioError(AudioError):
    http_status = 400


class AudioTooLargeError(AudioError):
    http_status = 413


class AudioTooLongError(AudioError):
    http_status = 413


class UnsupportedAudioError(AudioError):
    """File is not decodable audio (corrupt, wrong type, or no audio stream)."""

    http_status = 415


# --------------------------------------------------------------------------- #
# Data types                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AudioInfo:
    """What the input file claims to be, read from its headers."""

    path: Path
    container: str
    codec: str
    sample_rate: int
    channels: int
    duration_s: float | None  # None when the container does not declare it
    size_bytes: int
    bit_rate: int | None


@dataclass(frozen=True)
class NormalizedAudio:
    """The canonical 16 kHz mono PCM WAV produced from the input."""

    path: Path
    sample_rate: int
    num_samples: int
    source: AudioInfo

    @property
    def duration_s(self) -> float:
        return self.num_samples / self.sample_rate


# --------------------------------------------------------------------------- #
# Steps                                                                       #
# --------------------------------------------------------------------------- #
def check_file(path: str | Path, cfg: Settings = default_settings) -> Path:
    """Cheap checks that need no decoding: existence, emptiness, size."""
    path = Path(path)
    if not path.is_file():
        raise AudioNotFoundError(f"File not found: {path}")
    size = path.stat().st_size
    if size == 0:
        raise EmptyAudioError(f"File is empty: {path.name}")
    max_bytes = cfg.max_file_mb * 1024 * 1024
    if size > max_bytes:
        raise AudioTooLargeError(
            f"File is {size / 1024 / 1024:.1f} MB; the limit is {cfg.max_file_mb} MB"
        )
    return path


def probe(path: str | Path) -> AudioInfo:
    """Read container headers and describe the first audio stream."""
    path = Path(path)
    try:
        container = av.open(str(path))
    except av.FFmpegError as exc:
        raise UnsupportedAudioError(
            f"Cannot read {path.name} as audio/video: {exc}"
        ) from exc

    with container:
        if not container.streams.audio:
            raise UnsupportedAudioError(f"{path.name} contains no audio stream")
        stream = container.streams.audio[0]

        duration_s: float | None = None
        if stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_s = container.duration / av.time_base

        return AudioInfo(
            path=path,
            container=container.format.name,
            codec=stream.codec_context.name,
            sample_rate=stream.codec_context.sample_rate or 0,
            channels=stream.codec_context.channels or 0,
            duration_s=duration_s,
            size_bytes=path.stat().st_size,
            bit_rate=container.bit_rate or None,
        )


def validate(info: AudioInfo, cfg: Settings = default_settings) -> None:
    """Reject input whose declared duration is already over the limit."""
    if info.duration_s is not None and info.duration_s > cfg.max_duration_s:
        raise AudioTooLongError(
            f"Audio is {info.duration_s / 60:.1f} min; "
            f"the limit is {cfg.max_duration_s / 60:.0f} min"
        )


def normalize(
    info: AudioInfo, out_path: str | Path, cfg: Settings = default_settings
) -> NormalizedAudio:
    """Decode the first audio stream and write it as 16 kHz mono 16-bit WAV.

    Streams frame by frame: memory use does not grow with input length.
    The duration limit is enforced on the decoded samples, because container
    headers can be absent or wrong.
    """
    out_path = Path(out_path)
    max_samples = cfg.max_duration_s * cfg.sample_rate
    resampler = av.AudioResampler(
        format="s16", layout="mono" if cfg.channels == 1 else "stereo", rate=cfg.sample_rate
    )
    written = 0

    def write(frames: list[av.AudioFrame], wav: wave.Wave_write) -> None:
        nonlocal written
        for frame in frames:
            wav.writeframes(frame.to_ndarray().tobytes())
            written += frame.samples
            if written > max_samples:
                raise AudioTooLongError(
                    f"Decoded audio exceeds the {cfg.max_duration_s / 60:.0f} min limit"
                )

    try:
        with av.open(str(info.path)) as container, wave.open(str(out_path), "wb") as wav:
            wav.setnchannels(cfg.channels)
            wav.setsampwidth(SAMPLE_WIDTH_BYTES)
            wav.setframerate(cfg.sample_rate)

            stream = container.streams.audio[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                write(resampler.resample(frame), wav)
            write(resampler.resample(None), wav)  # flush resampler buffer
    except av.FFmpegError as exc:
        raise UnsupportedAudioError(f"Failed to decode {info.path.name}: {exc}") from exc

    if written == 0:
        raise EmptyAudioError(f"{info.path.name} decoded to zero audio samples")

    return NormalizedAudio(
        path=out_path, sample_rate=cfg.sample_rate, num_samples=written, source=info
    )


def read_wav(path: str | Path, start_s: float = 0.0, end_s: float | None = None) -> np.ndarray:
    """Read (a window of) a normalized mono 16-bit WAV as float32 in [-1, 1].

    Only the requested window is read from disk, which lets long files be
    processed chunk by chunk without loading the whole recording.
    """
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != SAMPLE_WIDTH_BYTES:
            raise ValueError("read_wav expects the normalized mono 16-bit WAV")
        rate, total = wav.getframerate(), wav.getnframes()
        first = min(max(int(round(start_s * rate)), 0), total)
        last = total if end_s is None else min(int(round(end_s * rate)), total)
        wav.setpos(first)
        raw = wav.readframes(max(last - first, 0))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def prepared_audio(
    path: str | Path, cfg: Settings = default_settings
) -> Iterator[NormalizedAudio]:
    """Run all checks and normalization; clean up the temporary WAV afterwards.

    Usage:
        with prepared_audio("talk.mp3") as audio:
            transcribe(audio.path)
    """
    src = check_file(path, cfg)
    info = probe(src)
    validate(info, cfg)

    workdir = Path(tempfile.mkdtemp(prefix="stt_"))
    try:
        yield normalize(info, workdir / "normalized.wav", cfg)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
