"""Generate synthetic test clips in many formats using PyAV.

Generating clips at test time (instead of committing binary files) keeps the
repository small and makes the tests run on any machine with the Python
dependencies installed.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np


def sine(seconds: float, sample_rate: int, channels: int, freq: float = 440.0) -> np.ndarray:
    """Planar float32 sine wave, shape (channels, samples)."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    wave = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.tile(wave, (channels, 1))


def make_audio(
    path: Path,
    codec: str,
    sample_rate: int,
    channels: int,
    seconds: float,
    container_format: str | None = None,
) -> Path:
    layout = "mono" if channels == 1 else "stereo"
    samples = sine(seconds, sample_rate, channels)

    with av.open(str(path), "w", format=container_format) as out:
        stream = out.add_stream(codec, rate=sample_rate, layout=layout)
        stream.codec_context.open()  # fixes format and frame_size for this encoder
        frame_size = stream.codec_context.frame_size or 1024
        resampler = av.AudioResampler(
            format=stream.format.name, layout=layout, rate=sample_rate, frame_size=frame_size
        )

        src = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
        src.sample_rate = sample_rate
        for frame in [*resampler.resample(src), *resampler.resample(None)]:
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


def make_video_only(path: Path, seconds: float = 1.0) -> Path:
    """An MP4 with a video track and no audio track."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for _ in range(int(seconds * 25)):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            out.mux(stream.encode(frame.reformat(format="yuv420p")))
        out.mux(stream.encode(None))
    return path


def make_video_with_audio(path: Path, seconds: float = 2.0) -> Path:
    """An MP4 with both a video track and an AAC audio track."""
    sr = 44_100
    with av.open(str(path), "w") as out:
        v = out.add_stream("mpeg4", rate=25)
        v.width, v.height, v.pix_fmt = 64, 64, "yuv420p"
        a = out.add_stream("aac", rate=sr, layout="mono")
        a.codec_context.open()
        resampler = av.AudioResampler(
            format=a.format.name, layout="mono", rate=sr, frame_size=a.codec_context.frame_size
        )
        src = av.AudioFrame.from_ndarray(sine(seconds, sr, 1), format="fltp", layout="mono")
        src.sample_rate = sr
        for frame in [*resampler.resample(src), *resampler.resample(None)]:
            out.mux(a.encode(frame))
        out.mux(a.encode(None))
        for _ in range(int(seconds * 25)):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            out.mux(v.encode(frame.reformat(format="yuv420p")))
        out.mux(v.encode(None))
    return path
