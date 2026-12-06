"""End-to-end pipeline: audio file in, timestamped transcript out.

    file ─► check & probe ─► normalize (16 kHz mono WAV) ─► plan chunks at silences
         ─► engine per chunk ─► shift timestamps + de-duplicate ─► clean up ─► Transcript
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

from .audio import prepared_audio, read_wav
from .chunker import plan_chunks, remove_boundary_duplicates, shift_and_select, silence_finder
from .config import Settings, settings as default_settings
from .engine import EngineSegment, SpeechEngine, get_engine
from .models import Segment, Transcript, TranscriptMeta, Word
from .postprocess import postprocess

log = logging.getLogger(__name__)


def to_segments(raw: list[EngineSegment], duration_s: float) -> list[Segment]:
    """Convert engine output to the public schema.

    - drops segments with no text
    - clamps timestamps into [0, duration] (models can overshoot at the end)
    - turns avg log-probability into a 0..1 confidence score
    """
    segments: list[Segment] = []
    for s in raw:
        text = s.text.strip()
        if not text:
            continue
        start = min(max(s.start, 0.0), duration_s)
        end = min(max(s.end, start), duration_s)
        words = [
            Word(
                start=round(min(max(w.start, 0.0), duration_s), 3),
                end=round(min(max(w.end, w.start, 0.0), duration_s), 3),
                text=w.text,
                probability=round(min(max(w.probability, 0.0), 1.0), 3),
            )
            for w in s.words
        ] or None
        segments.append(
            Segment(
                id=len(segments),
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                confidence=round(min(1.0, math.exp(s.avg_logprob)), 3),
                no_speech_prob=round(s.no_speech_prob, 3),
                words=words,
            )
        )
    return segments


ProgressCallback = Callable[[int, int, float], None]  # (chunks done, total chunks, seconds done)


def transcribe_file(
    path: str | Path,
    cfg: Settings = default_settings,
    engine: SpeechEngine | None = None,
    on_progress: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe one audio/video file and return segments with timestamps.

    Short files are a single chunk. Long files are split at silences and
    processed one chunk at a time (see chunker.py), so memory stays flat.
    """
    engine = engine or get_engine(cfg)
    started = time.perf_counter()

    with prepared_audio(path, cfg) as audio:
        duration = audio.duration_s
        source = audio.source
        chunks = plan_chunks(duration, silence_finder(audio.path, cfg.sample_rate), cfg)
        log.info("%s: %.1fs audio in %d chunk(s)", source.path.name, duration, len(chunks))

        language = cfg.language
        language_probability = 1.0
        raw: list[EngineSegment] = []
        for chunk in chunks:
            samples = read_wav(audio.path, chunk.start, chunk.end)
            result = engine.transcribe(samples, language=language)
            if language is None:
                # Detect once, on the first chunk, then keep it fixed so a long
                # recording cannot flip language on a noisy or quiet chunk.
                language, language_probability = result.language, result.language_probability
            raw.extend(shift_and_select(chunk, result.segments))
            if on_progress:
                on_progress(chunk.index + 1, len(chunks), chunk.core_end)

    raw.sort(key=lambda s: s.start)
    segments = to_segments(remove_boundary_duplicates(raw), duration)
    elapsed = time.perf_counter() - started
    log.info("Transcribed %s (%.1fs audio) in %.1fs", source.path.name, duration, elapsed)

    transcript = Transcript(
        language=language or "unknown",
        language_probability=round(language_probability, 3),
        duration=round(duration, 3),
        text=" ".join(s.text for s in segments),
        segments=segments,
        meta=TranscriptMeta(
            source_file=source.path.name,
            source_container=source.container,
            source_codec=source.codec,
            source_sample_rate=source.sample_rate,
            source_channels=source.channels,
            model=engine.name,
            device=cfg.device,
            compute_type=cfg.compute_type,
            chunks=len(chunks),
            processing_time_s=round(elapsed, 2),
            real_time_factor=round(elapsed / duration, 3) if duration else 0.0,
        ),
    )
    return postprocess(transcript)
