"""Speech-to-text engines.

The pipeline depends only on the small `SpeechEngine` protocol below, not on
faster-whisper directly. Swapping in another engine (a cloud API, whisper.cpp,
a fine-tuned model) or a fake engine for tests means writing one class with a
`transcribe` method; nothing else changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineWord:
    start: float
    end: float
    text: str  # includes its leading space and attached punctuation, e.g. " Friday."
    probability: float


@dataclass(frozen=True)
class EngineSegment:
    start: float  # seconds, relative to the start of the audio passed in
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    words: tuple[EngineWord, ...] = ()


@dataclass(frozen=True)
class EngineResult:
    language: str
    language_probability: float
    segments: list[EngineSegment]


class SpeechEngine(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> EngineResult:
        """Transcribe 16 kHz mono float32 audio."""
        ...


class FasterWhisperEngine:
    """Whisper via CTranslate2: same accuracy as OpenAI's Whisper, faster, less memory."""

    def __init__(self, cfg: Settings = default_settings) -> None:
        self.cfg = cfg
        self.name = f"faster-whisper/{cfg.model_size}"

    @property
    def model(self):
        return _load_model(self.cfg.model_size, self.cfg.device, self.cfg.compute_type)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> EngineResult:
        segments, info = self.model.transcribe(
            audio,
            language=language,
            beam_size=self.cfg.beam_size,
            vad_filter=self.cfg.vad_filter,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=self.cfg.condition_on_previous_text,
            word_timestamps=self.cfg.word_timestamps,
        )
        # `segments` is a lazy generator: decoding happens while iterating.
        return EngineResult(
            language=info.language,
            language_probability=info.language_probability,
            segments=[
                EngineSegment(
                    s.start,
                    s.end,
                    s.text,
                    s.avg_logprob,
                    s.no_speech_prob,
                    tuple(EngineWord(w.start, w.end, w.word, w.probability) for w in s.words or ()),
                )
                for s in segments
            ],
        )


@lru_cache(maxsize=2)
def _load_model(model_size: str, device: str, compute_type: str):
    """Load model weights once per process and share them; loading takes seconds."""
    # Imported lazily so that importing the package (for --help, or for tests with
    # a fake engine) does not pay the cost of loading CTranslate2.
    from faster_whisper import WhisperModel

    log.info("Loading faster-whisper/%s (%s, %s)", model_size, device, compute_type)
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def get_engine(cfg: Settings = default_settings) -> FasterWhisperEngine:
    """Engines are cheap; the model weights behind them are cached in _load_model."""
    return FasterWhisperEngine(cfg)
