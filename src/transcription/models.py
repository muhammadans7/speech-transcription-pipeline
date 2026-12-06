"""Output schema: the contract that downstream consumers rely on.

Defined with Pydantic so the same models validate the CLI output, the HTTP
API responses and the generated OpenAPI documentation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Word(BaseModel):
    start: float
    end: float
    text: str
    probability: float = Field(ge=0, le=1)


class Segment(BaseModel):
    id: int = Field(description="Position of the segment in the transcript, from 0")
    start: float = Field(description="Start time in seconds from the beginning of the audio")
    end: float = Field(description="End time in seconds from the beginning of the audio")
    text: str
    confidence: float = Field(
        ge=0, le=1, description="exp(average token log-probability); low values flag likely errors"
    )
    no_speech_prob: float = Field(
        ge=0, le=1, description="Model's probability that the segment contains no speech"
    )
    words: list[Word] | None = Field(
        default=None, description="Per-word timing, when word timestamps are enabled"
    )


class TranscriptMeta(BaseModel):
    source_file: str
    source_container: str
    source_codec: str
    source_sample_rate: int
    source_channels: int
    model: str
    device: str
    compute_type: str
    chunks: int = Field(description="Number of pieces the audio was split into (1 for short files)")
    processing_time_s: float
    real_time_factor: float = Field(
        description="processing time / audio duration; below 1 means faster than real time"
    )


class Transcript(BaseModel):
    language: str
    language_probability: float
    duration: float = Field(description="Audio duration in seconds")
    text: str = Field(description="Full transcript, segments joined with spaces")
    segments: list[Segment]
    meta: TranscriptMeta
