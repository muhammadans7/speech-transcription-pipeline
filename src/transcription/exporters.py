"""Export a Transcript to the formats downstream tools expect.

    json  full structured result (segments, optional words, metadata)
    srt   SubRip subtitles: video players, editing tools
    vtt   WebVTT subtitles: HTML5 <track>, web players
    txt   plain text, optionally with [hh:mm:ss] timestamps per segment

Subtitle cues follow common broadcast guidelines: at most 2 lines of 42
characters and at most ~7 seconds on screen. Whisper segments are often
longer, so long segments are split at word boundaries using word timestamps,
preferring breaks after punctuation.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass

from .models import Transcript, Word

MAX_LINE_CHARS = 42
MAX_LINES = 2
MAX_CUE_CHARS = MAX_LINE_CHARS * MAX_LINES
MAX_CUE_SECONDS = 7.0


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def timestamp(seconds: float, decimal: str = ",") -> str:
    """Seconds -> HH:MM:SS,mmm (SRT) or HH:MM:SS.mmm (VTT)."""
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{decimal}{ms:03d}"


def _split_words(words: list[Word]) -> list[list[Word]]:
    """Greedy split into groups that fit the cue limits, preferring punctuation breaks."""
    groups: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        candidate = current + [word]
        text = "".join(w.text for w in candidate).strip()
        too_long = len(text) > MAX_CUE_CHARS or candidate[-1].end - candidate[0].start > MAX_CUE_SECONDS
        if current and too_long:
            # Break after the last punctuation mark in the second half of the group,
            # if any; otherwise break before the new word. Restricting to the second
            # half avoids a tiny cue followed by an oversized remainder.
            half = len(current) // 2
            cut = max(
                (i + 1 for i, w in enumerate(current[:-1]) if i + 1 >= half and w.text.rstrip()[-1:] in ",.;:!?"),
                default=len(current),
            )
            groups.append(current[:cut])
            current = current[cut:] + [word]
        else:
            current = candidate
    if current:
        groups.append(current)
    return groups


def cues(transcript: Transcript) -> list[Cue]:
    out: list[Cue] = []
    for seg in transcript.segments:
        fits = len(seg.text) <= MAX_CUE_CHARS and seg.end - seg.start <= MAX_CUE_SECONDS
        if fits or not seg.words:
            out.append(Cue(seg.start, seg.end, seg.text))
            continue
        for group in _split_words(seg.words):
            out.append(Cue(group[0].start, group[-1].end, "".join(w.text for w in group).strip()))
    return out


def _wrap(text: str) -> str:
    lines = textwrap.wrap(text, MAX_LINE_CHARS)
    if len(lines) > MAX_LINES:  # segment without word timings: keep all text, rebalance
        lines = textwrap.wrap(text, max(MAX_LINE_CHARS, -(-len(text) // MAX_LINES)))
    return "\n".join(lines)


def to_srt(transcript: Transcript) -> str:
    blocks = [
        f"{i}\n{timestamp(c.start)} --> {timestamp(c.end)}\n{_wrap(c.text)}\n"
        for i, c in enumerate(cues(transcript), 1)
    ]
    return "\n".join(blocks)


def to_vtt(transcript: Transcript) -> str:
    blocks = [
        f"{timestamp(c.start, '.')} --> {timestamp(c.end, '.')}\n{_wrap(c.text)}\n"
        for c in cues(transcript)
    ]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_txt(transcript: Transcript, timestamps: bool = False) -> str:
    if not timestamps:
        return transcript.text + "\n"
    return "".join(
        f"[{timestamp(s.start)[:8]}] {s.text}\n" for s in transcript.segments
    )


def to_json(transcript: Transcript, include_words: bool = True) -> str:
    exclude = {"segments": {"__all__": {"words"}}} if not include_words else None
    return transcript.model_dump_json(indent=2, exclude=exclude, exclude_none=True)


EXPORTERS: dict[str, Callable[[Transcript], str]] = {
    "json": to_json,
    "srt": to_srt,
    "vtt": to_vtt,
    "txt": to_txt,
}


def export(transcript: Transcript, fmt: str) -> str:
    try:
        return EXPORTERS[fmt](transcript)
    except KeyError:
        raise ValueError(f"Unknown format {fmt!r}; choose from {', '.join(EXPORTERS)}") from None
