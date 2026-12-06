"""Long-audio handling: split into chunks at silences, then merge the results.

Why chunk at all? faster-whisper already walks through audio in 30-second
windows, so a long file *can* be passed in one call. Chunking on top of that
gives the pipeline properties a single call does not have:

* bounded memory: only one chunk (~10 min, ~38 MB as float32) is in memory,
  instead of the whole recording (4 h = ~920 MB)
* progress reporting after each chunk
* a natural unit for retries, resuming, and parallel workers in production
* errors (e.g. a hallucination loop) cannot spread past a chunk boundary

How cuts are chosen
-------------------
Cutting at a fixed interval would split words in half. Instead, for each cut
the chunker reads only a short window before the target position (default:
the 30 s before each 10 min mark), runs voice activity detection (Silero VAD)
on that window, and cuts in the middle of the longest pause. If the window has
no pause (music, noise, a fast talker), it falls back to the quietest 100 ms.

Overlap and de-duplication
--------------------------
Each chunk is decoded with `overlap` seconds of extra audio on both sides, so
a word sitting right on a cut is heard whole by at least one chunk. Every
chunk "owns" only its core range [cut_before, cut_after); each *word* is kept
by the chunk that owns its midpoint (word timestamps), so stray words the
model picks up from the overlap are trimmed. A final pass removes any
remaining near-identical segments that two chunks both produced around a cut.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .audio import read_wav
from .config import Settings, settings as default_settings
from .engine import EngineSegment

FindCut = Callable[[float, float], float]


@dataclass(frozen=True)
class Chunk:
    index: int
    core_start: float  # this chunk owns segments whose midpoint is in [core_start, core_end)
    core_end: float
    start: float       # decoded range = core range plus overlap, clipped to the file
    end: float
    last: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start


# --------------------------------------------------------------------------- #
# Planning                                                                    #
# --------------------------------------------------------------------------- #
def plan_chunks(duration_s: float, find_cut: FindCut, cfg: Settings = default_settings) -> list[Chunk]:
    """Decide where to cut. `find_cut(lo, hi)` returns a cut time inside [lo, hi]."""
    target, search, overlap = cfg.chunk_target_s, cfg.chunk_search_s, cfg.chunk_overlap_s

    cuts = [0.0]
    # Keep cutting while what remains is clearly longer than one chunk; the
    # final chunk absorbs a remainder of up to target + search seconds.
    while duration_s - cuts[-1] > target + search:
        hi = cuts[-1] + target
        lo = max(cuts[-1] + target - search, cuts[-1] + 1.0)
        cut = find_cut(lo, hi)
        cuts.append(min(max(cut, lo), hi))
    cuts.append(duration_s)

    return [
        Chunk(
            index=i,
            core_start=a,
            core_end=b,
            start=max(0.0, a - overlap) if i > 0 else 0.0,
            end=min(duration_s, b + overlap),
            last=i == len(cuts) - 2,
        )
        for i, (a, b) in enumerate(zip(cuts, cuts[1:]))
    ]


def silence_finder(wav_path: str | Path, sample_rate: int = 16_000) -> FindCut:
    """Build a find_cut function that looks for the best pause in a window of the file."""

    def find_cut(lo: float, hi: float) -> float:
        window = read_wav(wav_path, lo, hi)
        if len(window) == 0:
            return hi
        gap = _longest_pause(window, sample_rate)
        if gap is not None:
            start, end = gap
            return lo + (start + end) / 2 / sample_rate
        return lo + _quietest_point(window, sample_rate)

    return find_cut


def _longest_pause(window: np.ndarray, sr: int) -> tuple[int, int] | None:
    """Longest non-speech gap (in samples) according to Silero VAD, or None."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    speech = get_speech_timestamps(
        window, VadOptions(min_silence_duration_ms=200, speech_pad_ms=0), sampling_rate=sr
    )
    if not speech:
        return (0, len(window))  # the whole window is silence
    edges = [0, *[x for s in speech for x in (s["start"], s["end"])], len(window)]
    gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    best = max(gaps, key=lambda g: g[1] - g[0])
    return best if best[1] - best[0] >= 0.2 * sr else None


def _quietest_point(window: np.ndarray, sr: int, frame_s: float = 0.1) -> float:
    """Centre (in seconds from window start) of the lowest-energy frame."""
    frame = int(frame_s * sr)
    n = len(window) // frame
    if n == 0:
        return len(window) / sr / 2
    energy = (window[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    return (int(np.argmin(energy)) + 0.5) * frame_s


# --------------------------------------------------------------------------- #
# Merging                                                                     #
# --------------------------------------------------------------------------- #
def _owns(chunk: Chunk, t: float) -> bool:
    # The first chunk also owns anything before 0 and the last anything after
    # the end, so model timestamp drift at the file edges never loses text.
    after_start = chunk.index == 0 or t >= chunk.core_start
    before_end = chunk.last or t < chunk.core_end
    return after_start and before_end


def shift_and_select(chunk: Chunk, segments: list[EngineSegment]) -> list[EngineSegment]:
    """Move chunk-relative timestamps onto the file timeline; keep only owned speech.

    With word timestamps, ownership is decided per word: a segment that runs
    into the overlap (e.g. "Friday. The team fixed ... Second.") is trimmed to
    the words whose midpoint lies in this chunk's core range. Without word
    timestamps it falls back to the segment midpoint.
    """
    off = chunk.start
    owned: list[EngineSegment] = []
    for s in segments:
        if not s.words:
            if _owns(chunk, off + (s.start + s.end) / 2):
                owned.append(replace(s, start=s.start + off, end=s.end + off))
            continue

        words = tuple(replace(w, start=w.start + off, end=w.end + off) for w in s.words)
        kept = tuple(w for w in words if _owns(chunk, (w.start + w.end) / 2))
        if not kept:
            continue
        if len(kept) == len(words):
            owned.append(replace(s, start=s.start + off, end=s.end + off, words=words))
        else:
            owned.append(
                replace(
                    s,
                    start=kept[0].start,
                    end=kept[-1].end,
                    text="".join(w.text for w in kept).strip(),
                    words=kept,
                )
            )
    return owned


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


MIN_SECONDS_PER_WORD = 0.1  # no real speech is faster than this


def remove_boundary_duplicates(
    segments: list[EngineSegment], min_similarity: float = 0.6
) -> list[EngineSegment]:
    """Drop a segment that repeats the previous one where the repeat cannot be real speech.

    Two cases are treated as duplicates:
    * the segments overlap in time and say (nearly) the same thing: the same
      speech decoded by two neighbouring chunks;
    * the repeat follows immediately and is implausibly short, e.g. "month."
      lasting 60 ms right after "month.": a decoder artifact at a window seam.
    Keeps whichever copy the model was more confident about. A genuine repeat
    ("Thank you. Thank you.") has normal duration and is kept.
    """
    result: list[EngineSegment] = []
    for seg in segments:
        if result:
            prev = result[-1]
            similar = (
                difflib.SequenceMatcher(None, _words(prev.text), _words(seg.text)).ratio()
                >= min_similarity
            )
            overlaps = seg.start < prev.end - 0.1
            n_words = max(len(_words(seg.text)), 1)
            implausibly_short = (seg.end - seg.start) < MIN_SECONDS_PER_WORD * n_words
            adjacent = seg.start - prev.end < 0.5
            if similar and (overlaps or (adjacent and implausibly_short)):
                if seg.avg_logprob > prev.avg_logprob:
                    result[-1] = seg
                continue
        result.append(seg)
    return result
