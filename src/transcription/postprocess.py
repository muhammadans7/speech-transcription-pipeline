"""Clean raw model output before it goes to downstream consumers.

Whisper-family models have two well-known failure modes worth handling:

1. Hallucinated stock phrases on silence or noise ("Thank you for watching.",
   "Subtitles by ..."), learned from subtitle training data.
2. Repetition loops, where the decoder repeats a word or short phrase many
   times ("the the the the the ...").

Both are handled conservatively: a stock phrase is only dropped when the model
itself was also unsure (high no-speech probability or low confidence), because
a person may genuinely say "thank you for watching". Repetition is only
collapsed beyond what natural speech produces ("no, no, no" is kept).
"""

from __future__ import annotations

import re

from .models import Segment, Transcript

# Lower-case, punctuation-free forms of phrases Whisper is known to invent.
KNOWN_HALLUCINATIONS = frozenset(
    {
        "thank you for watching",
        "thanks for watching",
        "thank you for watching and please subscribe",
        "please subscribe",
        "please like and subscribe",
        "subtitles by the amara org community",
        "subtitles by",
        "transcribed by",
        "you",
    }
)

HALLUCINATION_NO_SPEECH_PROB = 0.5
HALLUCINATION_MAX_CONFIDENCE = 0.5
MAX_NATURAL_REPEATS = 3  # "no, no, no" is natural; a fourth repeat is treated as a loop

# A word or phrase of up to 4 words, followed by 3+ more copies of itself.
_REPEAT = re.compile(
    r"\b(?P<phrase>\w+(?:[ ']\w+){0,3})(?P<rest>(?:[\s,.!?-]+(?P=phrase)\b){%d,})"
    % MAX_NATURAL_REPEATS,
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Normalize whitespace and punctuation spacing; collapse repetition loops."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:%])", r"\1", text)  # "word ," -> "word,"
    text = re.sub(r"([,;:])(?=[A-Za-z])", r"\1 ", text)  # "a,b" -> "a, b" (keeps "1,000")
    text = _REPEAT.sub(lambda m: m.group("phrase"), text)
    return text


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def is_hallucination(segment: Segment) -> bool:
    if _normalized(segment.text) not in KNOWN_HALLUCINATIONS:
        return False
    return (
        segment.no_speech_prob >= HALLUCINATION_NO_SPEECH_PROB
        or segment.confidence <= HALLUCINATION_MAX_CONFIDENCE
    )


def postprocess(transcript: Transcript) -> Transcript:
    """Return a cleaned copy: tidy text, drop likely hallucinations, renumber."""
    kept: list[Segment] = []
    for seg in transcript.segments:
        text = clean_text(seg.text)
        if not text:
            continue
        seg = seg.model_copy(update={"text": text})
        if is_hallucination(seg):
            continue
        kept.append(seg.model_copy(update={"id": len(kept)}))

    return transcript.model_copy(
        update={"segments": kept, "text": " ".join(s.text for s in kept)}
    )
