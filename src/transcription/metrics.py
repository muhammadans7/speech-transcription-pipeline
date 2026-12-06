"""Quality metrics for evaluating transcripts against a reference."""

from __future__ import annotations

import re


def words(text: str) -> list[str]:
    """Lower-case word tokens with punctuation removed."""
    return re.findall(r"[a-z0-9']+", text.lower())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / reference word count.

    Standard word-level Levenshtein distance, O(len(ref) * len(hyp)) time and
    O(len(hyp)) memory.
    """
    ref, hyp = words(reference), words(hypothesis)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / max(len(ref), 1)
