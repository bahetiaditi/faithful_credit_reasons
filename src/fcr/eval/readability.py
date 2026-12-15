"""Flesch-Kincaid grade level (Section 7.2, cost of faithfulness), with a plain syllable heuristic.

Grade = 0.39 * words per sentence + 11.8 * syllables per word - 15.59. Syllables are counted as groups of vowels,
less a silent final 'e', at least one per word. The heuristic is the usual one and is applied to every condition
alike, so it compares conditions fairly even where it misjudges a word. Bullet lines count as sentences.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def syllables(word: str) -> int:
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def sentences(text: str) -> int:
    parts = [p for line in text.splitlines() for p in re.split(r"[.!?]+(?:\s|$)", line) if _WORD.search(p)]
    return max(1, len(parts))


def fk_grade(text: str) -> float | None:
    words = _WORD.findall(text)
    if not words:
        return None
    syl = sum(syllables(w) for w in words)
    return 0.39 * len(words) / sentences(text) + 11.8 * syl / len(words) - 15.59
