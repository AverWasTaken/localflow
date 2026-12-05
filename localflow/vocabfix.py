"""Conservative sound-alike repairs for Voz transcripts."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from itertools import groupby

_TOKEN = re.compile(r"\w+(?:['’-]\w+)*")
_LETTERS = re.compile(r"[a-z]+")
_FOLD = str.maketrans("cqvfz", "kkbbs")
_VOWELS = frozenset("aeiouy")
_MIN_FUZZY_LETTERS = 8
_Index = dict[tuple[str, ...], list[tuple[str, str]]]


def _sound_key(folded: str) -> str:
    return "".join(letter for letter, _ in groupby(folded) if letter not in _VOWELS)


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def _scores(window: tuple[str, ...], by_key: _Index) -> list[tuple[int, str]]:
    folded_parts = tuple(part.translate(_FOLD) for part in window)
    folded = "".join(folded_parts)
    if len(folded) < _MIN_FUZZY_LETTERS:
        return []
    scores = []
    # Match each word's sound separately. A sound-alike across a word
    # boundary could replace an ordinary phrase such as "direct mail".
    keys = tuple(map(_sound_key, folded_parts))
    for target, spelling in by_key.get(keys, ()):
        limit = len(target) * 3 // 10
        if abs(len(folded) - len(target)) <= limit:
            distance = _distance(folded, target)
            if distance <= limit:
                scores.append((distance, spelling))
    return sorted(scores)


def fix_vocabulary(text: str, words: Iterable[object]) -> str:
    """Repair unambiguous near matches; use dictionary spelling only for repairs.

    The sound key models English consonants. Leave other scripts, identifiers,
    contractions and non-letter dictionary entries to the recognizer.
    """
    exact: set[tuple[str, ...]] = set()
    by_key: _Index = defaultdict(list)
    for word in words:
        if not isinstance(word, str):
            continue
        parts = tuple(word.lower().split())
        if not 1 <= len(parts) <= 3 or not all(_LETTERS.fullmatch(part) for part in parts):
            continue
        folded_parts = tuple(part.translate(_FOLD) for part in parts)
        folded = "".join(folded_parts)
        if len(folded) < 5 or parts in exact:
            continue
        exact.add(parts)
        keys = tuple(map(_sound_key, folded_parts))
        # Short terms collide with common words, such as "shown" and "Shawn".
        if len(folded) >= _MIN_FUZZY_LETTERS and sum(map(len, keys)) >= 3:
            by_key[keys].append((folded, word.strip()))
    if not by_key:
        return text

    tokens = list(_TOKEN.finditer(text))
    parts = [token[0].lower().replace("’", "'") for token in tokens]
    protected: set[int] = set()
    candidates: dict[int, list[tuple[int, str]]] = defaultdict(list)
    max_width = max(map(len, exact))
    for start in range(len(tokens)):
        for end in range(start + 1, min(start + max_width, len(tokens)) + 1):
            if end > start + 1:
                gap = text[tokens[end - 2].end():tokens[end - 1].start()]
                if not gap or gap.strip(" \t"):
                    break
            window = tuple(parts[start:end])
            # A correctly spelled plural or possessive must keep its suffix.
            last = window[-1]
            possessive = last.endswith("'s")
            base = last.removesuffix("'s") if possessive else last.removesuffix("s")
            if window in exact or (*window[:-1], base) in exact:
                protected.update(range(start, end))
                continue

            # Keep the possessive sound for scoring, including when it was a
            # spelling error for the dictionary term's final s.
            double_s = possessive and base.endswith("s")
            if possessive:
                window = (*window[:-1], base if double_s else base + "s")
            if not all(_LETTERS.fullmatch(part) for part in window):
                break
            scores = _scores(window, by_key)
            suffix = tokens[end - 1][0][len(base):] if double_s else ""
            if not scores and base and base != last and not double_s:
                scores = _scores((*window[:-1], base), by_key)
                suffix = tokens[end - 1][0][len(base):]
            if scores and (len(scores) == 1 or scores[0][0] < scores[1][0]):
                candidates[start].append((end, scores[0][1] + suffix))

    chunks = []
    cursor = 0
    for start, matches in candidates.items():
        offset = tokens[start].start()
        if offset < cursor:
            continue
        for end, spelling in reversed(matches):
            if protected.isdisjoint(range(start, end)):
                chunks.extend((text[cursor:offset], spelling))
                cursor = tokens[end - 1].end()
                break
    return "".join(chunks) + text[cursor:] if chunks else text
