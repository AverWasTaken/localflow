"""The "sounds-like" dictionary step for Parakeet: transcript words that sound like a dictionary word but are spelled
differently become the dictionary spelling ("cooper netties" -> "Kubernetes", "jay cub" -> "Jacob").

Whisper gets dictionary words as hotwords; Parakeet's decoder has no such input, so this step runs between speech
recognition and cleanup instead (Parakeet only). Deterministic, no model, a few milliseconds:

- a span of 1 to 3 neighbouring words (only spaces or hyphens between them) is compared with each dictionary entry
  by a phonetic key (a small Metaphone-style code) and by plain edit distance of the letters;
- keys must be equal, or one edit apart when they are long (5+ sounds); the letters must stay close too;
- conservative: a word is never changed only to add capitals, a single common English word is never changed (stricter than "only if it sounds exactly the same":
  "cash" never becomes the name "Kash"), a span made only of common words needs an exact sound match and a dictionary
  entry that is a name or term (has a capital or a digit), dictionary entries that are themselves common words are
  only joined ("post gres" -> "Postgres"), never matched by sound, and words already spelled like an entry stay;
- only the matched span changes; punctuation around it and a trailing 's stay. Changes are logged at DEBUG.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from functools import lru_cache
from typing import Iterable

log = logging.getLogger(__name__)

MAX_SPAN = 3
FUZZY_MIN_KEY = 5          # keys this long may differ by one sound
MAX_LETTER_RATIO = 0.5     # edit distance of the letters / length of the longer one

# frequent English words (spoken register). A word on this list is never changed on its own.
COMMON_WORDS = frozenset("""
a about above across act actually add after again against age ago agree ahead air all almost alone along already
also although always am among an and animal another answer any anyone anything anyway are area arm around art as ask
at away back bad bag ball bank bar base be bear beat beautiful became because become bed been before began begin
behind being believe below best better between big bill bit black blue board boat body book born both bottom box boy
break bring brother brought build built business busy but buy by call came can car card care carry case cash cat catch
cause cell center certain chair chance change charge check child children choose city class clear close club coat cold
color come common company complete cool copy corner cost could count country course court cover cross cup cut dad
dark data date day dead deal dear decide deep did die different dinner do doctor does dog doing done door down draw
dream dress drink drive drop dry due during each ear early earth east easy eat edge effect egg eight either else end
enough even evening ever every everyone everything exactly example eye face fact fail fair fall family far farm fast
father fear feel feet few field fight figure file fill final find fine finger finish fire first fish five fix floor
fly follow food foot for force form forward four free friend from front full fun game garden gave get girl give glad
glass go god going gold gone good got great green ground group grow guess guy had hair half hall hand hang happen happy
hard has hat have he head hear heard heart heat heavy held hello help her here high hill him his hit hold hole home
hope horse hot hour house how however huge human hundred hurt i idea if important in inside instead into is issue it
item its job join just keep kept key kid kill kind king kitchen knew know land language large last late later laugh law
lay lead learn least leave led left leg less let letter level lie life light like line list listen little live long
look lose lost lot loud love low luck lunch made main make man many mark market matter may maybe me mean meet meeting
men message met middle might mile milk mind mine minute miss mister moment money month moon more morning most mother
move much music must my name near need never new news next nice night nine no none nor north not note nothing now
number of off offer office often oh oil ok okay old on once one only open or order other our out over own page paid
pain paper park part pass past pay people per perhaps person pick picture piece place plan plant play please point
poor post power present press pretty price problem pull push put question quick quite rain ran rather reach read ready
real really reason red remember rest return right ring rise river road rock room round rule run said sale same sat save
saw say school sea seat second see seem seen sell send sense sent serve set seven several shall she ship shop short
should show side sign simple since sing sir sister sit six size sky sleep small smile snow so some someone something
sometimes son song soon sorry sort sound south space speak special spend spot spring stand star start state stay step
still stop store story street strong such summer sun sure table take talk team tell ten test than thank thanks that
the their them then there these they thing think third this those though thought three through time to today together
told tomorrow too took top toward town tree tried true try turn two under until up upon us use used very view visit
voice wait walk wall want war warm was wash watch water way we wear week well went were west what when where whether
which while white who whole why wide wife will win window winter wish with without woman women wonder word work world
would write wrong yard yeah year yes yet you young your
cab cub cop cope cooper jay jake hub net nets bite byte cloud code mail male sail sale tail tale new knew
grass gross post rest grace race base case face lace pace place space trace
""".split())

_TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
_JOINER = re.compile(r"[ \t\-]+")
_VOWELS = set("aeiouy")


def _letters(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s.lower() if c.isalpha() and not unicodedata.combining(c))


@lru_cache(maxsize=4096)
def phonetic_key(word: str) -> str:
    """Rough English sound code: consonant skeleton (Metaphone-style rules) with one marker for a leading vowel."""
    w = _letters(word)
    if not w:
        return ""
    for a, b in (("kn", "n"), ("gn", "n"), ("pn", "n"), ("wr", "r"), ("ps", "s"), ("wh", "w")):
        if w.startswith(a):
            w = b + w[len(a):]
            break
    if w.startswith("x"):
        w = "s" + w[1:]
    # "X" (the sh sound) and "0" (th) are not letters any later rule rewrites
    for a, b in (("tch", "X"), ("sch", "sk"), ("chr", "kr"), ("ph", "f"), ("ck", "k"), ("sh", "X"), ("tion", "Xn"),
                 ("sion", "Xn"), ("cia", "Xa"), ("ch", "X"), ("th", "0"), ("dg", "j"), ("qu", "kw"), ("q", "k"),
                 ("x", "ks"), ("z", "s"), ("v", "f"), ("ce", "se"), ("ci", "si"), ("cy", "sy"), ("c", "k"),
                 ("gh", "g"), ("ge", "je"), ("gi", "ji"), ("gy", "jy"), ("d", "t"), ("mb", "m")):
        w = w.replace(a, b)
    out = []
    n = len(w)
    for i, c in enumerate(w):
        prev = w[i - 1] if i else ""
        nxt = w[i + 1] if i + 1 < n else ""
        if c in _VOWELS:
            if i == 0:
                out.append("A")
            continue
        if c in "wh" and i > 0 and nxt not in _VOWELS:
            continue                # silent w / h (law, john) - a w or h before a vowel is kept
        if c == "h" and prev in _VOWELS:
            continue
        if prev == c:
            continue                # doubled consonant
        out.append(c)
    return "".join(out)


# first letter of a span -> first characters its phonetic key can have (cheap pre-filter before computing the key)
_FIRST = {"c": "ksX", "g": "gjn", "p": "pfns", "k": "kn", "w": "wr", "x": "s", "q": "k", "z": "s", "v": "f",
          "d": "tj", "t": "tX0", "s": "sX", "a": "A", "e": "A", "i": "A", "o": "A", "u": "A", "y": "A"}


def _distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, or limit + 1 once it is certainly larger than ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        best = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            best = min(best, cur[j])
        if best > limit:
            return limit + 1
        prev = cur
    return prev[-1]


class _Entry:
    __slots__ = ("text", "letters", "key", "term", "common")

    def __init__(self, text: str):
        self.text = text
        self.letters = _letters(text)
        self.key = phonetic_key(self.letters)
        self.term = any(c.isupper() or c.isdigit() for c in text)     # a name or a term, not a plain word
        self.common = " " not in text.strip() and self.letters in COMMON_WORDS


class Matcher:
    def __init__(self, words: Iterable[str]):
        self.entries: list[_Entry] = []
        seen = set()
        for w in words:
            w = str(w).strip()
            if not w or w.lower() in seen:
                continue
            seen.add(w.lower())
            e = _Entry(w)
            if len(e.letters) >= 3:
                self.entries.append(e)
        self.by_letters = {e.letters: e for e in self.entries}
        # first key character -> {key: [entries]} (entries that are common words are never matched by sound)
        self.by_first: dict[str, dict[str, list[_Entry]]] = {}
        for e in self.entries:
            if e.key and not e.common:
                self.by_first.setdefault(e.key[0], {}).setdefault(e.key, []).append(e)
        # spans whose letters are far longer or shorter than every entry can't match (cheap pre-filter)
        lens = [len(e.letters) for e in self.entries]
        self.min_len = int(min(lens) * (1 - MAX_LETTER_RATIO)) if lens else 0
        self.max_len = int(max(lens) / (1 - MAX_LETTER_RATIO)) + 1 if lens else 0

    def _best(self, toks: list[str], letters: str) -> "_Entry | None":
        """Dictionary entry this span should become, or None."""
        n = len(toks)
        common = [t.lower() in COMMON_WORDS for t in toks]
        same = self.by_letters.get(letters)
        if same is not None:
            # same letters split into words: join them ("post gres" -> "Postgres"). One word that differs only in
            # capitals is not spelled differently: the cleanup model sees the dictionary for that.
            return same if n > 1 else None
        if n == 1 and common[0]:
            return None
        key = phonetic_key(letters)
        keys = self.by_first.get(key[:1])
        if len(key) < 2 or not keys:
            return None
        cands = [(0, e) for e in keys.get(key, ())]
        if not all(common) and len(key) >= FUZZY_MIN_KEY:      # one sound apart: only long keys, never all-common
            for k2, es in keys.items():
                if k2 != key and len(k2) >= FUZZY_MIN_KEY and _distance(k2, key, 1) <= 1:
                    cands += [(1, e) for e in es]
        best, best_score = None, None
        for fuzzy, e in cands:
            if all(common) and not e.term:
                continue
            limit = int(MAX_LETTER_RATIO * max(len(letters), len(e.letters)))
            if n == 1:
                limit = min(limit, int(0.4 * max(len(letters), len(e.letters))))
            d = _distance(letters, e.letters, limit)
            if d > limit:
                continue
            score = (fuzzy, d)
            if best_score is None or score < best_score:
                best, best_score = e, score
        return best

    def correct(self, text: str) -> str:
        if not self.entries or not text:
            return text
        toks = list(_TOKEN.finditer(text))
        if not toks:
            return text
        tok_letters = [_letters(m.group(0)) for m in toks]
        out, pos, i = [], 0, 0
        while i < len(toks):
            done = False
            for n in range(min(MAX_SPAN, len(toks) - i), 0, -1):
                span = toks[i:i + n]
                if any(not _JOINER.fullmatch(text[a.end():b.start()]) for a, b in zip(span, span[1:])):
                    continue
                words = [m.group(0) for m in span]
                suffix = ""
                if re.search(r"['’]s$", words[-1], re.I) and len(words[-1]) > 3:
                    suffix = words[-1][-2:]
                    words[-1] = words[-1][:-2]
                parts = tok_letters[i:i + n]
                if not parts[0] or not any(c in self.by_first for c in _FIRST.get(parts[0][0], parts[0][0])):
                    if n > 1 and any(p in self.by_letters for p in parts):
                        continue
                    if "".join(parts) not in self.by_letters:
                        continue    # no entry can start with this sound (and it is not a split entry)
                if suffix:
                    parts = parts[:-1] + [_letters(words[-1])]
                letters = "".join(parts)
                if len(letters) < 3 or not self.min_len <= len(letters) <= self.max_len:
                    continue
                if n > 1 and any(p in self.by_letters for p in parts):
                    continue        # a word already spelled like a dictionary entry stays as it is
                e = self._best(words, letters)
                if e is None:
                    continue
                a, b = span[0].start(), span[-1].end()
                new = e.text + suffix
                if new != text[a:b]:
                    log.debug("sounds-like: %r -> %r", text[a:b], new)
                out.append(text[pos:a])
                out.append(new)
                pos = b
                i += n
                done = True
                break
            if not done:
                i += 1
        out.append(text[pos:])
        return "".join(out)


@lru_cache(maxsize=8)
def _matcher(words: tuple) -> Matcher:
    return Matcher(words)


def correct(text: str, words: Iterable[str]) -> str:
    """Apply the sounds-like step with the dictionary ``words``."""
    words = tuple(str(w) for w in (words or ()) if str(w).strip())
    if not words or not text:
        return text
    return _matcher(words).correct(text)


def apply_for(stt, text: str, words: Iterable[str]) -> str:
    """The step for whatever engine ``stt`` (a Transcriber) has loaded: Parakeet only; Whisper has hotwords."""
    if getattr(stt, "engine", "") != "parakeet":
        return text
    try:
        return correct(text, words)
    except Exception:
        log.exception("sounds-like step failed - transcript left as it is")
        return text
