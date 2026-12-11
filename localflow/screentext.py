"""Screen context for the cleanup model: the text on the user's screen as spelling reference.

When a dictation starts, the screen is read once, in the background while the user talks:
  1. UI Automation (Windows accessibility) text of the FOREGROUND window: the focused document's visible ranges,
     else the window's text elements;
  2. with cleanup.screen_context_other_windows, the UI Automation text of the other windows that are visible on
     screen (not minimized, not completely covered), front to back, with the same skip rules;
  3. only when the foreground window gave little text (terminals, Spotify) or UI Automation timed out / was busy:
     Windows OCR of that window's area of the screen (cleanup.screen_context_ocr). The image stays in memory on the
     OCR thread and is dropped right after; no screenshot is taken when UI Automation has the text.
The text stays in memory for that dictation only: it is never logged, saved or sent anywhere but the local cleanup
model. The cleanup request gets it, cleaned and cut to size (``select_lines``), as a "[screen text: ...]" line.
``find_matches`` picks the few screen words the transcript seems to have misheard ("cooper netties" with
"Kubernetes" on screen): those, and only those, may replace spoken words (keepwords puts every other swap back), and
they keep their screen spelling in the style pass. A wrong match is enforced downstream, so matching is strict.

No Windows-only import at module level: the matching and prompt logic is plain Python and tested anywhere.
"""
from __future__ import annotations

import base64
import difflib
import logging
import queue
import re
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Union

from .keepwords import sound_skeleton

log = logging.getLogger(__name__)

UIA_BUDGET_S = 3.0          # UI Automation read of the window (measured 0.2-3.0 s: T3 Code, Firefox, Discord, Teams)
UIA_TIMEOUT_MS = 3000       # the screen-uia thread's own UI Automation connection / transaction timeout
OTHERS_BUDGET_S = 1.0       # other visible windows: read for at most this long after the dictated-into window
OTHER_WINDOWS = 4           # at most this many other windows
UIA_ENOUGH_CHARS = 500      # less text than this from UI Automation (terminals, Spotify): OCR the window instead
OCR_BUDGET_S = 1.5          # capture + OCR of that window
MAX_CHARS = 20000           # per window
OCR_MAX_WIDTH = 3840        # wider captures are scaled down first (measured: a 4K window OCRs in ~0.3 s)
WAIT_SINGLE_S = 0.3         # single pass: longest wait for a grab whose read is still running
TERM_LIMIT = 12
LINE_CHARS = 300            # one screen line in the prompt is cut to this length


# ----------------------------------------------------------------------------- English word list (SCOWL)
_lists: Optional[tuple[frozenset, frozenset, frozenset]] = None
_lists_lock = threading.Lock()


def _unpack(blob: str) -> frozenset:
    return frozenset(zlib.decompress(base64.b85decode("".join(blob.split()))).decode("ascii").split("\n"))


def word_lists() -> tuple[frozenset, frozenset, frozenset]:
    """(common words, other dictionary words, names), lowercase. Loaded on first use (~50 ms)."""
    global _lists
    with _lists_lock:
        if _lists is None:
            from . import _wordlist as wl
            _lists = (_unpack(wl.COMMON), _unpack(wl.WORDS), _unpack(wl.NAMES))
        return _lists


def is_dictionary_word(w: str) -> bool:
    common, words, _names = word_lists()
    w = w.lower()
    return w in common or w in words


# ----------------------------------------------------------------------------- tokens
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*")
_LETTERS_RE = re.compile(r"[^a-z]")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def _base(tok: str) -> Optional[str]:
    """A token without its possessive ("Ayvyr's" -> "Ayvyr"); None for other apostrophe forms (isn't, we'll)."""
    if "'" in tok or "’" in tok:
        head, _, tail = tok.replace("’", "'").partition("'")
        return head if tail.lower() == "s" else None
    return tok


def _shape(s: str) -> str:
    """Spelling with OCR look-alikes folded together (rn/m, cl/d, vv/w, l/I/1/i, 0/o): for comparisons only."""
    s = s.lower().replace("rn", "m").replace("cl", "d").replace("vv", "w")
    return s.translate(str.maketrans({"1": "l", "i": "l", "|": "l", "0": "o"}))


# contractions typed without the apostrophe: words, not names
_CONTRACTIONS = frozenset(
    "dont doesnt didnt isnt arent wasnt werent cant couldnt wouldnt shouldnt wont hasnt havent hadnt mustnt neednt "
    "thats whats whos wheres theres heres lets youre theyre ive youve theyve weve ill youll theyll itll im hes shes "
    "youd theyd itd gonna wanna gotta aint yall dunno lemme gimme kinda sorta".split())


def _code_context(text: str, a: int, b: int) -> bool:
    """The token text[a:b] is part of code, a path, a flag or an address rather than prose."""
    before = text[a - 1] if a > 0 else " "
    after = text[b] if b < len(text) else " "
    if before in "-/\\_.@$#<" or after in "(/\\=_[<":
        return True
    return after == "." and b + 1 < len(text) and text[b + 1].isalnum()


def _compound(w: str, common, words, depth: int = 0) -> bool:
    """``w`` is two or more dictionary words run together ("startswith", "whitespace")."""
    if depth > 2:
        return False
    for i in range(2, len(w) - 1):
        a, b = w[:i], w[i:]
        if (a in common or a in words) and ((b in common or b in words) or _compound(b, common, words, depth + 1)):
            return True
    return False


def _internal_caps(s: str) -> bool:
    return any(ch.isupper() for ch in s[1:]) and any(ch.islower() for ch in s)


def _all_caps(s: str) -> bool:
    letters = [ch for ch in s if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


@dataclass
class ScreenText:
    uia: str = ""               # the dictated-into window, UI Automation
    ocr: str = ""               # the same window, OCR (only when UI Automation gave little text)
    others: tuple = ()          # other visible windows, UI Automation, front to back

    @property
    def chars(self) -> int:
        return len(self.uia) + len(self.ocr) + sum(len(t) for t in self.others)


@dataclass
class Candidate:
    spelling: str           # as shown on screen (UIA spelling wins over OCR, then the most frequent)
    lower: str
    source: str             # "uia" | "ocr"
    skeleton: str
    letters: str            # lowercase letters only
    name: bool = False      # a known plain name / capitalised word (Spanish, Monday): speech-to-text spells those
    #                         right (names with inner capitals, PyTorch / GitHub, are still matched)


class Candidates:
    """Screen words that could be a misheard name or term, plus what is needed to check a transcript against the
    screen. Built once per grab (``ScreenText``)."""

    def __init__(self, screen: Union[ScreenText, str, None]):
        if screen is None:
            screen = ScreenText()
        elif isinstance(screen, str):
            screen = ScreenText(uia=screen)
        common, words, names = word_lists()
        self.casings: dict[str, set] = {}      # lowercase token -> spellings seen on screen
        flat: list[str] = []
        found: dict[str, dict] = {}
        texts = [("uia", screen.uia)] + [("uia", t) for t in screen.others] + [("ocr", screen.ocr)]
        for source, text in texts:
            text = text[:MAX_CHARS]
            for mt in _TOKEN_RE.finditer(text):
                tok = mt.group(0)
                low = tok.lower()
                flat.append(low)
                self.casings.setdefault(low, set()).add(tok)
                if _code_context(text, mt.start(), mt.end()):
                    continue            # -NoStart, file.py, github.com/..., obj.method(, some_name
                b = _base(tok)
                if b is None or len(b) < 3 or not b.isalpha():
                    continue            # digits (float16, Win32): sounds can't be compared reliably
                bl = b.lower()
                if bl in common or bl in words or bl in _CONTRACTIONS:
                    continue
                if b == bl and _compound(bl, common, words):
                    continue            # a lowercase identifier made of words (startswith, deepcopy, keepwords)
                d = found.setdefault(bl, {"uia": {}, "ocr": {}})
                d[source][b] = d[source].get(b, 0) + 1
        self.flat = " " + " ".join(flat) + " "
        uia_shapes = {_shape(bl) for bl, d in found.items() if d["uia"]}
        self.items: list[Candidate] = []
        for bl, d in found.items():
            if d["uia"]:
                spelling = max(d["uia"].items(), key=lambda kv: (kv[1], kv[0] != bl))[0]
                source = "uia"
            else:
                # OCR only: misreads are common, so the word must be read the same way at least twice, and a UI
                # Automation word that looks the same (rn/m, l/I) is the real spelling
                if sum(d["ocr"].values()) < 2 or _shape(bl) in uia_shapes:
                    continue
                spelling = max(d["ocr"].items(), key=lambda kv: (kv[1], kv[0] != bl))[0]
                source = "ocr"
            letters = _LETTERS_RE.sub("", bl)
            if len(letters) < 3:
                continue
            self.items.append(Candidate(spelling, bl, source, sound_skeleton([bl]), letters,
                                        bl in names and not _internal_caps(spelling)))

    def __len__(self) -> int:
        return len(self.items)

    def phrase_on_screen(self, words: list[str]) -> bool:
        return (" " + " ".join(w.lower() for w in words) + " ") in self.flat


@dataclass
class Match:
    term: str
    exact: bool             # same sound skeleton / same letters (a "strong" match)
    start: int              # transcript word span [start, end)
    end: int
    sim: float


def _edit1(a: str, b: str) -> bool:
    """Levenshtein distance between a and b is exactly 1."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


@dataclass
class _Stretch:
    words: list[str]        # 1-3 transcript words
    start: int
    joined: str             # lowercase letters only
    skeleton: str
    known: bool             # every word is a real word or a known name
    single_kind: str        # single word: "common" | "name" | "dict" | "other"; "" for more words


def _stretches(words: list[str], lists) -> list[_Stretch]:
    common, dict_words, names = lists
    kinds = []
    for w in words:
        lw = _LETTERS_RE.sub("", w.lower())
        kinds.append("common" if (lw in common or "'" in w or "\u2019" in w or lw in _CONTRACTIONS) else
                     "name" if lw in names else "dict" if lw in dict_words
                     else "other")
    out = []
    for i in range(len(words)):
        for n in (1, 2, 3):
            if i + n > len(words):
                break
            ws = words[i:i + n]
            joined = _LETTERS_RE.sub("", "".join(ws).lower())
            if not joined:
                continue
            out.append(_Stretch(ws, i, joined, sound_skeleton(ws), all(k != "other" for k in kinds[i:i + n]),
                                kinds[i] if n == 1 else ""))
    return out


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _judge(st: _Stretch, cand: Candidate) -> Optional[tuple[bool, float]]:
    """(exact, similarity) when the transcript stretch sounds like ``cand``; else None."""
    single = len(st.words) == 1
    if st.joined == cand.letters or (st.joined == cand.letters + "s" and _internal_caps(cand.spelling)):
        # only the casing / spacing differs ("local flow" / "localflow" -> "LocalFlow", "github" -> "GitHub"); never
        # for an all-lowercase term ("starts with" must not become "startswith")
        if single and st.words[0] == cand.spelling:
            return None
        if cand.spelling == cand.lower:
            return None
        if single and not (_internal_caps(cand.spelling) or _all_caps(cand.spelling)):
            return None         # "claude" -> "Claude" is the style's job, not worth a vocabulary entry
        return True, 1.0
    if single and st.joined in (cand.letters + "s", cand.letters + "es"):
        return None             # the term's plural ("configs" with "Config" on screen): already right
    if len(cand.letters) < 4 or cand.name:
        return None             # 3-letter terms (cpp, DIR) sound like too many things; names are spelled right
    if single and st.single_kind in ("common", "name"):
        return None             # a real everyday word or a known name was most likely said as such
    if cand.source == "ocr" and single and _sim(st.joined, cand.letters) >= 0.8:
        return None             # the transcript already spells it nearly so: an OCR misread (t/l, rn/m) is likelier
    single_dict = single and st.single_kind == "dict"
    if st.skeleton == cand.skeleton:
        exact = True
        # a single word that is no dictionary word is good evidence on its own ("aviar" -> "Ayvyr", skeleton "vr")
        if len(st.skeleton) < 3 and not (single and st.single_kind == "other" and len(cand.letters) >= 5):
            return None
    else:
        exact = False
        if single_dict or st.known or min(len(st.skeleton), len(cand.skeleton)) < 4 or \
                not _edit1(st.skeleton, cand.skeleton):
            return None         # a near sound only counts with a non-word in the stretch ("cooper netties")
    sim = _sim(st.joined, cand.letters)
    if not exact and len(cand.skeleton) < 5 and sim < 0.8:
        return None
    # every word of the stretch is a real word ("graph on a", "engine is"): it must look like the term too
    if sim < (0.78 if st.known else 0.6):
        return None
    return exact, sim


def _covers(sub: _Stretch, cand: Candidate) -> bool:
    """A shorter stretch already is (most of) the term: the longer one only adds an unrelated word."""
    if sub.joined in (cand.letters, cand.letters + "s") or sub.skeleton == cand.skeleton:
        return True
    if len(sub.joined) >= 0.75 * len(cand.letters) and (cand.letters.startswith(sub.joined)
                                                         or cand.letters.endswith(sub.joined)):
        return True
    return _judge(sub, cand) is not None


def find_matches(raw: str, screen: Union[Candidates, ScreenText, str, None], user_vocab: Iterable[str] = (),
                 limit: int = TERM_LIMIT) -> list[Match]:
    """Screen terms the transcript ``raw`` seems to have misheard, best first (exact sound matches, then longer
    terms), at most ``limit``. Never a term already in ``user_vocab`` or already spelled right in the transcript."""
    cands = screen if isinstance(screen, Candidates) else Candidates(screen)
    if not cands.items or not raw:
        return []
    lists = word_lists()
    common, dict_words, _names = lists
    vocab = {str(v).casefold() for v in user_vocab or ()}
    words = [w for w in _tokens(raw) if not any(ch.isdigit() for ch in w)]
    if not words:
        return []
    raw_exact = set(words)
    raw_shapes = {_shape(w) for w in words if w.lower() not in common and w.lower() not in dict_words}
    stretches = _stretches(words, lists)
    by_pos = {(st.start, len(st.words)): st for st in stretches}
    best: dict[str, Match] = {}
    for cand in cands.items:
        if cand.lower in vocab or cand.spelling.casefold() in vocab or cand.spelling in raw_exact:
            continue
        if cand.source == "ocr" and _shape(cand.lower) in raw_shapes:
            continue            # "Kubernetes" said and OCR read "Kubemetes": the transcript is right
        n_letters = len(cand.letters)
        for st in stretches:
            if abs(len(st.skeleton) - len(cand.skeleton)) > 1 or abs(len(st.joined) - n_letters) > n_letters:
                continue
            verdict = _judge(st, cand)
            if verdict is None:
                continue
            n = len(st.words)
            if n > 1 and any(sub is not None and _covers(sub, cand)
                             for sub in (by_pos.get((st.start + 1, n - 1)), by_pos.get((st.start, n - 1)))):
                continue        # "localflow now": the term plus a word; the shorter stretch is the match
            # the transcript's own spelling is on screen too (not as the term itself): it was likely right
            if len(st.words) == 1:
                seen = cands.casings.get(st.words[0].lower(), set())
                if any(x != cand.spelling for x in seen):
                    continue
            elif cands.phrase_on_screen(st.words):
                continue
            exact, sim = verdict
            m = Match(cand.spelling, exact, st.start, st.start + len(st.words), sim)
            old = best.get(cand.lower)
            if old is None or (m.exact, m.sim) > (old.exact, old.sim):
                best[cand.lower] = m
    # one stretch of speech is one term: overlapping matches keep the best ("localflow" -> LocalFlow, not LocalFlowApp)
    taken: set[int] = set()
    out = []
    for m in sorted(best.values(), key=lambda m: (not m.exact, -m.sim, -len(m.term), m.term)):
        span = set(range(m.start, m.end))
        if span & taken:
            continue
        taken |= span
        out.append(m)
    out.sort(key=lambda m: (not m.exact, -len(m.term), -m.sim, m.term))
    return out[:max(0, int(limit))]


def match_terms(raw_transcript: str, screen: Union[Candidates, ScreenText, str, None],
                user_vocab: Iterable[str] = (), limit: int = TERM_LIMIT) -> list[str]:
    """The screen terms to add to the cleanup call's vocabulary for ``raw_transcript`` (see find_matches)."""
    return [m.term for m in find_matches(raw_transcript, screen, user_vocab, limit)]


def replace_strong(raw: str, matches: list[Match]) -> str:
    """``raw`` with the stretch of the single exact match replaced by its term (short dictations: no model)."""
    strong = [m for m in matches if m.exact]
    if len(strong) != 1:
        return raw
    m = strong[0]
    spans = [mt.span() for mt in _TOKEN_RE.finditer(raw) if not any(ch.isdigit() for ch in mt.group(0))]
    if m.end > len(spans):
        return raw
    a, b = spans[m.start][0], spans[m.end - 1][1]
    return raw[:a] + m.term + raw[b:]


def vocab_with(words: list[str], learned: list[str], terms: list[str]) -> list[str]:
    """A NEW vocabulary list: the user's words, then learned words, then screen terms, each once (the prompt keeps
    only the first 40 entries, so the user's own words always come first)."""
    out = list(words)
    seen = {w.casefold() for w in out}
    for w in list(learned) + list(terms):
        if w.casefold() not in seen:
            seen.add(w.casefold())
            out.append(w)
    return out


# ----------------------------------------------------------------------------- screen text for the prompt
_BRACKETS = str.maketrans({"[": "(", "]": ")", "<": "(", ">": ")", "|": "/"})
_LETTER_RE = re.compile(r"[^\W\d_]")


def screen_lines(screen: Optional[ScreenText]) -> list[tuple[int, str]]:
    """(window index, line) of everything read, cleaned for the prompt: whitespace collapsed, brackets and angle
    tags neutralised (screen text must never look like prompt structure: [style], <transcript>), lines with fewer
    than 2 letters dropped (icons, counters, timestamps), repeated lines kept once, each line at most LINE_CHARS.
    Window 0 is the dictated-into window (its UI Automation text, then its OCR text); 1.. the other windows."""
    if screen is None:
        return []
    out: list[tuple[int, str]] = []
    seen: set = set()
    texts = [(0, screen.uia), (0, screen.ocr)] + [(i + 1, t) for i, t in enumerate(screen.others)]
    for win, text in texts:
        for line in str(text or "")[:MAX_CHARS].splitlines():
            line = " ".join(line.translate(_BRACKETS).split())[:LINE_CHARS].strip()
            if len(_LETTER_RE.findall(line)) < 2:
                continue
            key = line.casefold()
            if key in seen:
                continue
            seen.add(key)
            out.append((win, line))
    return out


def select_lines(lines: list[tuple[int, str]], terms: Iterable[str], limit: int) -> str:
    """The prompt's screen text: ``lines`` joined by " | ", at most ``limit`` characters. When everything does not
    fit: first the lines holding a matched term (``terms``), then the dictated-into window from its end (the newest
    messages, the code around the cursor), then the other windows in front-to-back order, each from its end. Chosen
    lines keep their screen order."""
    if limit <= 0 or not lines:
        return ""
    sep = 3
    if sum(len(l) for _w, l in lines) + sep * (len(lines) - 1) <= limit:
        return " | ".join(l for _w, l in lines)
    chosen: set = set()
    used = -sep
    low_terms = [t.lower() for t in terms if t]

    def take(i: int) -> None:
        nonlocal used
        n = len(lines[i][1]) + sep
        if i not in chosen and used + n <= limit:
            chosen.add(i)
            used += n

    for i, (_w, l) in enumerate(lines):
        if low_terms and any(t in l.lower() for t in low_terms):
            take(i)
    for win in sorted({w for w, _l in lines}):
        for i in range(len(lines) - 1, -1, -1):
            if lines[i][0] == win:
                take(i)
    return " | ".join(lines[i][1] for i in sorted(chosen))


# ----------------------------------------------------------------------------- one dictation's grab
class Grab:
    """One dictation's screen read. The reader thread ``publish``es once; the pipeline / stream session then asks
    for matches and the prompt text while that dictation runs. The text is kept (in memory, as cleaned lines) only
    until the dictation ends: ``cancel()`` drops it; a grab is never used by a later dictation."""

    def __init__(self, hwnd: int = 0):
        self.hwnd = hwnd
        self.t0 = time.perf_counter()
        self.source = "none"            # what was read: "uia", "uia+ocr", "ocr (uia busy)", ... (log only)
        self.chars = 0
        self.windows = 0
        self.ms = 0
        self.used: Optional[tuple[str, int, int, int]] = None   # (source, chars, ms, windows) when matched
        self.cancelled = False
        self._cands: Optional[Candidates] = None
        self._lines: Optional[list[tuple[int, str]]] = None
        self._lock = threading.Lock()
        self._done = threading.Event()

    def ready(self) -> bool:
        return self._done.is_set()

    done = ready

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` s for the read. True when it is done."""
        return self._done.wait(max(0.0, timeout))

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            self._cands = None
            self._lines = None
        self._done.set()

    def publish(self, screen: Optional[ScreenText], note: str = "") -> None:
        """Store what was read (candidate terms + cleaned lines). The first call wins; never raises."""
        cands = lines = None
        if screen is not None and screen.chars and not self.cancelled:
            try:
                cands = Candidates(screen)
                lines = screen_lines(screen)
            except Exception:
                log.exception("screen context: could not use the screen text")
                cands = lines = None
        with self._lock:
            if self._done.is_set():
                return
            if not self.cancelled:
                self._cands, self._lines = cands, lines
                if screen is not None:
                    self.chars = screen.chars
                    self.windows = (1 if (screen.uia or screen.ocr) else 0) + sum(1 for t in screen.others if t)
                    self.source = ("uia+ocr" if screen.ocr and screen.uia.strip() else
                                   "ocr" if screen.ocr else "uia" if screen.uia else "none")
                self.source += f" ({note})" if note else ""
                self.ms = int((time.perf_counter() - self.t0) * 1000)
            self._done.set()
        screen = None

    finish = publish

    def candidates(self) -> Optional[Candidates]:
        with self._lock:
            return None if (self.cancelled or not self._done.is_set()) else self._cands

    def matches(self, raw: str, user_vocab: Iterable[str] = (), limit: int = TERM_LIMIT) -> list[Match]:
        """Screen terms the transcript ``raw`` seems to have misheard; [] when not read (yet). Never raises."""
        try:
            with self._lock:
                c = None if (self.cancelled or not self._done.is_set()) else self._cands
                if self._done.is_set() and not self.cancelled:
                    self.used = (self.source, self.chars, self.ms, self.windows)
            if not c:
                return []
            return find_matches(raw, c, user_vocab, limit)
        except Exception:
            log.exception("screen context: matching failed")
            return []

    def terms(self, raw: str, user_vocab: Iterable[str] = (), limit: int = TERM_LIMIT) -> list[str]:
        return [m.term for m in self.matches(raw, user_vocab, limit)]

    def prompt_text(self, terms: Iterable[str] = (), limit: int = 6000) -> str:
        """The screen text for the cleanup prompt, at most ``limit`` characters (select_lines); "" when not read
        (yet) or cancelled. Never raises."""
        try:
            with self._lock:
                lines = None if (self.cancelled or not self._done.is_set()) else self._lines
            return select_lines(lines or [], terms, int(limit))
        except Exception:
            log.exception("screen context: prompt text failed")
            return ""


# ----------------------------------------------------------------------------- Windows: UI Automation
def window_text(ctx, hwnd: int, cap: int = MAX_CHARS, focused: bool = True) -> str:
    """Runs on a uia.UiaThread: visible text of the focused document inside ``hwnd`` (else the window's first
    document), plus the window's text elements when that is short. ``focused=False`` (a window the user is not
    typing in): the window's first document only. Plain str out; COM objects stay here."""
    from . import uia
    U, auto = ctx.U, ctx.uia
    from ctypes import wintypes
    root = auto.ElementFromHandle(wintypes.HWND(hwnd))
    pid = int(root.CurrentProcessId)
    doc = None
    try:
        foc = auto.GetFocusedElement() if focused else None
        if foc is not None and int(foc.CurrentProcessId) == pid:
            doc = uia.document_of(U, ctx.walker, foc, include_self=True)
    except Exception:
        doc = None
    if doc is None:
        try:
            cond = auto.CreatePropertyCondition(U.UIA_ControlTypePropertyId, U.UIA_DocumentControlTypeId)
            doc = root.FindFirst(U.TreeScope_Descendants, cond)
        except Exception:
            doc = None
    text = ""
    if doc is not None:
        try:
            p = doc.GetCurrentPattern(U.UIA_TextPatternId)
            tp = p.QueryInterface(U.IUIAutomationTextPattern) if p else None
            if tp is not None:
                text = uia.visible_ranges_text(tp, cap)
        except Exception as e:
            log.debug("screen context: visible ranges failed (%s)", type(e).__name__)
    if len(text.strip()) < UIA_ENOUGH_CHARS:
        try:
            names = uia.names_text(U, auto, hwnd, cap)
            text = (text + "\n" + names) if text.strip() else names
        except Exception as e:
            log.debug("screen context: names failed (%s)", type(e).__name__)
    return text[:cap]


# ----------------------------------------------------------------------------- Windows: capture + OCR
def capture_window(hwnd: int) -> Optional[tuple[bytes, int, int]]:
    """(BGRA pixels, width, height) of the screen area the window covers, in physical pixels; None when it cannot
    be captured (minimized, off screen, tiny). Call on the OCR thread (it sets that thread's DPI awareness)."""
    import ctypes
    from ctypes import wintypes
    # private library objects: the prototypes set below must not leak into other modules' ctypes.windll.* calls
    user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    try:
        user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))     # per-monitor v2: physical coordinates
    except Exception:
        pass
    if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    try:
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), 9, ctypes.byref(rect),
                                                        ctypes.sizeof(rect))   # DWMWA_EXTENDED_FRAME_BOUNDS
        if hr != 0:
            raise OSError(hr)
    except Exception:
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
    # clip to the virtual screen (signed: monitors left of / above the primary have negative coordinates)
    vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
    vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
    x0, y0 = max(int(rect.left), vx), max(int(rect.top), vy)
    x1, y1 = min(int(rect.right), vx + vw), min(int(rect.bottom), vy + vh)
    w, h = x1 - x0, y1 - y0
    if w < 40 or h < 20:
        return None

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                    ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD)]

    # every handle argument is declared: a 64-bit handle passed without argtypes raises "int too long to convert"
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HDC,
                             ctypes.c_int, ctypes.c_int, wintypes.DWORD]
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                                ctypes.c_void_p, wintypes.UINT]
    user32.GetDC.restype = wintypes.HDC
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    screen = user32.GetDC(None)
    if not screen:
        return None
    mem = bmp = old = None
    try:
        mem = gdi32.CreateCompatibleDC(screen)
        bmp = gdi32.CreateCompatibleBitmap(screen, w, h)
        if not mem or not bmp:
            return None
        old = gdi32.SelectObject(mem, bmp)
        # SRCCOPY only: CAPTUREBLT makes the mouse pointer flicker, and with desktop composition (always on since
        # Windows 8) the screen DC already holds the composed image
        if not gdi32.BitBlt(mem, 0, 0, w, h, screen, x0, y0, 0x00CC0020):
            return None
        bi = BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bi.biWidth, bi.biHeight, bi.biPlanes, bi.biBitCount = w, -h, 1, 32      # negative: top-down rows
        data = bytearray(w * h * 4)
        gdi32.SelectObject(mem, old)
        old = None
        view = (ctypes.c_char * len(data)).from_buffer(data)     # GetDIBits writes straight into ``data``
        try:
            if gdi32.GetDIBits(mem, bmp, 0, h, view, ctypes.byref(bi), 0) != h:
                return None
        finally:
            del view
        data[3::4] = b"\xff" * (w * h)      # opaque (GDI leaves alpha undefined)
        return bytes(data), w, h
    finally:
        if old is not None:
            gdi32.SelectObject(mem, old)
        if bmp:
            gdi32.DeleteObject(bmp)
        if mem:
            gdi32.DeleteDC(mem)
        user32.ReleaseDC(None, screen)


def downscale(data: bytes, w: int, h: int, max_w: int) -> tuple[bytes, int, int]:
    """Box-filter BGRA ``data`` down by a whole factor so the width is at most ``max_w``."""
    if w <= max_w:
        return data, w, h
    import numpy as np
    f = -(-w // max_w)
    nw, nh = w // f, h // f
    a = np.frombuffer(data, np.uint8).reshape(h, w, 4)[:nh * f, :nw * f]
    a = a.reshape(nh, f, nw, f, 4).mean(axis=(1, 3)).astype(np.uint8)
    return a.tobytes(), nw, nh


class OcrWorker:
    """One long-lived thread that captures a window and runs Windows OCR on it, one window at a time. winrt is
    imported there and the thread never touches comtypes / pythoncom (its COM apartment must stay MTA). pywinrt
    releases the GIL while OCR runs (measured: Python threads stall ~2 ms during a 4K OCR, same as idle)."""

    def __init__(self, engine_factory: Optional[Callable[[], Any]] = None,
                 capture: Callable[[int], Optional[tuple[bytes, int, int]]] = capture_window):
        self._engine_factory = engine_factory or self._make_engine
        self._capture = capture
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._busy = False
        self.unavailable: Optional[str] = None     # set once when OCR cannot work (logged once)

    def read(self, hwnd: int, timeout: float, cancelled: Callable[[], bool] = lambda: False) -> str:
        """Capture window ``hwnd`` now and OCR it; "" when OCR is unavailable, still busy with an earlier window,
        too slow (``timeout`` s) or ``cancelled()``. The image never leaves the OCR thread."""
        with self._lock:
            if self.unavailable is not None or self._busy:
                return ""
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="screen-ocr", daemon=True)
                self._thread.start()
            self._busy = True
        box: dict = {"done": threading.Event()}
        self._q.put((hwnd, box))
        t_end = time.perf_counter() + timeout
        while not box["done"].wait(0.05):
            if cancelled() or time.perf_counter() >= t_end:
                box["abandoned"] = True
                return ""
        return str(box.get("value") or "")

    @staticmethod
    def _make_engine():
        return WinOcrEngine()

    def _ocr(self, eng, hwnd: int, box: dict) -> str:
        img = self._capture(hwnd)
        if not img or box.get("abandoned"):
            return ""
        data, w, h = img
        img = None
        limit = OCR_MAX_WIDTH
        try:
            limit = min(limit, int(eng.max_dim))
        except Exception:
            pass
        data, w, h = downscale(data, w, h, limit)
        if h > limit:
            return ""
        return eng.recognize(data, w, h)

    def _run(self) -> None:
        try:
            eng = self._engine_factory()
        except Exception as e:
            eng = None
            why = f"{type(e).__name__}: {str(e)[:120]}"
            with self._lock:
                self.unavailable = why
            log.info("screen context: OCR unavailable (%s); UI Automation text only", why)
        while True:
            hwnd, box = self._q.get()
            try:
                if eng is not None and not box.get("abandoned"):     # nobody waits for it any more: skip
                    text = self._ocr(eng, hwnd, box)
                    if not box.get("abandoned"):
                        box["value"] = text
            except Exception as e:
                log.debug("screen context: OCR failed (%s)", type(e).__name__)
            finally:
                with self._lock:
                    self._busy = False
                box["done"].set()
                box = text = None


class WinOcrEngine:
    """Windows.Media.Ocr through pywinrt 3.x. Create and use on the OCR thread only."""

    def __init__(self):
        # winrt ships an older msvcp140.dll (14.29) than Qt (14.44); whichever loads first serves the whole process,
        # and Qt crashes on the old one. The app has Qt loaded long before this; make sure of it anyway.
        import PySide6.QtCore  # noqa: F401
        import winrt.runtime as rt
        try:
            rt.init_apartment(rt.MTA)
        except Exception:
            pass        # already initialised on this thread
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        self._SoftwareBitmap, self._BGRA8 = SoftwareBitmap, BitmapPixelFormat.BGRA8
        self._engine = OcrEngine.try_create_from_user_profile_languages()
        if self._engine is None:
            raise RuntimeError("no OCR language installed")
        self.max_dim = int(OcrEngine.max_image_dimension)

    def recognize(self, data: bytes, w: int, h: int) -> str:
        bmp = self._SoftwareBitmap.create_copy_from_buffer(data, self._BGRA8, w, h)
        try:
            res = self._engine.recognize_async(bmp).get()
            return "\n".join(line.text for line in res.lines)
        finally:
            try:
                bmp.close()
            except Exception:
                pass


# ----------------------------------------------------------------------------- Windows: other visible windows
_SHELL_CLASSES = frozenset({"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "NotifyIconOverflowWindow",
                            "Windows.UI.Core.CoreWindow", "XamlExplorerHostIslandWindow", "TopLevelWindowForOverflowXamlIsland"})


def visible_windows(fg: int, skip: Optional[Callable[[str, str], bool]] = None,
                    limit: int = OTHER_WINDOWS) -> list[int]:
    """Top-level windows other than ``fg`` that the user can actually see, front to back: shown, not minimized, not
    cloaked (other virtual desktops, suspended apps), with a title, and not completely covered by the windows in
    front of them. LocalFlow's own windows, the taskbar / desktop and tool windows are left out, and so is any
    window ``skip(exe, title)`` refuses (private browser windows, excluded apps). Plain ctypes; never raises."""
    import ctypes
    import os
    from ctypes import wintypes
    out: list[int] = []
    try:
        user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
        k32, dwm = ctypes.WinDLL("kernel32"), ctypes.WinDLL("dwmapi")
        H = wintypes.HWND
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, H, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
        for name in ("IsWindowVisible", "IsIconic"):
            getattr(user32, name).argtypes = [H]
        user32.GetWindowLongW.argtypes = [H, ctypes.c_int]
        user32.GetWindowLongW.restype = ctypes.c_long
        user32.GetWindowTextW.argtypes = [H, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.argtypes = [H, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowThreadProcessId.argtypes = [H, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowRect.argtypes = [H, ctypes.POINTER(wintypes.RECT)]
        dwm.DwmGetWindowAttribute.argtypes = [H, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        gdi32.CreateRectRgn.restype = wintypes.HRGN
        gdi32.CreateRectRgn.argtypes = [ctypes.c_int] * 4
        gdi32.CombineRgn.argtypes = [wintypes.HRGN, wintypes.HRGN, wintypes.HRGN, ctypes.c_int]
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        order: list[int] = []
        cb = enum_proc(lambda h, _l: (order.append(int(h or 0)), True)[1])
        user32.EnumWindows(cb, 0)
        own = os.getpid()

        def rect_of(h: int):
            r = wintypes.RECT()
            if dwm.DwmGetWindowAttribute(h, 9, ctypes.byref(r), ctypes.sizeof(r)) != 0 and \
                    not user32.GetWindowRect(h, ctypes.byref(r)):
                return None
            return r if r.right - r.left > 0 and r.bottom - r.top > 0 else None

        def exe_of(pid: int) -> str:
            hp = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
            if not hp:
                return ""
            try:
                buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
                return os.path.basename(buf.value) if k32.QueryFullProcessImageNameW(hp, 0, buf, ctypes.byref(n)) \
                    else ""
            finally:
                k32.CloseHandle(hp)

        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
        vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
        covered = gdi32.CreateRectRgn(0, 0, 0, 0)
        desk = gdi32.CreateRectRgn(vx, vy, vx + vw, vy + vh)
        try:
            for h in order:
                if len(out) >= limit:
                    break
                if not h or not user32.IsWindowVisible(h) or user32.IsIconic(h):
                    continue
                cloaked = wintypes.DWORD()
                if dwm.DwmGetWindowAttribute(h, 14, ctypes.byref(cloaked), 4) == 0 and cloaked.value:
                    continue                                    # DWMWA_CLOAKED
                ex = user32.GetWindowLongW(h, -20) & 0xFFFFFFFF  # GWL_EXSTYLE
                if ex & 0x20:                                   # WS_EX_TRANSPARENT: click-through overlay, covers nothing
                    continue
                r = rect_of(h)
                if r is None:
                    continue
                rgn = gdi32.CreateRectRgn(r.left, r.top, r.right, r.bottom)
                try:
                    if h != fg:
                        cls = ctypes.create_unicode_buffer(256)
                        user32.GetClassNameW(h, cls, 256)
                        title = ctypes.create_unicode_buffer(512)
                        user32.GetWindowTextW(h, title, 512)
                        pid = wintypes.DWORD()
                        user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
                        if (title.value.strip() and cls.value not in _SHELL_CLASSES and not ex & 0x80   # TOOLWINDOW
                                and not ex & 0x08000000 and pid.value != own):                         # NOACTIVATE
                            part = gdi32.CreateRectRgn(0, 0, 0, 0)
                            try:
                                gdi32.CombineRgn(part, rgn, covered, 4)                 # RGN_DIFF
                                seen = gdi32.CombineRgn(part, part, desk, 1) > 1        # RGN_AND: not NULLREGION
                            finally:
                                gdi32.DeleteObject(part)
                            if seen and not (skip and skip(exe_of(pid.value), title.value)):
                                out.append(h)
                    gdi32.CombineRgn(covered, covered, rgn, 2)       # RGN_OR
                finally:
                    gdi32.DeleteObject(rgn)
        finally:
            gdi32.DeleteObject(covered)
            gdi32.DeleteObject(desk)
    except Exception as e:
        log.debug("screen context: window list failed (%s)", type(e).__name__)
    return out


# ----------------------------------------------------------------------------- the reader
class ScreenReader:
    """Starts grabs; ``grab()`` only starts a thread (safe on the controller thread). Each grab runs on its own short
    thread (a few seconds at most):
      1. UI Automation reads the dictated-into window on the screen-uia thread (up to UIA_BUDGET_S), then, when
         asked, other visible windows (for OTHERS_BUDGET_S more at most);
      2. only when that window gave little text (terminals, Spotify), the UI Automation read timed out or the
         screen-uia thread was still busy with an earlier read, the window is captured and OCR'd (``ocr=True``).
    No screenshot is taken when UI Automation has the text."""

    def __init__(self, uia_thread=None, ocr: Optional[OcrWorker] = None,
                 window_reader: Callable[..., str] = window_text,
                 window_lister: Callable[..., list] = visible_windows):
        self._uia = uia_thread
        self._ocr = ocr
        self._window_reader = window_reader
        self._window_lister = window_lister
        self._lock = threading.Lock()

    def _uia_thread(self):
        with self._lock:
            if self._uia is None:
                from . import uia
                self._uia = uia.UiaThread("screen-uia", uia_timeout_ms=UIA_TIMEOUT_MS)
            return self._uia

    def _ocr_worker(self) -> OcrWorker:
        with self._lock:
            if self._ocr is None:
                self._ocr = OcrWorker()
            return self._ocr

    def grab(self, hwnd: int, ocr: bool = True, others: bool = False,
             skip: Optional[Callable[[str, str], bool]] = None) -> Optional[Grab]:
        """Start reading window ``hwnd`` (and, with ``others``, the other visible windows ``skip(exe, title)``
        allows). Never raises or blocks; None when it could not be started."""
        try:
            g = Grab(int(hwnd or 0))
            if not g.hwnd:
                return None
            threading.Thread(target=self._run, args=(g, bool(ocr), bool(others), skip), name="screen-grab",
                             daemon=True).start()
            return g
        except Exception:
            log.exception("screen context: could not start a read")
            return None

    def _run(self, g: Grab, ocr: bool, others: bool, skip) -> None:
        try:
            self._read(g, ocr, others, skip)
        except Exception:
            log.exception("screen context: read failed")
        finally:
            g.publish(None)     # no-op when already published

    def _uia_job(self, hwnd: int, others: bool, skip, state: dict):
        """The UI Automation read (runs on the screen-uia thread). Writes into ``state`` as it goes so the grab can
        take the dictated-into window's text as soon as it is there; stops between windows when told to."""
        def job(ctx):
            state["fg"] = self._window_reader(ctx, hwnd, MAX_CHARS)
            state["fg_done"].set()
            if not others or state["stop"]:
                return
            total = 0
            for h in self._window_lister(hwnd, skip):
                if state["stop"] or total >= 2 * MAX_CHARS:
                    break
                try:
                    t = self._window_reader(ctx, h, MAX_CHARS, focused=False)
                except Exception as e:
                    log.debug("screen context: other window failed (%s)", type(e).__name__)
                    continue
                if t.strip() and not state["stop"]:
                    state["others"].append(t)
                    total += len(t)
        return job

    def _read(self, g: Grab, ocr: bool, others: bool, skip) -> None:
        state: dict = {"fg": "", "fg_done": threading.Event(), "others": [], "stop": False}
        box = None
        try:
            box = self._uia_thread().start(self._uia_job(g.hwnd, others, skip, state))
        except Exception as e:
            log.debug("screen context: UI Automation unavailable (%s)", type(e).__name__)
        note = ""
        try:
            if box is None:
                note = "uia busy"           # an earlier dictation's read still runs
            elif not _wait(state["fg_done"], g, g.t0 + UIA_BUDGET_S, box):
                if g.cancelled:
                    return
                note = "uia timed out" if not box["done"].is_set() else "uia failed"
            elif others:
                _wait(box["done"], g, min(g.t0 + UIA_BUDGET_S, time.perf_counter() + OTHERS_BUDGET_S))
        finally:
            state["stop"] = True
            if box is not None and not box["done"].is_set():
                box["abandoned"] = True
        if g.cancelled:
            return
        fg = str(state["fg"] or "")[:MAX_CHARS]
        extra = tuple(str(t)[:MAX_CHARS] for t in list(state["others"]))
        state = None
        text = ""
        if ocr and len(fg.strip()) < UIA_ENOUGH_CHARS:
            text = self._ocr_worker().read(g.hwnd, OCR_BUDGET_S, lambda: g.cancelled)[:MAX_CHARS]
            if not text and note:
                note += ", no ocr text"
        g.publish(ScreenText(uia=fg, ocr=text, others=extra), note)


def _wait(ev: threading.Event, g: Grab, deadline: float, box: Optional[dict] = None) -> bool:
    """Wait for ``ev`` until ``deadline`` (perf_counter), in short slices so a cancelled grab stops at once, and
    stop early when the UI Automation job ended without setting it (failed). True when ``ev`` is set."""
    while not ev.wait(0.05):
        if g.cancelled or time.perf_counter() >= deadline or (box is not None and box["done"].is_set()):
            return ev.is_set()
    return True
