"""Learn from the user's corrections after a dictation.

After a dictation is pasted into a text box, a background thread reads that box once a second for learning.watch_s
seconds and compares the pasted words with what the box holds once the user stops editing. A word or short phrase
replaced by a similar-looking or same-sounding one ("Jon" -> "John", "pie torch" -> "PyTorch", "iphone" -> "iPhone")
is a mishearing fix: it goes into learning.corrections, and later dictations show it to the cleanup model
([corrections: ...]), to Whisper (hotwords) and to keep_words. Content edits (other words, numbers, grammar,
rewrites, deleting the dictation) are not learned.

The box is read with autocomplete's UiaReader (its own instance, on this module's own thread; never uia.shared(),
which fieldprobe needs before every insert). Never logs text, only counts, reasons and timings.
"""
from __future__ import annotations

import difflib
import logging
import queue
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Optional

from . import keepwords, logsetup

log = logging.getLogger(__name__)

POLL_S = 1.0                # one read of the box per second while watching
QUICK_POLL_S = 0.4          # sooner after a read that changed: a fix counts once it stays this long
SETTLE_S = 0.3              # first read (the baseline) this long after the paste
WINDOW_PAD = 500            # chars read around the caret on top of the dictation's length
WINDOW_CAP = 8000
MAX_STORED = 200            # learned corrections kept in config.json (least used, oldest dropped)
MAX_WORDS = 3               # a correction replaces at most this many words with at most this many
MAX_WORD_CHARS = 40
MAX_EDITS = 3               # more replaced stretches in one dictation = a rewrite, nothing is learned
REWRITE_SHARE = 0.4         # more of the dictation's words changed than this = a rewrite
SIMILAR = 0.5               # letter similarity (difflib ratio) that counts as a misspelling / mishearing

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿￼"), None)
_SPACES = str.maketrans({" ": " ", " ": " ", " ": " ", "\t": " ", "\r": "\n"})
_CURLY = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
_EDGE_RE = re.compile(r"^\W+|\W+$")
_SENT_END_RE = re.compile(r"[.!?…:][\"'”’)\]]*$")
_BAD_CHARS = set("[](){}<>;,|=\\")          # would break the "[corrections: a -> b; c -> d]" line


# ----------------------------------------------------------------------------- words
@dataclass(frozen=True)
class Tok:
    key: str            # the word without the punctuation around it (case kept)
    start: bool         # starts a sentence (after . ! ? : or a line break, or at the start of the box)
    end: int = 0        # offset just past the word in the normalized text


def normalize(text: str) -> str:
    """No-break / thin spaces, tabs and CR as plain whitespace, zero-width characters and U+FFFC dropped, curly
    quotes straight."""
    t = (text or "").replace("\r\n", "\n")
    return t.translate(_ZERO_WIDTH).translate(_SPACES).translate(_CURLY)


def tokens(text: str, at_start: bool = True) -> list[Tok]:
    """Words of ``text`` (already normalized or not); bare punctuation ("-", "...") is not a word."""
    norm = normalize(text)
    out: list[Tok] = []
    start, prev = at_start, 0
    for m in re.finditer(r"\S+", norm):
        if "\n" in norm[prev:m.start()]:
            start = True
        prev = m.end()
        s = m.group(0)
        key = _EDGE_RE.sub("", s)
        ends = bool(_SENT_END_RE.search(s))
        if key:
            out.append(Tok(key, start, m.end()))
            start = ends
        else:
            start = start or ends
    return out


def window_tokens(before: str, after: str, before_chars: int, after_chars: int) -> tuple[list[Tok], int]:
    """Words of the text read around the caret, and how many of them lie before the caret. A word cut by a window
    edge (the read stopped there, the box goes on) is dropped."""
    nb = normalize(before)
    cut_head = len(before or "") >= before_chars
    cut_tail = len(after or "") >= after_chars
    toks = tokens(nb + normalize(after), at_start=not cut_head)
    caret = len(nb)
    n_before = sum(1 for t in toks if t.end <= caret)
    if cut_head and toks:
        toks = toks[1:]
        n_before = max(0, n_before - 1)
    if cut_tail and toks and toks[-1].end > caret:
        toks = toks[:-1]
    return toks, n_before


def locate(toks: list[Tok], caret_idx: int, text: str) -> Optional[tuple[int, int]]:
    """Token range of the pasted ``text`` in ``toks``: the occurrence ending nearest the caret (a tie goes to the
    later one). None if it is not there (the app changed it, or the read missed it). Case-insensitive, since some
    editors capitalize a pasted sentence."""
    want = [t.key.casefold() for t in tokens(text)]
    n = len(want)
    if not n:
        return None
    keys = [t.key.casefold() for t in toks]
    hits = [i for i in range(len(keys) - n + 1) if keys[i:i + n] == want]
    if not hits:
        return None
    i = min(hits, key=lambda h: (abs(h + n - caret_idx), -h))
    return i, i + n


# ----------------------------------------------------------------------------- what changed
def span_edits(base: list[Tok], span: tuple[int, int], last: list[Tok]) -> list[tuple[str, int, int, int, int]]:
    """Opcodes (difflib, word level, whole window) of base -> last that touch the pasted words. Words typed right
    before or after the dictation (an insert at its edge) are not an edit of it."""
    s0, s1 = span
    a = [t.key for t in base]
    b = [t.key for t in last]
    out = []
    for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        tag, i1, i2 = op[0], op[1], op[2]
        if tag == "equal":
            continue
        if tag == "insert":
            if s0 < i1 < s1:
                out.append(op)
        elif i1 < s1 and i2 > s0:
            out.append(op)
    return out


def edit_signature(base: list[Tok], span: tuple[int, int], last: list[Tok]) -> tuple:
    """What the user did to the pasted words, comparable between two reads (the window around the caret moves,
    so the new words count, not their positions in the window)."""
    return tuple((tag, i1, i2, tuple(t.key for t in last[j1:j2]))
                 for tag, i1, i2, j1, j2 in span_edits(base, span, last))


def span_kept(base: list[Tok], span: tuple[int, int], last: list[Tok]) -> int:
    """How many of the pasted words are still there (0 = the dictation is gone: sent, cleared, retyped)."""
    s0, s1 = span
    sm = difflib.SequenceMatcher(None, [t.key for t in base], [t.key for t in last], autojunk=False)
    return sum(max(0, min(i + n, s1) - max(i, s0)) for i, _j, n in sm.get_matching_blocks())


def _grammar_ending(short: str, long: str) -> bool:
    """``long`` is ``short`` plus an ending that changes the grammar: update -> updated, late -> later."""
    return short.endswith("e") and long[:-1] == short and long[-1] in "drn"


def _alnum(s: str) -> str:
    return re.sub(r"\W", "", s)


def pair_problem(old: list[Tok], new: list[Tok]) -> str:
    """Why replacing the words ``old`` by ``new`` is not a mishearing / spelling fix worth learning ('' = it is)."""
    f = " ".join(t.key for t in old)
    t = " ".join(t.key for t in new)
    if any(ch.isdigit() for ch in f + t):
        return "digits"
    if any(ch in _BAD_CHARS for ch in f + t) or "->" in f + t:
        return "symbols"
    if any(len(x.key) > MAX_WORD_CHARS for x in old + new):
        return "long word"
    fa, ta = _alnum(f), _alnum(t)
    if not fa or not ta or fa == ta:
        return "punctuation"
    fl, tl = fa.lower(), ta.lower()
    if fl == tl:
        # case only: "iphone" -> "iPhone" is a preference; a first capital at a sentence start says nothing
        if (old[0].start or new[0].start) and f[1:] == t[1:]:
            return "sentence start"
        return ""
    if len(old) == 1 and len(new) == 1 and keepwords._pair_ok(fl, tl):
        return "grammar"            # their / there, is / are, file / files: not a mishearing to remember
    if fl in tl or tl in fl:
        if ("'" in f) != ("'" in t):
            return "grammar"        # won -> won't
        short, long = (fl, tl) if len(fl) < len(tl) else (tl, fl)
        if len(long) - len(short) > 1 or _grammar_ending(short, long):
            return "contains"       # "Jon" -> "Jonathan", "move" -> "moved": an edit ("Sara" -> "Sarah" is a fix)
    if all(w.lower() in keepwords._STOP for w in f.split()) or all(w.lower() in keepwords._STOP for w in t.split()):
        return "common word"        # "them" -> "then": a content edit far more often than a mishearing
    sk = keepwords.sound_skeleton(f.split())
    if len(sk) >= 2 and sk == keepwords.sound_skeleton(t.split()):
        return ""
    if difflib.SequenceMatcher(None, fl, tl).ratio() >= SIMILAR:
        return ""
    return "not similar"


def extract_corrections(base: list[Tok], span: tuple[int, int],
                        last: list[Tok]) -> tuple[list[tuple[str, str]], Counter]:
    """(learned (from, to) pairs, Counter of why other edits were skipped) for the pasted words ``base[span]`` and
    the box as it is now (``last``)."""
    s0, s1 = span
    n = s1 - s0
    skipped: Counter = Counter()
    edits = span_edits(base, span, last)
    changed = replaces = 0
    cands = []
    for tag, i1, i2, j1, j2 in edits:
        in_span = max(0, min(i2, s1) - max(i1, s0))
        changed += max(in_span, j2 - j1) if tag != "delete" else in_span
        if tag != "replace":
            continue
        replaces += 1
        if i1 < s0 or i2 > s1:
            skipped["edge"] += 1
        elif i2 - i1 > MAX_WORDS or j2 - j1 > MAX_WORDS:
            skipped["too many words"] += 1
        else:
            cands.append((base[i1:i2], last[j1:j2]))
    if replaces > MAX_EDITS or changed > max(1.0, REWRITE_SHARE * n):
        return [], Counter({"rewrite": 1})
    pairs: list[tuple[str, str]] = []
    for old, new in cands:
        why = pair_problem(old, new)
        if why:
            skipped[why] += 1
            continue
        p = (" ".join(t.key for t in old), " ".join(t.key for t in new))
        if p not in pairs:
            pairs.append(p)
    return pairs, skipped


# ----------------------------------------------------------------------------- store (config "learning")
def _valid(e: Any) -> bool:
    return (isinstance(e, dict) and isinstance(e.get("from"), str) and isinstance(e.get("to"), str)
            and bool(e["from"].strip()) and bool(e["to"].strip()) and e["from"] != e["to"])


def _count(e: dict) -> int:
    try:
        return max(1, int(e.get("count", 1)))
    except (TypeError, ValueError):
        return 1


def _ranked(entries: Any) -> list[dict]:
    """Valid entries, most used first, then most recent."""
    out = [dict(e) for e in (entries if isinstance(entries, list) else []) if _valid(e)]
    out.sort(key=lambda e: (_count(e), str(e.get("last", ""))), reverse=True)
    return out


def merge(entries: Any, pairs: list[tuple[str, str]], now: str, cap: int = MAX_STORED) -> list[dict]:
    """``entries`` (learning.corrections) with ``pairs`` learned at ``now``: a known pair counts up, a new fix for
    a known word replaces the old one, a fix that undoes a learned one ("John" back to "Jon") forgets it."""
    out = _ranked(entries)
    for f, t in pairs:
        rev = next((e for e in out if e["from"] == t and e["to"] == f), None)
        if rev is not None:
            out.remove(rev)
            continue
        cur = next((e for e in out if e["from"] == f), None)
        if cur is None:
            out.append({"from": f, "to": t, "count": 1, "last": now})
        elif cur["to"] == t:
            cur["count"] = _count(cur) + 1
            cur["last"] = now
        else:
            cur.update(to=t, count=1, last=now)
    return _ranked(out)[:cap]


def _section(data: dict) -> dict:
    sec = data.get("learning")
    if not isinstance(sec, dict):
        sec = data["learning"] = {}
    return sec


def store(cfg, pairs: list[tuple[str, str]], now: Optional[str] = None) -> None:
    """Add learned pairs to the config (read-modify-write under the config lock)."""
    stamp = now or time.strftime("%Y-%m-%dT%H:%M:%S")

    def fn(data: dict) -> None:
        sec = _section(data)
        sec["corrections"] = merge(sec.get("corrections"), pairs, stamp)
    cfg.mutate(fn)


def remove(cfg, keys) -> None:
    """Forget the (from, to) pairs in ``keys`` (Settings > Dictionary > Remove selected)."""
    drop = {tuple(k) for k in keys}

    def fn(data: dict) -> None:
        sec = _section(data)
        sec["corrections"] = [e for e in _ranked(sec.get("corrections")) if (e["from"], e["to"]) not in drop]
    cfg.mutate(fn)


def clear(cfg) -> None:
    cfg.mutate(lambda data: _section(data).__setitem__("corrections", []))


def stored(cfg) -> list[dict]:
    """Every learned correction, most used first (for Settings)."""
    return _ranked(cfg.get("learning.corrections", []))


def prompt_pairs(cfg) -> list[tuple[str, str]]:
    """The learned (from, to) pairs later dictations use: the learning.max_prompt most used, none while learning is
    off."""
    if not cfg.get("learning.enabled", True):
        return []
    try:
        n = max(0, int(cfg.get("learning.max_prompt", 20)))
    except (TypeError, ValueError):
        n = 20
    return [(e["from"], e["to"]) for e in _ranked(cfg.get("learning.corrections", []))[:n]]


def learned_words(cfg) -> list[str]:
    """The right-hand sides of prompt_pairs(), once each."""
    out: list[str] = []
    for _f, t in prompt_pairs(cfg):
        if t not in out:
            out.append(t)
    return out


def hotwords(cfg, words: list[str]) -> list[str]:
    """Whisper hotwords: the user's dictionary words, then the learned words not already among them."""
    seen = {w.casefold() for w in words}
    extra = [w for w in learned_words(cfg) if w.casefold() not in seen]
    return list(words) + extra


# ----------------------------------------------------------------------------- one watch
def field_problem(fld, why: str) -> str:
    """Why the box read at the baseline can't be watched ('' = it can)."""
    if fld is None:
        return why or "no field"
    if fld.password:
        return "password"
    if not fld.editable:
        return "read-only"
    if fld.multiline is False:
        return "single-line"
    return why


class Watch:
    """One dictation being watched: a baseline read, then a read per poll until the deadline, a window / focus
    change or a cancel. result() learns from the last stable read."""

    def __init__(self, text: str, hwnd: int, exe: str, start: float, watch_s: float, max_read_ms: float,
                 settle_s: float = SETTLE_S):
        self.text, self.hwnd, self.exe = text, hwnd, exe
        self.next_t = start + settle_s
        self.deadline = start + settle_s + watch_s
        self.max_read_ms = max_read_ms
        self.chars = min(len(text) + WINDOW_PAD, WINDOW_CAP)
        self.base: Optional[list[Tok]] = None
        self.span: Optional[tuple[int, int]] = None
        self.el_id: Any = None
        self.snaps: list[list[Tok]] = []
        self.sigs: list[tuple] = []         # edit_signature of each snapshot
        self.reads = 0
        self.read_ms = 0            # slowest read
        self.ended = ""             # why the polling stopped ("" = still watching)
        self.grace = False          # the next read may be slow (a fresh reader warming up)

    def step(self, reader, fg_hwnd: int, now: float, timer: Callable[[], float] = time.perf_counter) -> bool:
        """One read of the box. True = poll again."""
        if fg_hwnd != self.hwnd:
            self.ended = "left the window"
            return False
        reader.before_chars = reader.after_chars = self.chars
        t0 = timer()
        fld, why = reader.read(self.hwnd)
        ms = int((timer() - t0) * 1000)
        self.reads += 1
        self.read_ms = max(self.read_ms, ms)
        if ms > self.max_read_ms and not self.grace:
            self.ended = "slow read"      # stop reading this app; reads taken so far still count
            return False
        self.grace = False
        if self.base is None:
            bad = field_problem(fld, why)
            if bad:
                self.ended = bad
                return False
            toks, caret = window_tokens(fld.before, fld.after, self.chars, self.chars)
            span = locate(toks, caret, self.text)
            if span is None:
                self.ended = "not found"
                return False
            self.base, self.span, self.el_id, self.snaps, self.sigs = toks, span, fld.el_id, [toks], [()]
        else:
            if fld is None or fld.el_id != self.el_id:
                self.ended = "focus moved"
                return False
            if why or fld.password:
                self.ended = why or "password"
                return False
            toks = window_tokens(fld.before, fld.after, self.chars, self.chars)[0]
            self.snaps.append(toks)
            self.sigs.append(edit_signature(self.base, self.span, toks))
        if now >= self.deadline:
            self.ended = "time up"
            return False
        return True

    @property
    def changed(self) -> bool:
        """The last read differs from the one before it (the next read comes sooner)."""
        return len(self.sigs) >= 2 and self.sigs[-1] != self.sigs[-2]

    def result(self) -> tuple[list[tuple[str, str]], Counter]:
        """Learned pairs from the newest read that matches the one before it (the user stopped editing there), so
        a word still being typed ("Joh") is never learned. A settled state where most of the dictation is gone (a
        chat message sent after the fix, undo, a rewrite) is passed over for the settled state before it. A state
        read only once counts when the very next read has none of the dictation left: a fix sent right away."""
        if self.base is None or self.span is None or len(self.snaps) < 2:
            return [], Counter()
        sigs = self.sigs
        rewrite = False
        for k in range(len(sigs) - 1, 0, -1):
            if sigs[k] != sigs[k - 1] and not (sigs[k] and k + 1 < len(sigs)
                                               and span_kept(self.base, self.span, self.snaps[k + 1]) == 0):
                continue
            if not sigs[k]:
                return [], Counter({"rewrite": 1}) if rewrite else Counter()
            pairs, skipped = extract_corrections(self.base, self.span, self.snaps[k])
            if skipped.get("rewrite"):
                rewrite = True
                continue
            return pairs, skipped
        return [], Counter({"rewrite" if rewrite else "still editing": 1})


# ----------------------------------------------------------------------------- the thread
def _default_reader():
    from .autocomplete import UiaReader     # Windows only (UIA / IA2); loaded on the learner thread
    return UiaReader(WINDOW_PAD, WINDOW_PAD)


def _default_fg() -> int:
    from .uia import _fg_hwnd
    return _fg_hwnd()


def _default_excluded(exe: str, title: str, cfg) -> str:
    from .autocomplete import app_excluded, is_private_title
    pats = []
    for key in ("autocomplete.exclude_apps", "learning.exclude_apps"):
        v = cfg.get(key, [])
        pats += list(v) if isinstance(v, list) else []
    if app_excluded(exe, pats):
        return "excluded app"
    if is_private_title(title):
        return "private window"
    return ""


def _num(cfg, key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        return default


class EditLearner:
    """Watches the box each dictation went into (one at a time) on a lazily started daemon thread."""

    def __init__(self, cfg, inert: bool = False, reader_factory: Optional[Callable[[], Any]] = None,
                 fg_hwnd: Optional[Callable[[], int]] = None,
                 excluded: Optional[Callable[[str, str, Any], str]] = None,
                 clock: Callable[[], float] = time.monotonic, timer: Callable[[], float] = time.perf_counter,
                 poll_s: float = POLL_S, settle_s: float = SETTLE_S, quick_poll_s: float = QUICK_POLL_S):
        self.cfg, self.inert = cfg, inert
        self._reader_factory = reader_factory or _default_reader
        self._fg = fg_hwnd or _default_fg
        self._excluded = excluded or _default_excluded
        self._clock, self._timer = clock, timer
        self.poll_s, self.settle_s, self.quick_poll_s = poll_s, settle_s, quick_poll_s
        self._q: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.broken = False          # the text reader could not be made: no more watches this run

    def enabled(self) -> bool:
        return bool(self.cfg.get("learning.enabled", True))

    def watch(self, text: str, hwnd: int, exe: str = "", title: str = "") -> None:
        """Start watching the box ``text`` was just pasted into (window ``hwnd``). Never raises."""
        try:
            if self.inert or self.broken or not self.enabled() or not hwnd or not (text or "").strip():
                return
            why = self._excluded(exe, title, self.cfg)
            if why:
                log.info("learn: not watching (%s)", why)
                return
            job = Watch(text, hwnd, exe, self._clock(), _num(self.cfg, "learning.watch_s", 20.0),
                        _num(self.cfg, "learning.max_read_ms", 250.0), self.settle_s)
            self._ensure_thread()
            self._q.put(("watch", job))
        except Exception:
            log.exception("learn: watch failed")

    def cancel(self) -> None:
        """A new recording started: finish the current watch with what was read so far (before anything new is
        pasted, so re-dictating over a selected word is never learned)."""
        if self._thread is not None and self._thread.is_alive():
            self._q.put(("cancel", None))

    def stop(self) -> None:
        t = self._thread
        if t is not None and t.is_alive():
            self._q.put(("stop", None))
            t.join(1.0)

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="edit-learner")
                self._thread.start()

    def _run(self) -> None:
        reader = None
        job: Optional[Watch] = None
        while True:
            wait = None if job is None else max(0.0, job.next_t - self._clock())
            try:
                cmd, arg = self._q.get(timeout=wait)
            except queue.Empty:
                cmd, arg = "tick", None
            if cmd != "tick" and job is not None:
                job.ended = job.ended or ("quit" if cmd == "stop" else "next recording")
                self._finish(job)
                job = None
            if cmd == "stop":
                return
            if cmd == "watch":
                job = arg
                continue
            if cmd != "tick" or job is None:
                continue
            if reader is None:
                try:
                    reader = self._reader_factory()
                except Exception:
                    log.exception("learn: text reader unavailable - learning from edits is off until restart")
                    self.broken = True
                    return
                job.grace = True
            try:
                more = job.step(reader, self._fg(), self._clock(), self._timer)
            except Exception as e:
                job.ended, more = f"error ({type(e).__name__})", False      # reads taken so far still count
            if more:
                job.next_t = self._clock() + (self.quick_poll_s if job.changed else self.poll_s)
            else:
                self._finish(job)
                job = None

    def _finish(self, job: Watch) -> None:
        try:
            pairs, skipped = job.result()
            if pairs:
                store(self.cfg, pairs)
            span = (job.span[1] - job.span[0]) if job.span else 0
            log.info("learn: %s after %d read(s) (slowest %d ms) | app=%s | %d word(s) pasted | learned %d%s",
                     job.ended or "done", job.reads, job.read_ms, job.exe or "?", span, len(pairs),
                     (" | skipped " + ", ".join(f"{k} {v}" for k, v in sorted(skipped.items()))) if skipped else "")
            if pairs:
                logsetup.text("learn: learned %s", "; ".join(f"{a!r} -> {b!r}" for a, b in pairs))
        except Exception:
            log.exception("learn: saving corrections failed")
