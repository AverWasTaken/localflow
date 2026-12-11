"""The dictation pipeline: audio -> STT -> dictionary/snippets -> AI cleanup -> insertion -> history.

Qt-free so it can be exercised from tests and scripts.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import numpy as np

from . import learn, logsetup, screentext, styles, textproc
from .audioutil import normalize, peak_window_rms   # noqa: F401  (re-exported for older callers/tests)
from .cleanup import Cleaner
from .history import History
from .stt import Transcriber

log = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, cfg, stt: Transcriber, cleaner: Cleaner, history: Optional[History],
                 inserter: Callable[..., dict]):
        self.cfg, self.stt, self.cleaner, self.history, self.inserter = cfg, stt, cleaner, history, inserter

    def process(self, audio: np.ndarray, app_exe: str = "", app_title: str = "",
                t_release: Optional[float] = None, insert: bool = True,
                style_ctx: Optional[styles.StyleContext] = None, session=None, screen=None) -> dict:
        """Run one dictation. ``style_ctx`` is the style resolved when recording STARTED (falls back to resolving
        from app_exe/app_title). ``session`` is an optional streaming.StreamSession that has been transcribing
        while the user spoke; when it already finalized segments only the tail is transcribed here. ``screen`` is this
        dictation's screentext.Grab (cleanup.screen_context): the screen text goes into the cleanup request as spelling
        reference, and the screen terms the transcript matches may replace what was misheard."""
        t_release = t_release or time.perf_counter()
        cfg = self.cfg
        sctx = style_ctx or styles.resolve(app_exe, app_title, cfg)
        app_exe = app_exe or sctx.exe
        app_title = app_title or sctx.title
        r: dict = {"status": "ok", "raw": "", "text": "", "app": app_exe, "title": app_title, "style": sctx.style,
                   "rule": sctx.rule, "stt_ms": 0, "cleanup_ms": 0, "insert_ms": 0, "total_ms": 0, "llm": False,
                   "reason": "", "segments": 1, "streamed": False}
        dur = len(audio) / 16000.0
        r["duration_s"] = dur
        if dur < float(cfg.get("audio.min_duration_s", 0.3)):
            self._drop_session(session)
            r.update(status="discard", reason=f"too short ({dur:.2f}s)")
            return r
        if peak_window_rms(audio) < float(cfg.get("audio.silence_rms", 0.006)):
            self._drop_session(session)
            r.update(status="discard", reason="silence")
            return r
        dic = cfg.get("dictionary", {})
        words = [str(w) for w in dic.get("words", []) if str(w).strip()]    # a hand-edited number must not crash
        snippets = cfg.get("snippets", {})
        abbr = cfg.get("abbreviations", styles.DEFAULT_ABBREVIATIONS)

        streamed = None
        terms: list[str] = []
        sent = 0                    # screen text characters the cleanup request carried
        if session is not None:
            if session.n_segments > 0 and not session.failed:
                try:
                    streamed = session.finish(audio)
                except Exception:
                    log.exception("streaming finish failed - redoing as a single pass")
                    self._drop_session(session)
            else:
                self._drop_session(session)

        if streamed is not None:
            r.update(streamed=True, segments=streamed.n_segments + 1, stt_ms=streamed.tail_stt_ms,
                     stt_total_ms=streamed.stt_total_ms, cleanup_ms=streamed.cleanup_ms,
                     wait_ms=streamed.wait_ms, cleanup_bg_ms=streamed.cleanup_bg_ms, llm=streamed.llm,
                     reason=streamed.reason, merged=streamed.merged, units=streamed.units)
            raw = streamed.raw
            terms = list(getattr(streamed, "screen_terms", []) or [])
            sent = int(getattr(streamed, "screen_chars", 0) or 0)
            r["raw"] = raw
            if not raw:
                r.update(status="discard", reason="empty transcript")
                return r
            text = textproc.apply_snippets_inline(streamed.text, snippets)
            text = textproc.apply_replacements(text, dic.get("replacements", {}))
        else:
            audio = normalize(audio)
            res = self.stt.transcribe(audio, hotwords=learn.hotwords(cfg, words))
            r["stt_ms"] = r["stt_total_ms"] = res.ms
            if not res.text:
                r.update(status="discard", reason=res.dropped or "empty transcript")
                return r
            raw = res.text.strip()
            r["raw"] = raw
            raw_fixed = textproc.apply_replacements(raw, dic.get("replacements", {}))
            whole = textproc.match_snippet_whole(raw_fixed, snippets)
            if whole is not None:
                text, info = whole, {"llm": False, "ms": 0, "reason": "snippet"}
            else:
                vocab, terms, direct, block = self._screen_vocab(raw_fixed, words, screen, sctx.style)
                sent = len(block)
                if direct is not None:      # a short dictation whose one misheard name is on screen
                    text, info = direct
                elif block or terms:
                    text, info = self.cleaner.clean(raw_fixed, sctx.style, vocab, screen=block, screen_terms=terms)
                else:
                    text, info = self.cleaner.clean(raw_fixed, sctx.style, vocab)
                text = textproc.apply_snippets_inline(text, snippets)
                text = textproc.apply_replacements(text, dic.get("replacements", {}))
            r["cleanup_ms"], r["llm"], r["reason"] = info["ms"], info["llm"], info["reason"]
        text = text.strip()
        if not text:
            r.update(status="discard", reason="empty after cleanup")
            return r
        if cfg.get("insert.trailing_space", False):
            text += " "
        r["text"] = text

        if insert:
            t_ins = time.perf_counter()
            try:
                ins = self.inserter(text, mode=cfg.get("insert.mode", "paste"),
                                    restore=bool(cfg.get("insert.restore_clipboard", True)),
                                    restore_delay_ms=int(cfg.get("insert.restore_delay_ms", 300)))
                if isinstance(ins, dict):       # no text box focused: copied to the clipboard instead (fieldprobe)
                    if ins.get("copied"):
                        r["copied"] = True
                    if ins.get("copy_failed"):
                        r["copy_failed"] = True
            except Exception:
                log.exception("insertion failed")
                r["status"] = "insert-error"
            r["insert_ms"] = int((time.perf_counter() - t_ins) * 1000)
        # latency to the moment the paste keystroke went out (excludes the deliberate clipboard-restore wait)
        restore_wait = int(cfg.get("insert.restore_delay_ms", 300)) if (insert and cfg.get("insert.mode") == "paste"
                                                                        and cfg.get("insert.restore_clipboard")
                                                                        and not r.get("copied")
                                                                        and not r.get("copy_failed")) else 0
        r["total_ms"] = int((time.perf_counter() - t_release) * 1000) - restore_wait
        if insert and r["status"] == "ok" and self.history is not None:
            try:    # usage stats count every successful insert, whatever the history settings are
                self.history.record_stats(words=len(text.split()), audio_s=dur, kind="dictation")
            except Exception:
                log.exception("stats write failed")
        if self.history is not None and cfg.get("history.enabled", True):
            try:
                self.history.add(raw, text, app_exe, dur, r["stt_ms"], r["cleanup_ms"], r["total_ms"],
                                 title=app_title, style=sctx.style, segments=r["segments"])
            except Exception:
                log.exception("history write failed")
        log.info("dictation: %.1fs audio | stt %d ms | cleanup %d ms (%s%s) | insert %d ms | total %d ms | "
                 "style %s%s%s | %s -> %d chars",
                 dur, r["stt_ms"], r["cleanup_ms"], "llm" if r["llm"] else "regex",
                 f", {r['reason']}" if r["reason"] else "", r["insert_ms"], r["total_ms"], sctx.style,
                 f" ({sctx.rule})" if sctx.rule else "",
                 f" | {r['segments']} segments, stt total {r.get('stt_total_ms', r['stt_ms'])} ms" if streamed else "",
                 app_exe, len(text))
        logsetup.text("dictation text: %r -> %r", r["raw"][:300], text[:300])
        if screen is not None:      # counts only: screen text and terms never go to the log unless log.include_text
            try:                    # the read the request used: (source, chars, ms, windows)
                used = getattr(screen, "used", None) or \
                    ("not used" if screen.ready() else "not ready", 0, 0, 0)
            except Exception:
                used = ("failed", 0, 0, 0)
            log.info("screen context: %s, read %d chars from %d window(s) in %d ms, sent %d chars, %d term(s) matched",
                     used[0], used[1], used[3], used[2], sent, len(terms))
            if terms:
                logsetup.text("screen context terms: %r", terms)
        return r

    def _screen_vocab(self, raw: str, words: list[str], screen,
                      style: str = "neutral") -> tuple[list[str], list[str], Optional[tuple], str]:
        """(vocabulary for the cleanup call, matched screen terms, direct result or None, screen text for the
        request). The vocabulary is ``words`` itself, or a NEW list with learned words and the matched terms. Under cleanup.min_words words the cleanup model is skipped as always; a single
        strong match (same sound) still gets its stretch spelled as on screen (_short_fix). Never raises."""
        if screen is None:
            return words, [], None, ""
        try:
            cfg = self.cfg
            short = len(raw.split()) < int(cfg.get("cleanup.min_words", 4))
            if not short and not screen.done():
                # the read is still running: give it a moment, then go without it (a short dictation never waits)
                screen.wait(screentext.WAIT_SINGLE_S)
            learned = learn.learned_words(cfg)
            matches = screen.matches(raw, list(words) + learned)
            terms = [m.term for m in matches]
            if short:
                if not matches:
                    return words, [], None, ""
                direct = self._short_fix(raw, matches, words, learned, style)
                return words, ([direct[2]] if direct else []), (direct[:2] if direct else None), ""
            room = self.cleaner.screen_room(raw) if hasattr(self.cleaner, "screen_room") else 0
            block = screen.prompt_text(terms, room)
            # the matched terms also go on the [vocabulary] line: the model made more of the fixes with them there
            # (real-model check, 2026-12-11: 8 of 9 misheard names fixed, against 3 of 7 with the screen text alone)
            vocab = screentext.vocab_with(words, learned, terms) if terms else words
            return vocab, terms, None, block
        except Exception:
            log.exception("screen context failed - cleanup without it")
            return words, [], None, ""

    def _short_fix(self, raw: str, matches: list, words: list[str], learned: list[str], style: str):
        """A short dictation with exactly one strong screen match: the matched stretch spelled as on screen, then the
        usual short-dictation path (no cleanup model: on 1-3 word inputs it sometimes mangled the name in testing).
        (text, info, term) or None when there is nothing to replace."""
        if not self.cfg.get("cleanup.enabled", True):
            return None
        fixed = screentext.replace_strong(raw, matches)
        if fixed == raw:
            return None
        term = next(m.term for m in matches if m.exact)
        text, info = self.cleaner.clean(fixed, style, screentext.vocab_with(words, learned, [term]))
        return text, info, term

    @staticmethod
    def _drop_session(session) -> None:
        if session is not None:
            try:
                session.cancel()
            except Exception:
                log.exception("closing streaming session failed")
