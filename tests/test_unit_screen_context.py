"""Screen context wiring (cleanup.screen_context): when a read starts, which dictation gets it, how its terms reach
the cleanup call (single pass, streaming, short dictations), the setting, and that nothing from the screen is logged.
The read itself is faked (tests/test_unit_screentext.py covers screentext.py).
   .venv\\Scripts\\python.exe -m unittest tests.test_unit_screen_context
"""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from localflow import app as app_mod  # noqa: E402
from localflow import logsetup, screentext, streaming, styles  # noqa: E402
from localflow.config import ADDED_SECTION_KEYS, DEFAULTS, Config  # noqa: E402
from localflow.pipeline import Pipeline  # noqa: E402
from localflow.screentext import Grab, ScreenText  # noqa: E402
from localflow.streaming import StreamSession  # noqa: E402
from tests import test_unit_app as ta  # noqa: E402
from tests import test_unit_log_privacy as tlp  # noqa: E402

SR = 16000
SCREEN = "Kubernetes cluster. Message from Ayvyr. LocalFlow settings. Zanzibarquartz"
AUDIO = (np.random.default_rng(1).standard_normal(SR * 2) * 0.05).astype(np.float32)


def setUpModule():
    from PySide6.QtWidgets import QApplication
    global _QAPP
    _QAPP = QApplication.instance() or QApplication([])     # the app and Settings build widgets


def done_grab(text=SCREEN):
    g = Grab(77)
    g.finish(ScreenText(uia=text))
    return g


class FakeReader:
    def __init__(self):
        self.hwnds = []
        self.grabs = []
        self.kw = []

    def grab(self, hwnd, **kw):
        self.hwnds.append(hwnd)
        self.kw.append(kw)
        g = Grab(hwnd)
        self.grabs.append(g)
        return g


# ----------------------------------------------------------------------------- app: when a read starts
class AppGrab(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self._saved = {k: getattr(app_mod, k) for k in ("Config", "History", "Overlay", "AudioInput", "Transcriber",
                                                         "Cleaner", "HotkeyManager", "sounds", "TranscriptService",
                                                         "OutputMuter", "foreground_hwnd")}
        app_mod.TranscriptService = ta.FakeService
        app_mod.OutputMuter = ta.FakeMuter
        app_mod.sounds = SimpleNamespace(play=lambda *a, **k: None, ensure_sounds=lambda *a, **k: None)
        app_mod.Config = lambda: Config(path=d / "cfg.json")
        app_mod.History = lambda max_entries=5000, **kw: ta.History(path=d / "h.db", max_entries=max_entries, **kw)
        app_mod.Overlay = ta.FakeOverlay
        app_mod.AudioInput = ta.FakeAudio
        app_mod.Transcriber = ta.FakeSTT
        app_mod.Cleaner = ta.FakeCleaner
        app_mod.HotkeyManager = ta.FakeHotkey
        app_mod.foreground_hwnd = lambda: 77
        self._fg = app_mod.winutil.foreground_info
        self._warm = app_mod.fieldprobe.warm
        app_mod.fieldprobe.warm = lambda: None
        app_mod.winutil.foreground_info = lambda: ("notepad.exe", "notes.txt - Notepad")
        self.app = app_mod.LocalFlowApp(None)
        self.app._ensure_cleanup_model = lambda: False
        self.app.cleaner.server = SimpleNamespace(ready=True, suspended=False)
        self.reader = FakeReader()
        self.app._screen = self.reader

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(app_mod, k, v)
        app_mod.winutil.foreground_info = self._fg
        app_mod.fieldprobe.warm = self._warm
        if self.app._session is not None:
            self.app._session.cancel()

    def dictate(self, hold=0.4):
        self.app._do_start()
        time.sleep(hold)
        self.app._do_stop()
        return self.app._jobs.get_nowait() if not self.app._jobs.empty() else None

    def test_read_starts_with_the_dictation_and_travels_with_its_job(self):
        self.app._do_start()
        self.assertEqual(self.reader.hwnds, [77])
        g = self.reader.grabs[0]
        self.assertIs(self.app._session.screen, g)          # streaming units see it too
        time.sleep(0.4)
        self.app._do_stop()
        job = self.app._jobs.get_nowait()
        self.assertEqual(len(job), 8)
        self.assertIs(job[7], g)
        self.assertIsNone(self.app._grab)                   # not left on the app for the next dictation
        job[5].cancel()

    def test_each_dictation_gets_its_own_read(self):
        j1 = self.dictate()
        j2 = self.dictate()
        self.assertIsNot(j1[7], j2[7])
        self.assertEqual(self.reader.grabs, [j1[7], j2[7]])
        for j in (j1, j2):
            if j[5] is not None:
                j[5].cancel()

    def test_no_read_when_skipped(self):
        cases = {
            "setting off": lambda: self.app.cfg.set("cleanup.screen_context", False, save=False),
            "cleanup off": lambda: self.app.cfg.set("cleanup.enabled", False, save=False),
            "model not ready": lambda: setattr(self.app.cleaner.server, "ready", False),
            "game mode": lambda: setattr(self.app.cleaner.server, "suspended", True),
            "private window": lambda: setattr(app_mod.winutil, "foreground_info",
                                              lambda: ("msedge.exe", "Bank - [InPrivate] - Microsoft Edge")),
            "password manager (default list)": lambda: setattr(app_mod.winutil, "foreground_info",
                                                               lambda: ("keepassxc.exe", "Passwords.kdbx - KeePassXC")),
            "remote desktop (default list)": lambda: setattr(app_mod.winutil, "foreground_info",
                                                             lambda: ("mstsc.exe", "server - Remote Desktop")),
            "excluded app (own list, wildcard)": lambda: (
                self.app.cfg.set("cleanup.screen_context_exclude_apps", ["notepad*.exe"], save=False)),
            "no window": lambda: setattr(app_mod, "foreground_hwnd", lambda: 0),
        }
        for why, setup in cases.items():
            with self.subTest(why):
                self.tearDown()
                self.setUp()
                setup()
                job = self.dictate()
                self.assertEqual(self.reader.hwnds, [], why)
                self.assertEqual(len(job), 7, why)          # no grab in the job: dictation runs as before
                if job[5] is not None:
                    job[5].cancel()

    def test_editors_and_terminals_are_read(self):
        """Screen context has its own exclude list: apps autocomplete skips (editors, terminals, Excel) are read."""
        ac_list = app_mod.ac_mod.cfg_value(self.app.cfg, "exclude_apps")
        for exe, title in (("code.exe", "app.py - localflow - Visual Studio Code"),
                           ("windowsterminal.exe", "PowerShell"), ("excel.exe", "Budget.xlsx - Excel")):
            with self.subTest(exe):
                self.assertTrue(app_mod.ac_mod.app_excluded(exe, ac_list))     # autocomplete still skips it
                self.tearDown()
                self.setUp()
                app_mod.winutil.foreground_info = lambda exe=exe, title=title: (exe, title)
                job = self.dictate()
                self.assertEqual(self.reader.hwnds, [77])
                self.assertEqual(len(job), 8)
                if job[5] is not None:
                    job[5].cancel()

    def test_read_options_follow_the_config(self):
        j = self.dictate()
        kw = self.reader.kw[-1]
        self.assertEqual((kw["ocr"], kw["others"]), (True, True))
        skip = kw["skip"]                                   # other windows: the same skip rules
        self.assertTrue(skip("msedge.exe", "Bank - [InPrivate] - Microsoft Edge"))
        self.assertTrue(skip("keepassxc.exe", "Passwords.kdbx - KeePassXC"))
        self.assertFalse(skip("discord.exe", "#general - Discord"))
        for o in (j,):
            if o[5] is not None:
                o[5].cancel()
        self.app.cfg.set("cleanup.screen_context_ocr", False, save=False)
        self.app.cfg.set("cleanup.screen_context_other_windows", False, save=False)
        j = self.dictate()
        self.assertEqual((self.reader.kw[-1]["ocr"], self.reader.kw[-1]["others"]), (False, False))
        if j[5] is not None:
            j[5].cancel()

    def test_command_mode_never_reads(self):
        self.app._do_start("command")
        time.sleep(0.3)
        self.app._do_stop()
        self.assertEqual(self.reader.hwnds, [])
        self.assertEqual(self.app._jobs.get_nowait()[0], "command")

    def test_cancel_and_short_press_drop_the_read(self):
        self.app._do_start()
        g = self.reader.grabs[0]
        self.app._do_cancel("esc")
        self.assertTrue(g.cancelled)
        self.assertIsNone(self.app._grab)
        self.app._do_start()
        g2 = self.reader.grabs[1]
        self.app._do_stop()                                 # < 0.3 s: too short
        self.assertTrue(g2.cancelled)
        self.assertTrue(self.app._jobs.empty())

    def test_reader_failure_never_breaks_the_start(self):
        class Boom:
            def grab(self, hwnd):
                raise RuntimeError("boom")
        self.app._screen = Boom()
        job = self.dictate()
        self.assertEqual(len(job), 7)
        if job[5] is not None:
            job[5].cancel()

    def test_run_dictation_hands_the_read_to_the_pipeline(self):
        seen = []
        self.app.pipeline.process = lambda audio, **kw: seen.append(kw) or {"status": "discard", "reason": "x"}
        g = done_grab()
        self.app._run_dictation(1, AUDIO, ("notepad.exe", "x"), styles.StyleContext(style="neutral"), None, 0.0, g)
        self.assertIs(seen[0]["screen"], g)
        self.assertTrue(g.cancelled)                        # finished with: dropped
        self.app._run_dictation(2, AUDIO, ("notepad.exe", "x"), styles.StyleContext(style="neutral"), None, 0.0)
        self.assertNotIn("screen", seen[1])

    def test_setting_applies_to_the_next_dictation(self):
        self.app.cfg.set("cleanup.screen_context", False, save=False)
        j1 = self.dictate()
        self.app.cfg.set("cleanup.screen_context", True, save=False)
        j2 = self.dictate()
        self.assertEqual((len(j1), len(j2)), (7, 8))
        for j in (j1, j2):
            if j[5] is not None:
                j[5].cancel()


# ----------------------------------------------------------------------------- pipeline: single pass
class RecCleaner:
    def __init__(self):
        self.calls = []

    def screen_room(self, raw, context=""):
        return 6000

    def clean(self, raw, style="neutral", vocab=None, context="", final=True, screen="", screen_terms=()):
        self.calls.append(SimpleNamespace(raw=raw, style=style, vocab=vocab, screen=screen, terms=list(screen_terms)))
        return raw, {"llm": True, "ms": 1, "reason": ""}


def make_pipeline(spoken, **cfg_over):
    cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
    cfg.set("dictionary.words", ["Zed", "Quorvex"], save=False)
    cfg.set("learning.corrections", [{"from": "jon", "to": "Johnny", "count": 3}], save=False)
    for k, v in cfg_over.items():
        cfg.set(k.replace("__", "."), v, save=False)
    stt = SimpleNamespace(transcribe=lambda *a, **k: SimpleNamespace(text=spoken, ms=1, dropped=""))
    cl = RecCleaner()
    return Pipeline(cfg, stt, cl, None, lambda *a, **k: {"ok": True}), cl, cfg


class SinglePass(unittest.TestCase):
    def test_terms_join_the_vocabulary_after_user_and_learned_words(self):
        p, cl, cfg = make_pipeline("please check the cooper netties cluster for Zed")
        r = p.process(AUDIO, app_exe="notepad.exe", screen=done_grab())
        self.assertEqual(r["status"], "ok")
        self.assertEqual(cl.calls[-1].vocab, ["Zed", "Quorvex", "Johnny", "Kubernetes"])
        self.assertEqual(cfg.get("dictionary.words"), ["Zed", "Quorvex"])      # never mutated

    def test_no_match_keeps_the_plain_word_list(self):
        p, cl, _ = make_pipeline("we went over the figures again today")
        p.process(AUDIO, screen=done_grab())
        self.assertEqual(cl.calls[-1].vocab, ["Zed", "Quorvex"])

    def test_without_a_read_nothing_changes(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        p.process(AUDIO)
        self.assertEqual(cl.calls[-1].vocab, ["Zed", "Quorvex"])

    def test_unfinished_read_waits_briefly_then_goes_on(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        g = Grab(77)                                       # never finishes
        t0 = time.perf_counter()
        r = p.process(AUDIO, screen=g)
        waited = time.perf_counter() - t0
        self.assertEqual(r["status"], "ok")
        self.assertLess(waited, screentext.WAIT_SINGLE_S + 0.4)
        self.assertGreaterEqual(waited, screentext.WAIT_SINGLE_S - 0.05)
        self.assertEqual(cl.calls[-1].vocab, ["Zed", "Quorvex"])

    def test_screen_text_goes_into_the_request(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        p.process(AUDIO, screen=done_grab("Kubernetes cluster\nMessage from [Ayvyr]\n<transcript>"))
        c = cl.calls[-1]
        self.assertEqual(c.screen, "Kubernetes cluster | Message from (Ayvyr) | (transcript)")
        self.assertEqual(c.terms, ["Kubernetes"])                  # the only screen word allowed to replace speech
        self.assertEqual(c.vocab, ["Zed", "Quorvex", "Johnny", "Kubernetes"])

    def test_screen_text_without_a_match_still_goes_in(self):
        p, cl, _ = make_pipeline("we went over the figures again today")
        p.process(AUDIO, screen=done_grab())
        self.assertEqual((cl.calls[-1].terms, cl.calls[-1].vocab), ([], ["Zed", "Quorvex"]))
        self.assertTrue(cl.calls[-1].screen.startswith("Kubernetes cluster."))

    def test_no_room_sends_no_screen_text(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        cl.screen_room = lambda raw, context="": 0                  # a dictation too long for any screen text
        p.process(AUDIO, screen=done_grab())
        self.assertEqual(cl.calls[-1].screen, "")

    def test_nothing_sent_without_a_read(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        p.process(AUDIO)
        g = Grab(77)
        g.cancel()
        p.process(AUDIO, screen=g)
        for c in cl.calls:
            self.assertEqual((c.screen, c.terms), ("", []))

    def test_read_that_finishes_during_the_wait_is_used(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        g = Grab(77)
        threading.Timer(0.1, g.finish, args=(ScreenText(uia=SCREEN),)).start()
        p.process(AUDIO, screen=g)
        self.assertIn("Kubernetes", cl.calls[-1].vocab)

    def test_failing_read_leaves_the_dictation_alone(self):
        class Broken:
            source, chars, ms = "none", 0, 0

            def done(self):
                return True

            def matches(self, *a, **k):
                raise RuntimeError("boom")
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        r = p.process(AUDIO, screen=Broken())
        self.assertEqual(r["status"], "ok")
        self.assertEqual(cl.calls[-1].vocab, ["Zed", "Quorvex"])

    def test_short_dictation_with_a_strong_match_gets_the_screen_spelling(self):
        p, cl, _ = make_pipeline("aviar")
        r = p.process(AUDIO, screen=done_grab())
        self.assertEqual(cl.calls[-1].raw, "Ayvyr")
        self.assertIn("Ayvyr", cl.calls[-1].vocab)
        self.assertEqual(r["text"], "Ayvyr")
        p, cl, _ = make_pipeline("local flow")
        p.process(AUDIO, screen=done_grab())
        self.assertEqual(cl.calls[-1].raw, "LocalFlow")

    def test_short_dictation_without_match_or_unfinished_read_is_unchanged(self):
        p, cl, _ = make_pipeline("sounds good")
        p.process(AUDIO, screen=done_grab())
        self.assertEqual((cl.calls[-1].raw, cl.calls[-1].vocab), ("sounds good", ["Zed", "Quorvex"]))
        p, cl, _ = make_pipeline("aviar")
        t0 = time.perf_counter()
        p.process(AUDIO, screen=Grab(77))                  # not finished: no waiting for a short one
        self.assertLess(time.perf_counter() - t0, 0.2)
        self.assertEqual(cl.calls[-1].raw, "aviar")

    def test_near_match_alone_does_not_touch_a_short_dictation(self):
        p, cl, _ = make_pipeline("cooper netties")
        p.process(AUDIO, screen=done_grab())
        self.assertEqual(cl.calls[-1].raw, "cooper netties")


# ----------------------------------------------------------------------------- streaming
class StreamCleaner:
    def __init__(self):
        self.calls = []

    def screen_room(self, raw, context=""):
        return 6000

    def clean(self, raw, style="neutral", vocab=None, context="", final=True, screen="", screen_terms=()):
        self.calls.append(SimpleNamespace(raw=raw, vocab=list(vocab or []), screen=screen, terms=list(screen_terms)))
        return raw.replace("cooper netties", "Kubernetes"), {"llm": True, "ms": 1, "reason": ""}


class Streaming(unittest.TestCase):
    def session(self, style="neutral", texts=None):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
        cfg.set("dictionary.words", ["Zed"], save=False)
        cfg.set("learning.corrections", [{"from": "jon", "to": "Johnny", "count": 3}], save=False)
        cl = StreamCleaner()
        sess = StreamSession(cfg, SimpleNamespace(transcribe=lambda *a, **k: None), cl,
                             styles.StyleContext(style=style), SR)
        return sess, cl, cfg

    def test_unit_vocabulary(self):
        sess, cl, cfg = self.session()
        self.assertEqual(sess._vocab_for("the cooper netties cluster"), ["Zed"])      # no read
        sess.screen = Grab(77)
        self.assertEqual(sess._vocab_for("the cooper netties cluster"), ["Zed"])      # read not ready: no wait
        sess.screen = done_grab()
        self.assertEqual(sess._vocab_for("the cooper netties cluster"), ["Zed", "Johnny", "Kubernetes"])
        self.assertEqual(sess._vocab_for("nothing to see here"), ["Zed"])
        self.assertEqual(sess.words, ["Zed"])
        self.assertEqual(sess._screen_terms, ["Kubernetes"])

    def test_every_unit_carries_the_same_screen_text(self):
        sess, cl, _ = self.session()
        sess.screen = Grab(77)
        self.assertEqual(sess._screen_for("ask aviar")[1:], ("", []))          # not read yet: nothing
        sess.screen.finish(ScreenText(uia=SCREEN))
        v1, b1, t1 = sess._screen_for("ask aviar")
        v2, b2, t2 = sess._screen_for("the cooper netties cluster")
        self.assertEqual((b1, b2), (SCREEN, SCREEN))
        self.assertEqual((t1, t2), (["Ayvyr"], ["Kubernetes"]))
        sess.screen.cancel()
        self.assertEqual(sess._screen_for("ask aviar"), (["Zed"], "", []))

    def test_finish_keeps_the_used_terms_in_the_final_style_pass(self):
        sess, cl, _ = self.session(style="casual")
        sess.screen = done_grab()
        texts = ["first ask aviar about the cooper netties cluster today please."]
        sess.stt = SimpleNamespace(transcribe=lambda *a, **k: SimpleNamespace(text=texts[0], ms=1, dropped=""))
        seen = []
        real = streaming.textproc.apply_style
        streaming.textproc.apply_style = lambda text, sd, abbr, preserve=None: (seen.append(list(preserve)),
                                                                                real(text, sd, abbr, preserve))[1]
        try:
            sess.start()
            res = sess.finish(AUDIO)
        finally:
            streaming.textproc.apply_style = real
        self.assertEqual(sorted(res.screen_terms), ["Ayvyr", "Kubernetes"])
        self.assertEqual(seen[-1][:1], ["Zed"])
        self.assertEqual(sorted(seen[-1][1:]), ["Ayvyr", "Kubernetes"])
        self.assertIn("Kubernetes", res.text)               # casual lowercases, the screen spelling stays
        self.assertIn("Kubernetes", cl.calls[-1].vocab)
        self.assertEqual(cl.calls[-1].screen, SCREEN)
        self.assertEqual(res.screen_chars, len(SCREEN))


# ----------------------------------------------------------------------------- config / settings
class Setting(unittest.TestCase):
    def test_default_and_added_key(self):
        self.assertIs(DEFAULTS["cleanup"]["screen_context"], True)
        self.assertIn("screen_context", ADDED_SECTION_KEYS["cleanup"])
        self.assertIn("screen_context_exclude_apps", ADDED_SECTION_KEYS["cleanup"])
        for k, v in (("screen_context_chars", 6000), ("screen_context_other_windows", True),
                     ("screen_context_ocr", True)):
            self.assertEqual(DEFAULTS["cleanup"][k], v)
            self.assertIn(k, ADDED_SECTION_KEYS["cleanup"])
        self.assertEqual(DEFAULTS["cleanup"]["screen_context_exclude_apps"],
                         ["1password.exe", "keepass*.exe", "keepassxc.exe", "bitwarden.exe", "mstsc.exe",
                          "vmconnect.exe"])
        d = Path(tempfile.mkdtemp())
        p = d / "config.json"
        p.write_text('{"cleanup": {"enabled": true, "min_words": 4}}', encoding="utf-8")
        cfg = Config(path=p)
        self.assertTrue(cfg.get("cleanup.screen_context"))
        self.assertIn("cleanup.screen_context", cfg._missing_keys)
        self.assertIn("cleanup.screen_context_exclude_apps", cfg._missing_keys)
        self.assertIn("keepass*.exe", cfg.get("cleanup.screen_context_exclude_apps"))

    def test_settings_switch_round_trip(self):
        from PySide6.QtWidgets import QApplication
        from localflow.settings_ui import SettingsWindow
        self.qapp = QApplication.instance() or QApplication([])
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        w = SettingsWindow(cfg, lambda: [], lambda: False, lambda v: None, get_last_ctx=lambda: ("", ""),
                           get_default_mic=lambda: "")
        w.reload()
        self.assertTrue(w.screenctx_sw.isChecked())
        w.screenctx_sw.setChecked(False)
        self.assertTrue(w.save())
        self.assertFalse(cfg.get("cleanup.screen_context"))
        self.assertEqual(cfg.get("cleanup.min_words"), 4)           # the rest of the section is kept
        w.reload()
        self.assertFalse(w.screenctx_sw.isChecked())


# ----------------------------------------------------------------------------- log privacy
class ScreenLog(tlp.LogCase):
    WORDS = ("Zanzibarquartz", "Kubernetes", "Ayvyr", "cluster")

    def run_it(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        p.process(AUDIO, screen=done_grab())

    def test_only_counts_by_default(self):
        self.run_it()
        self.assert_logged(f"screen context: uia, read {len(SCREEN)} chars from 1 window(s) in ")
        self.assert_logged(f"sent {len(SCREEN)} chars, 1 term(s) matched")
        self.assert_no_text(*self.WORDS)

    def test_log_says_which_result_was_used(self):
        p, cl, _ = make_pipeline("please check the cooper netties cluster")
        g = Grab(77)
        g.publish(ScreenText(uia="Inbox", ocr="Kubernetes Kubernetes Ayvyr Ayvyr"), note="uia timed out")
        p.process(AUDIO, screen=g)
        self.assert_logged("screen context: uia+ocr (uia timed out), read ")
        p.process(AUDIO, screen=Grab(77))
        self.assert_logged("screen context: not ready, read 0 chars")
        self.assert_no_text("Kubernetes", "Ayvyr", "Inbox")

    def test_terms_only_with_include_text(self):
        logsetup.set_include_text(True)
        try:
            self.run_it()
        finally:
            logsetup.set_include_text(False)
        self.assert_text_at_debug("Kubernetes")
        self.assert_no_text("Zanzibarquartz")       # the screen text itself never, only the matched terms


if __name__ == "__main__":
    unittest.main()
