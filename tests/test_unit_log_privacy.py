"""Offline tests for issue #8: dictated text, window titles, command instructions, answers and learned words stay out
of localflow.log unless log.include_text is on, and then only as DEBUG lines from the localflow.text logger.

   .venv\\Scripts\\python.exe -m unittest tests.test_unit_log_privacy
"""
import logging
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from localflow import app as app_mod  # noqa: E402
from localflow import cleanup, learn, logsetup  # noqa: E402
from localflow.config import Config  # noqa: E402
from localflow.pipeline import Pipeline  # noqa: E402
from localflow.stt import STTResult, Transcriber  # noqa: E402
from tests import test_unit_command as tc  # noqa: E402
from tests import test_unit_learn as tl  # noqa: E402
from tests import test_unit_transcripts as tt  # noqa: E402

# words that never appear in LocalFlow's own log wording
TITLE = "Narwhal budget - Notepad"
SPOKEN = "zebrafish quartermaster tangerine plans for monday"
CLEANED = "Zebrafish quartermaster tangerine plans for Monday."
INSTRUCTION = "make it sound like a pelican sonnet"
OUTPUT = "Dear pelican committee, greetings."
QUESTION = "Who wrote the marmalade almanac?"
ANSWER = "Ottoline Bramblewick"


FMT = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")      # logsetup's file format


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


class LogCase(unittest.TestCase):
    """Captures every record the root logger passes on. The root level is DEBUG (as with --debug), stricter than
    the INFO the app normally runs at: user text must not get through even then."""

    def setUp(self):
        super().setUp()
        self.root = logging.getLogger()
        self._old_level = self.root.level
        self.root.setLevel(logging.DEBUG)
        self.cap = Capture()
        self.root.addHandler(self.cap)
        logsetup.set_include_text(False)

    def tearDown(self):
        self.root.removeHandler(self.cap)
        self.root.setLevel(self._old_level)
        logsetup.set_include_text(False)
        super().tearDown()

    def lines(self):
        """Each record as the log file would show it, traceback included."""
        return [(r, FMT.format(r)) for r in self.cap.records]

    def assert_no_text(self, *words):
        for r, msg in self.lines():
            for w in words:
                self.assertNotIn(w, msg, f"user text in a {r.levelname} line from {r.name}: {msg!r}")

    def assert_text_at_debug(self, *words):
        """Each word is logged, and only in DEBUG lines from localflow.text."""
        for w in words:
            hits = [(r, msg) for r, msg in self.lines() if w in msg]
            self.assertTrue(hits, f"{w!r} not logged with log.include_text on")
            for r, msg in hits:
                self.assertEqual((r.name, r.levelno), ("localflow.text", logging.DEBUG), msg)

    def assert_logged(self, fragment):
        self.assertTrue(any(fragment in msg for _r, msg in self.lines()), f"no log line with {fragment!r}")


class SwitchAndConfig(LogCase):
    def test_off_by_default_even_with_debug(self):
        self.assertFalse(logsetup.include_text())
        logsetup.text("secret %s", "walrus")
        self.assert_no_text("walrus")
        self.assertFalse(Config(path=Path(tempfile.mkdtemp()) / "c.json").get("log.include_text"))

    def test_on_writes_debug(self):
        logsetup.set_include_text(True)
        self.assertTrue(logsetup.include_text())
        logsetup.text("secret %s", "walrus")
        self.assert_text_at_debug("walrus")

    def test_app_applies_the_setting(self):
        w = tc.ta.AppWiring
        case = SimpleNamespace()
        w.setUp(case)
        try:
            self.assertFalse(logsetup.include_text())
            case.app.cfg.set("log.include_text", True, save=False)
            case.app._apply_config(lambda *p: p == ("log",))
            self.assertTrue(logsetup.include_text())
        finally:
            w.tearDown(case)


class PipelinePath(LogCase):
    def run_pipeline(self):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
        stt = SimpleNamespace(transcribe=lambda *a, **k: SimpleNamespace(text=SPOKEN, ms=1, dropped=""))
        cl = SimpleNamespace(clean=lambda raw, *a, **k: (CLEANED, {"llm": True, "ms": 1, "reason": ""}))
        p = Pipeline(cfg, stt, cl, None, lambda *a, **k: {"ok": True})
        audio = (np.random.default_rng(1).standard_normal(16000 * 2) * 0.05).astype(np.float32)
        r = p.process(audio, app_exe="notepad.exe", app_title=TITLE)
        self.assertEqual(r["status"], "ok")

    def test_off(self):
        self.run_pipeline()
        self.assert_logged("dictation: ")
        self.assert_logged(f"-> {len(CLEANED)} chars")
        self.assert_no_text("zebrafish", "Zebrafish", "quartermaster", "Narwhal")

    def test_on(self):
        logsetup.set_include_text(True)
        self.run_pipeline()
        self.assert_text_at_debug("zebrafish", "Zebrafish")


class HallucinationReason(LogCase):
    def test_reason_holds_no_text(self):
        res = STTResult(text="", speech_s=1.0)
        why = Transcriber._hallucination_reason("Thanks for watching zebrafish", res, 0.5,
                                                raw_text="Thanks for watching zebrafish")
        self.assertEqual(why, "hallucination substring")


class CleanerGuard(LogCase):
    def run_rejected(self):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
        c = cleanup.Cleaner(cfg)
        c.server.ready = True
        c.server.proc = None
        with mock.patch.object(c, "_llm", return_value="Sure! Here is a limerick about a pelican and a narwhal."):
            out, info = c.clean(SPOKEN, "neutral")
        self.assertTrue(info["reason"].startswith("guard: "))
        self.assertEqual(out.lower().rstrip("."), SPOKEN)

    def test_off(self):
        self.run_rejected()
        self.assert_logged("LLM output rejected")
        self.assert_no_text("zebrafish", "pelican", "narwhal")

    def test_on(self):
        logsetup.set_include_text(True)
        self.run_rejected()
        self.assert_text_at_debug("zebrafish", "pelican")


class AppPaths(LogCase, tc.AppBase):
    def setUp(self):
        super().setUp()             # LogCase, then AppBase
        self.mocks[4].return_value = ("notepad.exe", TITLE)     # AppBase's window_info patch: no second patch on top
        self._fg_info = app_mod.winutil.foreground_info
        app_mod.winutil.foreground_info = lambda: ("notepad.exe", TITLE)

    def tearDown(self):
        app_mod.winutil.foreground_info = self._fg_info
        super().tearDown()

    def run_all(self):
        a = self.app
        # dictation: the window title at start, the text in the result
        a.pipeline = SimpleNamespace(process=lambda *x, **k: {"status": "ok", "text": CLEANED, "reason": ""})
        self.speak("dictate")
        # command: instruction and output
        a.stt.transcribe.return_value = SimpleNamespace(text=INSTRUCTION, ms=5, dropped="")
        a.cleaner.command.return_value = (OUTPUT, {"llm": True, "ms": 7, "reason": ""})
        self.speak("command")
        # question: the answer card
        a.stt.transcribe.return_value = SimpleNamespace(text=QUESTION, ms=5, dropped="")
        a.cleaner.answer.return_value = (ANSWER, {"llm": True, "ms": 9, "reason": ""})
        self.speak("command")
        # a failed command
        a._command_failed("window changed", INSTRUCTION, "notepad.exe", TITLE, 1.0)
        # a background toast that names a transcript
        a._notify("info", "Transcript ready: Narwhal budget meeting")

    def test_off(self):
        self.run_all()
        self.assert_logged("recording started: app=notepad.exe")
        self.assert_logged("command: ")
        self.assert_logged("command done: ")
        self.assert_logged("command answer (llm)")
        self.assert_logged("notify (info)")
        self.assert_logged("command failed (window changed)")
        self.assert_no_text("Narwhal", "pelican", "marmalade", "Bramblewick", "Zebrafish")

    def test_on(self):
        logsetup.set_include_text(True)
        self.run_all()
        self.assert_text_at_debug("Narwhal", "pelican sonnet", "pelican committee", "marmalade", "Bramblewick")


class TranscriptJob(LogCase, tt.TmpCase):
    """A queued audio file that is gone: the job fails, and the error (which names the file, and so the transcript
    title) stays out of the log."""

    make = tt.RunnerTests.make

    def run_missing(self):
        r = self.make()
        tid = self.store.create("file", "Narwhal budget", source_path=str(self.tmp / "Narwhal budget.mp3"))
        r.submit(tid)
        self.assertTrue(tt.wait_for(lambda: self.store.get(tid)["status"] == "failed"))
        self.assertTrue(tt.wait_for(lambda: any("failed: JobError" in m for _r, m in self.lines())))
        return tid

    def test_off(self):
        self.run_missing()
        self.assert_no_text("Narwhal")

    def test_on(self):
        logsetup.set_include_text(True)
        self.run_missing()
        self.assertTrue(tt.wait_for(lambda: any("Narwhal" in m for _r, m in self.lines())))
        self.assert_text_at_debug("Narwhal")


class LearnPath(LogCase):
    def run_learn(self):
        t = tl.Thread()
        cfg, lr = t.make([tl.BEFORE, tl.BEFORE, tl.FIXED])
        lr.watch(tl.PASTED, 100, "notepad.exe", TITLE)
        self.assertTrue(t.wait_for(lambda: learn.stored(cfg)))
        self.assertTrue(t.wait_for(lambda: any("learned 1" in m for _r, m in self.lines())))
        lr.stop()
        end = time.monotonic() + 1.0
        while time.monotonic() < end and not any("Jon" in m for _r, m in self.lines()) and logsetup.include_text():
            time.sleep(0.01)

    def test_off(self):
        self.run_learn()
        self.assert_no_text("Jon", "John", "notes", "Narwhal", "Hi all")

    def test_on(self):
        logsetup.set_include_text(True)
        self.run_learn()
        self.assert_text_at_debug("'Jon' -> 'John'")


class SettingsControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def test_switch_saves_and_loads(self):
        from tests.test_unit_ui import Window
        cfg, w = Window.make(self)
        w.reload()
        self.assertFalse(w.logtext_sw.isChecked())
        w.logtext_sw.setChecked(True)
        self.assertTrue(w.save())
        self.assertTrue(cfg.get("log.include_text"))
        w.reload()
        self.assertTrue(w.logtext_sw.isChecked())

    def test_clear_log_button_asks_first(self):
        from localflow import settings_ui
        from tests.test_unit_ui import Window
        _cfg, w = Window.make(self)
        with mock.patch.object(settings_ui.logsetup, "clear_log") as clear, \
                mock.patch.object(settings_ui, "_theme_confirm", return_value=False) as ask:
            w.log_clear.click()
            ask.assert_called_once()
            clear.assert_not_called()
            ask.return_value = True
            w.log_clear.click()
            clear.assert_called_once()
            self.assertEqual(w.log_clear.text(), "Log cleared")


class ClearLog(unittest.TestCase):
    def test_clear_empties_the_log_and_backups_and_keeps_logging(self):
        d = Path(tempfile.mkdtemp())
        path = d / "localflow.log"
        root = logging.getLogger()
        with mock.patch.object(logsetup, "LOG_PATH", path):
            fh = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            root.addHandler(fh)
            try:
                logging.getLogger("localflow.test").warning("old line")
                for i in (1, 2):
                    Path(f"{path}.{i}").write_text("older", encoding="utf-8")
                self.assertEqual(logsetup.clear_log(), 3)
                self.assertEqual(path.read_text(encoding="utf-8"), "")
                self.assertFalse(Path(f"{path}.1").exists() or Path(f"{path}.2").exists())
                logging.getLogger("localflow.test").warning("new line")
                fh.flush()
                self.assertIn("new line", path.read_text(encoding="utf-8"))
            finally:
                root.removeHandler(fh)
                fh.close()


if __name__ == "__main__":
    unittest.main()
