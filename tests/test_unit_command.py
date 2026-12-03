"""Offline tests for command mode, paste-last, the two-combo hotkey state machine, foreground-gate pairing and
history stats/retention. No hook, microphone, GPU, LLM server or real clipboard is used.

   .venv\\Scripts\\python.exe tests\\test_unit_command.py
"""
import datetime as dt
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
from localflow import cleanup, hotkey as hk, pycalc  # noqa: E402
from localflow import tailnet, websearch  # noqa: E402
from localflow import winutil as w  # noqa: E402
from localflow.config import Config  # noqa: E402
from localflow.gate import ForegroundGate  # noqa: E402
from localflow.history import History  # noqa: E402
from tests import test_unit_app as ta  # noqa: E402
from tests import test_unit_webanswer as twa  # noqa: E402

LCTRL, LALT, LSHIFT, LWIN = w.VK_LCONTROL, w.VK_LMENU, w.VK_LSHIFT, w.VK_LWIN
Z, D, SPACE, ESC = 0x5A, 0x44, w.VK_SPACE, w.VK_ESCAPE


# ============================================================================ hotkey state machine
class HK:
    def __init__(self, dictate="ctrl+alt", command="ctrl+win", paste="alt+shift+z"):
        self.ev = []
        self.masks = 0
        self.m = hk.HotkeyManager(dictate, "space", on_start=lambda mode: self.ev.append(("start", mode)),
                                  on_stop=lambda: self.ev.append(("stop",)),
                                  on_cancel=lambda why: self.ev.append(("cancel", why)),
                                  on_handsfree=lambda: self.ev.append(("handsfree",)),
                                  command_hotkey=command, paste_hotkey=paste,
                                  on_paste=lambda: self.ev.append(("paste",)))
        self.m._inject_mask = self._mask

    def _mask(self):
        self.masks += 1

    def down(self, vk):
        return self.m._handle(vk, True)

    def up(self, vk):
        return self.m._handle(vk, False)


class HotkeyModes(unittest.TestCase):
    def test_dictate_and_command_selected_by_exact_combo(self):
        h = HK()
        h.down(LCTRL)
        h.down(LALT)
        self.assertEqual(h.ev, [("start", "dictate")])
        self.assertEqual(h.m.active_mode, "dictate")
        h.up(LALT)
        h.up(LCTRL)
        self.assertEqual(h.ev[-1], ("stop",))
        self.assertEqual(h.m.state, "idle")
        h.ev.clear()
        h.down(LWIN)
        h.down(LCTRL)
        self.assertEqual(h.ev, [("start", "command")])
        self.assertEqual(h.m.active_mode, "command")
        masks = h.masks
        h.up(LWIN)                                  # Win released first: menu mask keeps the Start menu shut
        self.assertEqual(h.ev[-1], ("stop",))
        self.assertEqual(h.masks, masks + 1)
        h.up(LCTRL)
        self.assertEqual(h.m.state, "idle")

    def test_superset_does_not_start_a_second_mode(self):
        h = HK()
        h.down(LCTRL)
        h.down(LALT)
        h.down(LWIN)                # ctrl+alt+win: still the dictation that started first
        self.assertEqual(h.ev, [("start", "dictate")])
        for vk in (LWIN, LALT, LCTRL):
            h.up(vk)
        self.assertEqual(h.ev.count(("stop",)), 1)

    def test_subset_or_equal_command_combo_rejected(self):
        for cmd in ("ctrl", "ctrl+alt", "alt+ctrl+shift", "ctrl+x", "nonsense"):
            h = HK(command=cmd)
            self.assertIsNone(h.m.command, cmd)
            self.assertEqual(list(h.m.combos()), ["dictate"])
            h.down(LCTRL)
            h.up(LCTRL)
            self.assertEqual(h.ev, [], cmd)
        self.assertIsNotNone(HK(command="shift+win").m.command)

    def test_dictation_hotkey_change_revalidates_command(self):
        h = HK()
        h.m.set_hotkey("ctrl+win")                  # now equal to the command combo -> command off
        self.assertIsNone(h.m.command)
        h.m.set_hotkey("ctrl+alt")
        self.assertEqual(h.m.command, frozenset({"ctrl", "win"}))
        h.m.set_command_hotkey(None)
        self.assertIsNone(h.m.command)
        h.m.set_command_hotkey("shift+win")
        self.assertEqual(h.m.command, frozenset({"shift", "win"}))

    def test_esc_handsfree_and_shortcut_in_command_mode(self):
        h = HK()
        h.down(LCTRL)
        h.down(LWIN)
        self.assertTrue(h.down(ESC))                # swallowed
        self.assertTrue(h.up(ESC))
        self.assertEqual(h.ev[-1], ("cancel", "esc"))
        h.up(LWIN)
        h.up(LCTRL)
        self.assertEqual(h.m.state, "idle")
        h.ev.clear()
        # hands-free lock in command mode, combo again stops
        h.down(LCTRL)
        h.down(LWIN)
        self.assertTrue(h.down(SPACE))
        h.up(SPACE)
        h.up(LWIN)
        h.up(LCTRL)
        self.assertEqual(h.m.state, "locked")
        h.down(LCTRL)
        h.down(LWIN)
        self.assertEqual(h.ev, [("start", "command"), ("handsfree",), ("stop",)])
        h.up(LWIN)
        h.up(LCTRL)
        self.assertEqual(h.m.state, "idle")
        h.ev.clear()
        # Ctrl+Win+D (new virtual desktop) passes through and cancels silently
        h.down(LCTRL)
        h.down(LWIN)
        self.assertFalse(h.down(D))
        self.assertEqual(h.ev[-1], ("cancel", "shortcut"))
        h.up(D)
        h.up(LWIN)
        h.up(LCTRL)
        self.assertEqual(h.m.state, "idle")

    def test_paste_chord(self):
        h = HK()
        h.down(LALT)
        h.down(LSHIFT)
        self.assertTrue(h.down(Z))                  # swallowed
        self.assertTrue(h.down(Z))                  # auto-repeat swallowed, no second paste
        self.assertTrue(h.up(Z))
        self.assertEqual(h.ev, [("paste",)])
        self.assertEqual(h.masks, 1)                # mask right away: no menu bar, no layout switch
        h.up(LSHIFT)
        h.up(LALT)
        self.assertEqual(h.m.state, "idle")
        self.assertFalse(h.down(Z))                 # plain z is untouched
        h.up(Z)

    def test_paste_chord_needs_exact_modifiers_and_idle(self):
        h = HK()
        for vk in (LCTRL, LALT, LSHIFT):
            h.down(vk)
        self.assertFalse(h.down(Z))                 # ctrl+alt+shift+z: dictation hold -> real shortcut
        self.assertNotIn(("paste",), h.ev)
        for vk in (Z, LSHIFT, LALT, LCTRL):
            h.up(vk)
        h2 = HK(paste="")
        h2.down(LALT)
        h2.down(LSHIFT)
        self.assertFalse(h2.down(Z))
        self.assertEqual(h2.ev, [])

    def test_paste_chord_collisions_rejected(self):
        self.assertIsNone(HK(dictate="alt").m.paste)              # alt combo would start while building the chord
        self.assertIsNone(HK(command="alt+shift").m.paste)
        self.assertIsNone(HK(paste="alt+shift").m.paste)          # no key
        self.assertIsNone(HK(paste="z").m.paste)                  # no modifier
        self.assertEqual(HK(paste="ctrl+shift+f9").m.paste, (frozenset({"ctrl", "shift"}), 0x78))


# ============================================================================ app: gate pairing + command flow
class CountingGate(ForegroundGate):
    def __init__(self):
        super().__init__()
        self.begins = self.ends = 0

    def begin(self):
        self.begins += 1
        super().begin()

    def end(self):
        self.ends += 1
        super().end()


def wait_until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


class AppBase(unittest.TestCase):
    def setUp(self):
        ta.AppWiring.setUp(self)
        a = self.app
        a.gate = CountingGate()
        a.hotkey = mock.Mock()
        a.stt = SimpleNamespace(ready=True, device="cuda", model=object(),
                                transcribe=mock.Mock(return_value=SimpleNamespace(text="make it formal", ms=5,
                                                                                  dropped="")))
        a.cleaner = mock.Mock()
        a.cleaner.command.return_value = ("Dear team, hello.", {"llm": True, "ms": 7, "reason": ""})
        self.inserted = []
        self.patches = [
            mock.patch.object(app_mod, "insert_text", side_effect=self._insert),
            mock.patch.object(app_mod, "capture_selection", return_value=("text", "hey team hi")),
            mock.patch.object(app_mod, "wait_modifiers_released", return_value=True),
            mock.patch.object(app_mod, "foreground_hwnd", return_value=111),
            mock.patch.object(app_mod.winutil, "window_info", return_value=("notepad.exe", "doc - Notepad")),
            mock.patch.object(app_mod.fieldprobe, "probe", side_effect=self._probe),
            mock.patch.object(app_mod.fieldprobe, "warm"),
        ]
        self.field = app_mod.fieldprobe.FIELD       # what the text box check says
        self.shell = False
        self.mocks = [p.start() for p in self.patches]
        self.capture = self.mocks[1]
        self.fg = self.mocks[3]

    def tearDown(self):
        for p in self.patches:
            p.stop()
        ta.AppWiring.tearDown(self)

    def _probe(self, *a, **k):
        return app_mod.fieldprobe.Decision(self.field, "test", self.shell)

    def _insert(self, text, **kw):
        self.inserted.append((text, kw))
        return {"ok": True, "reason": ""}

    def run_jobs(self):
        while not self.app._jobs.empty():
            job = self.app._jobs.get_nowait()
            getattr(self.app, {"dictate": "_run_dictation", "command": "_run_command",
                               "paste": "_run_paste"}[job[0]])(*job[1:])

    def speak(self, mode="command", hold=0.4):
        self.app._do_start(mode)
        time.sleep(hold)
        self.app._do_stop()
        self.run_jobs()

    def assertGateIdle(self):
        g = self.app.gate
        self.assertEqual(g.begins, g.ends)
        self.assertFalse(g.busy())


class GatePairing(AppBase):
    def test_dictation_ok_discard_error_and_exception(self):
        a = self.app
        results = [{"status": "ok", "text": "hello there", "reason": ""},
                   {"status": "discard", "text": "", "reason": "silence"},
                   {"status": "insert-error", "text": "x", "reason": ""}]
        for r in results:
            a.pipeline = SimpleNamespace(process=lambda *x, _r=r, **k: dict(_r))
            self.speak("dictate")
            self.assertGateIdle()
        a.pipeline = SimpleNamespace(process=mock.Mock(side_effect=RuntimeError("boom")))
        self.speak("dictate")
        self.assertGateIdle()
        self.assertEqual(a.gate.begins, 4)
        self.assertEqual(a.last_text, "hello there")         # discards / errors don't overwrite last_text
        self.assertEqual(a.last_result["status"], "insert-error")

    def test_cancel_short_press_game_mode_and_stt_not_ready(self):
        a = self.app
        a._do_start("command")
        self.assertTrue(a.gate.busy())                         # busy from key-down
        a._do_cancel("esc")
        self.assertGateIdle()
        a._do_start("dictate")
        a._do_stop()                                           # < min duration
        self.assertGateIdle()
        a.game_active = True
        a.stt.model = None
        a._do_start("dictate")
        self.assertFalse(a._recording)
        self.assertGateIdle()
        a.game_active = False
        a.stt.model = object()
        a.stt.ready = False
        a._wait_stt = lambda rid=None: False               # gets the job's recording id now
        self.speak("dictate")
        self.assertGateIdle()
        self.speak("command")
        self.assertGateIdle()

    def test_gate_stays_busy_until_command_inserted(self):
        a = self.app
        seen = []
        a.cleaner.command.side_effect = lambda *x, **k: (seen.append(a.gate.busy()), ("ok text", {"ms": 1}))[1]
        self.speak("command")
        self.assertEqual(seen, [True])
        self.assertGateIdle()

    def test_extra_end_calls_are_noops(self):
        a = self.app
        a._do_start("dictate")
        rid = a._rec_id
        a._fg_end(rid)
        a._fg_end(rid)
        a._do_cancel("esc")
        self.assertEqual((a.gate.begins, a.gate.ends), (1, 1))


class CommandFlow(AppBase):
    def test_selection_rewritten_and_inserted(self):
        a = self.app
        self.speak("command")
        a.cleaner.command.assert_called_once_with("make it formal", "hey team hi", "notepad.exe", on_status=mock.ANY)
        self.assertEqual(len(self.inserted), 1)
        text, kw = self.inserted[0]
        self.assertEqual(text, "Dear team, hello.")
        self.assertTrue(kw["require_release"])
        self.assertEqual(kw["target_hwnd"], 111)                 # re-checked right before the keystroke
        self.assertEqual(self.capture.call_args.kwargs["target_hwnd"], 111)
        self.assertEqual(a.last_text, "Dear team, hello.")
        h = a.history.list()[0]
        self.assertEqual(h["style"], "command")
        self.assertIn("make it formal", h["raw"])
        self.assertIn("on selection", h["raw"])
        self.assertEqual(h["cleaned"], "Dear team, hello.")
        self.assertEqual(a.history.stats()["commands"], 1)
        self.assertIn(("processing", "Working…"), a.overlay.calls)
        self.assertGateIdle()

    def test_capture_reports_window_change(self):
        self.capture.return_value = ("window", "")
        self.speak("command")
        self.app.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])
        self.assertIn("window changed", self.app.history.list()[0]["cleaned"])

    def test_insert_refused_window_changed_keeps_result(self):
        self.mocks[0].side_effect = lambda text, **kw: {"ok": False, "reason": "window changed"}
        self.speak("command")
        self.assertEqual(self.app.last_text, "")
        self.assertEqual(self.app.history.list()[0]["cleaned"], "Dear team, hello.")
        self.assertIn(("error", "Window changed - result saved to history"), self.app.overlay.calls)
        self.assertGateIdle()

    def test_unexpected_error_still_recorded(self):
        self.mocks[0].side_effect = RuntimeError("SendInput blew up")
        self.speak("command")
        self.assertEqual(self.app.history.list()[0]["cleaned"], "Dear team, hello.")
        self.assertIn(("error", "Command failed"), self.app.overlay.calls)
        self.assertGateIdle()

    def test_overlay_label_is_command(self):
        self.app._do_start("command")
        time.sleep(0.3)
        self.assertIn(("recording", "Command"), self.app.overlay.calls)
        self.app._do_cancel("esc")

    def test_llm_failure_inserts_nothing(self):
        a = self.app
        a.cleaner.command.return_value = ("", {"llm": False, "ms": 0, "reason": "AI model not ready"})
        self.speak("command")
        self.assertEqual(self.inserted, [])
        self.assertEqual(a.last_text, "")
        self.assertTrue(any(s == "error" and "not ready" in t for s, t in a.overlay.calls))
        h = a.history.list()[0]
        self.assertEqual(h["style"], "command")
        self.assertIn("command failed", h["cleaned"])
        self.assertEqual(a.history.stats()["commands"], 0)
        self.assertGateIdle()

    def test_window_changed_before_insert(self):
        a = self.app
        hw = iter([111, 111, 222])          # key-down, before capture, before insert
        self.fg.side_effect = lambda: next(hw)
        self.speak("command")
        self.assertEqual(self.inserted, [])
        self.assertEqual(a.history.list()[0]["cleaned"], "Dear team, hello.")    # result kept in history
        self.assertGateIdle()

    def test_window_changed_before_capture(self):
        hw = iter([111, 222])
        self.fg.side_effect = lambda: next(hw)
        self.speak("command")
        self.capture.assert_not_called()
        self.app.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])

    def test_modifiers_never_released_aborts(self):
        self.mocks[2].return_value = False
        self.speak("command")
        self.capture.assert_not_called()
        self.app.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])

    def test_uncertain_or_busy_capture_aborts(self):
        for st in ("uncertain", "busy"):
            self.capture.return_value = (st, "")
            self.speak("command")
        self.app.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])
        self.assertGateIdle()

    def test_no_selection_generates_at_cursor(self):
        self.capture.return_value = ("none", "")
        self.speak("command")
        self.app.cleaner.command.assert_called_once_with("make it formal", "", "notepad.exe", on_status=mock.ANY)
        self.assertEqual(len(self.inserted), 1)

    def test_terminal_and_editor_are_generate_only(self):
        for exe in ("WindowsTerminal.exe", "Code.exe", "pycharm64.exe"):
            self.mocks[4].return_value = (exe.lower(), "x")
            self.speak("command")
        self.capture.assert_not_called()
        self.assertEqual(len(self.inserted), 3)

    def test_silence_or_empty_instruction_does_nothing(self):
        a = self.app
        a.audio.end = lambda: np.zeros(16000, np.float32)
        self.speak("command")
        a.stt.transcribe.assert_not_called()
        a.audio.end = ta.FakeAudio.end.__get__(a.audio)
        a.stt.transcribe.return_value = SimpleNamespace(text="", ms=3, dropped="no speech (VAD)")
        self.speak("command")
        a.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])
        self.assertIn(("info", "No command heard"), a.overlay.calls)
        self.assertGateIdle()

    def test_insert_refused_when_keys_held(self):
        self._insert = None
        self.mocks[0].side_effect = lambda text, **kw: {"ok": False, "reason": "modifiers held"}
        self.speak("command")
        self.assertEqual(self.app.last_text, "")
        self.assertGateIdle()


class PasteLast(AppBase):
    def test_paste_last_uses_last_inserted_text(self):
        a = self.app
        a._run_paste(0)
        self.assertEqual(self.inserted, [])
        self.assertIn(("info", "Nothing to paste yet"), a.overlay.calls)
        a.last_text = "previous words"
        a._run_paste(0)
        self.assertEqual(self.inserted[-1][0], "previous words")
        self.assertTrue(self.inserted[-1][1]["require_release"])

    def test_tray_paste_refocuses_window_first(self):
        a = self.app
        a.last_text = "abc"
        with mock.patch.object(app_mod, "focus_window", return_value=False) as fw:
            a._run_paste(4242)
            fw.assert_called_once_with(4242)
        self.assertEqual(self.inserted, [])
        with mock.patch.object(app_mod, "focus_window", return_value=True):
            a._run_paste(4242)
        self.assertEqual(self.inserted[-1][0], "abc")

    def test_hotkey_callback_enqueues_paste(self):
        a = self.app
        a._last_ext_hwnd = 99
        a.paste_last()
        self.assertEqual(a._jobs.get_nowait(), ("paste", 99))


# ============================================================================ command mode questions (answer card)
MISROUTE_COMMANDS = ["Could you just shorten this?", "Can you help me rewrite this?", "Would you mind fixing the grammar?",
                     "Can we make this friendlier?", "Do this in bullet points", "Can you make this more formal?",
                     "Make it formal", "Translate to German"]
MISROUTE_QUESTIONS = ["How many hours is it from 7:30am to 5pm?", "What's 15% of 240?", "What does this mean?",
                      "Is this grammatically correct?", "Can you explain this", "Can you explain this?",
                      "Who wrote Pride and Prejudice?", "Ask what the capital of France is", "Does this sound rude?"]


class QuestionFlow(AppBase):
    def setUp(self):
        super().setUp()
        self.app.cleaner.answer.return_value = ("Jane Austen", {"llm": True, "ms": 9, "reason": ""})

    def say(self, text):
        self.app.stt.transcribe.return_value = SimpleNamespace(text=text, ms=5, dropped="")

    def test_question_answered_in_overlay_not_inserted(self):
        a = self.app
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        a.cleaner.command.assert_not_called()
        a.cleaner.answer.assert_called_once_with("Who wrote Pride and Prejudice?", "", "notepad.exe",
                                                 on_status=mock.ANY)
        self.capture.assert_not_called()                 # the question doesn't refer to any text
        self.assertEqual(self.inserted, [])
        self.assertEqual(a.overlay.answers, [("Who wrote Pride and Prejudice?", "Jane Austen", 4000 + 50 * 11)])
        self.assertEqual(a.overlay.calls[-1], ("answer", "Jane Austen"))     # no "hidden" after the card
        self.assertEqual(a.last_text, "Jane Austen")     # paste-last inserts the answer
        h = a.history.list()[0]
        self.assertEqual((h["style"], h["cleaned"]), ("command", "Jane Austen"))
        self.assertIn("[answer]", h["raw"])
        self.assertEqual(a.history.stats()["commands"], 1)
        self.assertGateIdle()

    def test_quick_answer_path_skips_cleaner_and_capture(self):
        a = self.app
        self.say("How many hours is it from 7:30am to 5pm?")
        self.speak("command")
        a.cleaner.answer.assert_not_called()
        a.cleaner.command.assert_not_called()
        self.capture.assert_not_called()
        self.assertEqual(a.overlay.answers[0][1], "9 hours 30 minutes (9.5 hours)")
        self.assertEqual(a.last_text, "9 hours 30 minutes (9.5 hours)")
        self.assertEqual(self.inserted, [])
        self.assertGateIdle()

    def test_ask_override_word_dropped(self):
        self.say("Ask what the capital of France is")
        self.speak("command")
        self.app.cleaner.answer.assert_called_once_with("What the capital of France is", "", "notepad.exe",
                                                        on_status=mock.ANY)
        self.assertEqual(self.app.overlay.answers[0][0], "What the capital of France is")

    def test_selection_captured_only_when_referenced(self):
        a = self.app
        self.say("What does this mean?")
        self.speak("command")
        a.cleaner.answer.assert_called_once_with("What does this mean?", "hey team hi", "notepad.exe",
                                                 on_status=mock.ANY)
        self.assertIn("on selection: 11 chars", a.history.list()[0]["raw"])
        # any other capture result: answered without the selection, never a failure
        for st in ("window", "busy", "uncertain", "none"):
            a.cleaner.answer.reset_mock()
            self.capture.return_value = (st, "")
            self.speak("command")
            a.cleaner.answer.assert_called_once_with("What does this mean?", "", "notepad.exe", on_status=mock.ANY)
        self.assertEqual(len(a.overlay.answers), 5)
        self.assertEqual(self.inserted, [])
        self.assertGateIdle()

    def test_selection_skipped_when_unsafe(self):
        a = self.app
        self.say("What does this mean?")
        self.mocks[2].return_value = False                # keys still held
        self.speak("command")
        self.mocks[2].return_value = True
        hw = iter([111, 222])                             # key-down, before the copy: window changed
        self.fg.side_effect = lambda: next(hw)
        self.speak("command")
        self.fg.side_effect = None
        self.mocks[4].return_value = ("code.exe", "x")    # generate-only app
        self.speak("command")
        self.capture.assert_not_called()
        self.assertEqual([c.args[1] for c in a.cleaner.answer.call_args_list], ["", "", ""])
        self.assertEqual(len(a.overlay.answers), 3)
        self.assertGateIdle()

    def test_answer_failure_shows_error_inserts_nothing(self):
        a = self.app
        a.cleaner.answer.return_value = ("", {"llm": False, "ms": 0, "reason": "AI model not ready"})
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertIn(("error", "Couldn't answer: AI model not ready"), a.overlay.calls)
        self.assertEqual(getattr(a.overlay, "answers", []), [])
        self.assertEqual((self.inserted, a.last_text), ([], ""))
        self.assertIn("command failed", a.history.list()[0]["cleaned"])
        self.assertEqual(a.history.stats()["commands"], 0)
        self.assertGateIdle()

    def test_toggle_off_keeps_old_behavior(self):
        a = self.app
        a.cfg.set("command_mode.answer_questions", False, save=False)
        self.say("What does this mean?")
        self.speak("command")
        a.cleaner.answer.assert_not_called()
        a.cleaner.command.assert_called_once_with("What does this mean?", "hey team hi", "notepad.exe",
                                                  on_status=mock.ANY)
        self.assertEqual(len(self.inserted), 1)
        self.say("How many hours is it from 7:30am to 5pm?")
        self.speak("command")
        self.assertEqual(len(self.inserted), 2)
        self.assertEqual(getattr(a.overlay, "answers", []), [])

    def test_misroute_table_through_run_command(self):
        a = self.app
        for text in MISROUTE_COMMANDS:
            self.say(text)
            self.speak("command")
        self.assertEqual(a.cleaner.command.call_count, len(MISROUTE_COMMANDS))
        self.assertEqual(len(self.inserted), len(MISROUTE_COMMANDS))
        self.assertEqual(getattr(a.overlay, "answers", []), [])
        for text in MISROUTE_QUESTIONS:
            self.say(text)
            self.speak("command")
        self.assertEqual(a.cleaner.command.call_count, len(MISROUTE_COMMANDS))
        self.assertEqual(len(self.inserted), len(MISROUTE_COMMANDS))
        self.assertEqual(len(a.overlay.answers), len(MISROUTE_QUESTIONS))
        self.assertEqual(a.cleaner.answer.call_count, len(MISROUTE_QUESTIONS) - 2)   # 2 answered locally
        self.assertGateIdle()

    def test_answer_shown_even_with_overlay_off(self):
        a = self.app
        a.cfg.set("ui.overlay", False, save=False)
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertEqual(len(a.overlay.answers), 1)

    def test_late_answer_not_shown_during_new_recording(self):
        a = self.app

        def answer(*x, **k):
            a._recording = True                 # the user started another recording while the LLM worked
            return "Jane Austen", {"llm": True, "ms": 9, "reason": ""}
        a.cleaner.answer.side_effect = answer
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertEqual(getattr(a.overlay, "answers", []), [])
        self.assertEqual(a._answer_until, 0.0)
        a._recording = False
        self.assertEqual(a.last_text, "Jane Austen")
        self.assertEqual(a.history.list()[0]["cleaned"], "Jane Austen")
        self.assertGateIdle()

    def test_late_answer_not_shown_after_newer_recording_released(self):
        a = self.app

        def answer(*x, **k):
            a._rec_id += 1                      # another recording started and was already released
            return "Jane Austen", {"llm": True, "ms": 9, "reason": ""}
        a.cleaner.answer.side_effect = answer
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertEqual(getattr(a.overlay, "answers", []), [])
        self.assertEqual(a.last_text, "Jane Austen")

    def test_answer_until_set_before_gate_release_and_toasts_wait(self):
        a = self.app
        seen = []
        a.overlay.show_answer = lambda q, ans, ms: seen.append((a.gate.busy(), a._answer_until - time.monotonic(), ms))
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        busy, left, ms = seen[0]
        self.assertTrue(busy)                                   # gate still held when the card is shown
        self.assertAlmostEqual(left, ms / 1000.0, delta=0.5)
        self.assertEqual(ms, min(15000, 4000 + 50 * len("Jane Austen")))
        self.assertGateIdle()
        with mock.patch.object(app_mod.QTimer, "singleShot") as ss:
            a._notify("info", "Model loaded")
            self.assertNotIn(("info", "Model loaded"), a.overlay.calls)
            delay = ss.call_args.args[0]
            self.assertGreater(delay, 4000)                     # re-checked after the card is gone
            self.assertLess(delay, ms + 1000)
        a._toast_timer = False
        a._answer_until = 0.0
        a._flush_toasts()
        self.assertIn(("info", "Model loaded"), a.overlay.calls)

    def test_long_answer_duration_capped(self):
        a = self.app
        a.cleaner.answer.return_value = ("x" * 1000, {"llm": True, "ms": 9, "reason": ""})
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertEqual(a.overlay.answers[0][2], 15000)

    def test_new_recording_clears_answer_until(self):
        a = self.app
        a._answer_until = time.monotonic() + 10
        a._do_start("command")
        self.assertEqual(a._answer_until, 0.0)
        a._do_cancel("esc")


class CalcCard(QuestionFlow):
    """What the card, the pill and the history say about a calculation (the Cleaner is mocked; its statuses and
    info["calc"] are tested in test_unit_calc_status)."""

    def answer_with(self, text, **info):
        self.app.cleaner.answer.return_value = (text, {"llm": True, "ms": 9, "reason": "", **info})

    def test_computed_answer_is_labelled_and_noted(self):
        a = self.app
        self.answer_with("12 inches", python=True, calc="ok")
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_CALCULATED])
        self.assertEqual(a.overlay.answers[0][1], "12 inches")
        self.assertIn("[answer]  [python]", a.history.list()[0]["raw"])

    def test_declined_answer_says_not_calculated(self):
        a = self.app
        self.answer_with("About 12 inches.", calc="declined")
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_NOT_CALCULATED])
        raw = a.history.list()[0]["raw"]
        self.assertIn(pycalc.NOTE_NOT_CALCULATED, raw)
        self.assertNotIn("[python]", raw)

    def test_plain_answer_keeps_the_plain_label(self):
        a = self.app
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertEqual(a.overlay.labels, ["Answer"])
        raw = a.history.list()[0]["raw"]
        self.assertNotIn(pycalc.NOTE_NOT_CALCULATED, raw)
        self.assertNotIn(pycalc.NOTE_EXACT, raw)

    def test_exact_local_answer_is_labelled_calculated(self):
        a = self.app
        self.say("How many hours is it from 7:30am to 5pm?")
        self.speak("command")
        a.cleaner.answer.assert_not_called()
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_CALCULATED])
        self.assertIn(pycalc.NOTE_EXACT, a.history.list()[0]["raw"])

    def test_failed_calculation_shows_an_error_never_a_number(self):
        a = self.app
        a.cleaner.answer.return_value = ("", {"llm": False, "ms": 0, "reason": pycalc.REASON_FAILED, "calc": "failed"})
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        self.assertIn(("error", "Couldn't answer: " + pycalc.REASON_FAILED), a.overlay.calls)
        self.assertEqual(getattr(a.overlay, "answers", []), [])
        self.assertEqual(a.last_text, "")
        self.assertGateIdle()

    def test_pill_shows_the_calculator_statuses_in_order(self):
        a = self.app

        def answer(*x, **k):
            k["on_status"](pycalc.STATUS_WRITING)
            k["on_status"](pycalc.STATUS_RETRY)
            k["on_status"](pycalc.STATUS_RUNNING)
            return "12 inches", {"llm": True, "ms": 9, "reason": "", "python": True, "calc": "ok"}
        a.cleaner.answer.side_effect = answer
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        seen = [c for c in a.overlay.calls if c[0] in ("processing", "answer")]
        self.assertEqual(seen[-4:], [("processing", pycalc.STATUS_WRITING), ("processing", pycalc.STATUS_RETRY),
                                     ("processing", pycalc.STATUS_RUNNING), ("answer", "12 inches")])

    def test_statuses_from_a_late_job_never_cover_a_new_recording(self):
        a = self.app

        def answer(*x, **k):
            a._rec_id += 1                      # another recording started meanwhile
            k["on_status"](pycalc.STATUS_WRITING)
            return "12 inches", {"llm": True, "ms": 9, "reason": "", "python": True, "calc": "ok"}
        a.cleaner.answer.side_effect = answer
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        self.assertNotIn(("processing", pycalc.STATUS_WRITING), a.overlay.calls)

    def test_calculation_without_a_question_word_gets_the_card(self):
        a = self.app
        self.answer_with("$36.75 each", python=True, calc="ok")
        self.say("If I split 147 dollars four ways how much does each person pay")
        self.speak("command")
        a.cleaner.command.assert_not_called()
        a.cleaner.answer.assert_called_once_with("If I split 147 dollars four ways how much does each person pay", "",
                                                 "notepad.exe", on_status=mock.ANY)
        self.assertEqual(self.inserted, [])
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_CALCULATED])

    def test_bare_conversion_is_still_typed(self):
        a = self.app
        a.cleaner.command.return_value = ("6.21 mi", {"llm": True, "ms": 7, "reason": "", "python": True, "calc": "ok"})
        self.say("convert 3 gigabytes to megabytes")
        self.speak("command")
        a.cleaner.answer.assert_not_called()
        self.assertEqual(self.inserted[0][0], "6.21 mi")
        self.assertIn("[python]", a.history.list()[0]["raw"])

    def test_typed_command_marks_a_declined_calculation(self):
        a = self.app
        statuses = []

        def command(*x, **k):
            k["on_status"](pycalc.STATUS_WRITING)
            statuses.append(pycalc.STATUS_WRITING)
            return "about 6 miles", {"llm": True, "ms": 7, "reason": "", "calc": "declined"}
        a.cleaner.command.side_effect = command
        self.say("convert 3 gigabytes to megabytes")
        self.speak("command")
        self.assertIn(("processing", pycalc.STATUS_WRITING), a.overlay.calls)
        self.assertIn(pycalc.NOTE_NOT_CALCULATED, a.history.list()[0]["raw"])
        self.assertEqual(a.overlay.calls[-1], ("info", pycalc.TYPED_NOT_CALCULATED))   # no card: the pill says it

    def test_typed_computed_result_shows_its_card(self):
        a = self.app
        a.cleaner.command.return_value = ("6.21 mi", {"llm": True, "ms": 7, "reason": "", "python": True, "calc": "ok"})
        self.say("convert 3 gigabytes to megabytes")
        self.speak("command")
        self.assertEqual(a.overlay.calls[-1], ("answer", "6.21 mi"))
        self.assertEqual(a.overlay.labels, [app_mod.CARD_TYPED_CALC])

    def test_searched_answer_after_a_decline_names_the_sites(self):
        a = self.app
        a.cfg.set("command_mode.web_search", True, save=False)

        def answer(q, sel, exe, web=None, on_status=None):
            web.searched, web.provider, web.domains = True, "searxng", ["nfl.com"]
            return "about 12 inches", {"llm": True, "ms": 9, "reason": "", "calc": "declined"}
        a.cleaner.answer.side_effect = answer
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        self.assertEqual(a.overlay.labels, ["Answer · nfl.com"])     # a web answer: its sources, not the calc label
        raw = a.history.list()[0]["raw"]
        self.assertIn("[answer, web: searxng]", raw)
        self.assertIn(pycalc.NOTE_NOT_CALCULATED, raw)

    def test_spoken_answers_get_the_same_label(self):
        a = self.app
        self.answer_with("12 inches", python=True, calc="ok")
        with mock.patch.object(a, "_speak_answer", return_value=3.0) as sp:
            self.say("What is a 20% tip on 63.50 dollars?")
            self.speak("command")
        sp.assert_called_once()
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_CALCULATED])
        self.assertEqual(a.overlay.answers[0][2], 5000)                 # kept up while it is read out

    def test_web_on_computed_answer_keeps_the_calculated_label(self):
        a = self.app
        a.cfg.set("command_mode.web_search", True, save=False)
        self.answer_with("12 inches", python=True, calc="ok")      # the calculator answered: no search ran
        self.say("What is a 20% tip on 63.50 dollars?")
        self.speak("command")
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_CALCULATED])
        self.assertIn("web", a.cleaner.answer.call_args.kwargs)


# ============================================================================ history stats + retention
class Stats(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "h.db"

    def test_stats_numbers_and_streak(self):
        h = History(path=self.path)
        today = dt.date(2026, 11, 8)
        ts = lambda d: time.mktime((today - dt.timedelta(days=d)).timetuple()) + 3600 * 12
        h.record_stats(words=120, audio_s=60, ts=ts(0))
        h.record_stats(words=30, audio_s=30, ts=ts(1))
        h.record_stats(kind="command", ts=ts(2))
        h.record_stats(words=1000, audio_s=300, ts=ts(10))       # outside the week, breaks the streak
        s = h.stats(today=today)
        self.assertEqual(s["total_words"], 1150)
        self.assertEqual(s["words_7d"], 150)
        self.assertEqual(s["dictations"], 3)
        self.assertEqual(s["commands"], 1)
        self.assertEqual(s["streak_days"], 3)
        self.assertAlmostEqual(s["avg_wpm"], round(1150 / (390 / 60), 1))
        self.assertAlmostEqual(s["time_saved_s"], 1150 / 40 * 60 - 390)
        # nothing yet today: the streak still counts up to yesterday
        self.assertEqual(h.stats(today=today + dt.timedelta(days=1))["streak_days"], 3)
        self.assertEqual(h.stats(today=today + dt.timedelta(days=2))["streak_days"], 0)

    def test_empty_stats(self):
        s = History(path=self.path).stats()
        self.assertEqual((s["total_words"], s["avg_wpm"], s["time_saved_s"], s["streak_days"]), (0, 0.0, 0.0, 0))

    def test_retention_and_max_entries(self):
        h = History(path=self.path, max_entries=3)
        for i in range(5):
            h.add(f"r{i}", f"c{i}")
        self.assertEqual([r["raw"] for r in h.list()], ["r4", "r3", "r2"])
        h._run(lambda c: c.execute("UPDATE history SET ts = ts - 10*86400 WHERE raw='r2'"))
        h.set_limits(3, 7)
        self.assertEqual([r["raw"] for r in h.list()], ["r4", "r3"])
        h2 = History(path=self.path, max_entries=100, retention_days=0)     # 0 = forever
        self.assertEqual(len(h2.list()), 2)
        # startup prune
        h2._run(lambda c: c.execute("UPDATE history SET ts = ts - 40*86400"))
        self.assertEqual(History(path=self.path, retention_days=30).list(), [])

    def test_stats_survive_history_off_and_pruning(self):
        h = History(path=self.path, max_entries=1)
        h.record_stats(words=5, audio_s=2)
        h.add("a", "b")
        h.clear()
        self.assertEqual(h.stats()["total_words"], 5)

    def test_backfill_from_existing_history(self):
        import sqlite3
        c = sqlite3.connect(str(self.path))
        c.executescript("CREATE TABLE history (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, app TEXT, "
                        "raw TEXT, cleaned TEXT, duration_s REAL, stt_ms INTEGER, cleanup_ms INTEGER, total_ms INTEGER);")
        c.execute("INSERT INTO history(ts,raw,cleaned,duration_s) VALUES(?,?,?,?)", (time.time(), "x", "one two three", 2.0))
        c.commit()
        c.close()
        s = History(path=self.path).stats()
        self.assertEqual((s["total_words"], s["dictations"]), (3, 1))
        self.assertEqual(History(path=self.path).stats()["total_words"], 3)     # backfill runs only once

    def test_pipeline_records_stats_even_with_history_disabled(self):
        from localflow.pipeline import Pipeline
        d = Path(tempfile.mkdtemp())
        cfg = Config(path=d / "c.json")
        cfg.set("history.enabled", False, save=False)
        h = History(path=self.path)
        stt = SimpleNamespace(transcribe=lambda *a, **k: SimpleNamespace(text="hello world again now", ms=1,
                                                                        dropped=""))
        cl = SimpleNamespace(clean=lambda raw, *a, **k: ("Hello world again now.", {"llm": True, "ms": 1, "reason": ""}))
        p = Pipeline(cfg, stt, cl, h, lambda *a, **k: {"ok": True})
        audio = (np.random.default_rng(1).standard_normal(16000 * 2) * 0.05).astype(np.float32)
        r = p.process(audio)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(h.list(), [])
        s = h.stats()
        self.assertEqual((s["total_words"], s["dictations"]), (4, 1))
        p.process(audio, insert=False)          # not inserted: not counted
        self.assertEqual(h.stats()["dictations"], 1)


# ============================================================================ questions + web search (command_mode.web_search)
class WebQuestionFlow(AppBase):
    def setUp(self):
        super().setUp()
        self.app.cleaner.answer.return_value = ("Jane Austen", {"llm": True, "ms": 9, "reason": ""})

    def say(self, text):
        self.app.stt.transcribe.return_value = SimpleNamespace(text=text, ms=5, dropped="")

    def web_on(self):
        self.app.cfg.set("command_mode.web_search", True, save=False)

    def real_cleaner(self, replies):
        """A real Cleaner (request building, Cleaner.answer) whose llama-server calls are faked."""
        c = cleanup.Cleaner(self.app.cfg)
        c.server.ready = True
        c.server.proc = None
        c.wants_calc = lambda *x, **k: False
        replies = list(replies)
        self.bodies = []

        def post(url, json=None, timeout=None):
            self.bodies.append(json)
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return FakeResp(r)
        c.http = SimpleNamespace(post=post)
        self.app.cleaner = c
        return c

    def test_off_by_default_no_network_at_all(self):
        a = self.app
        self.assertFalse(a.cfg.get("command_mode.web_search"))
        session = mock.Mock(side_effect=AssertionError("no HTTP session while web search is off"))
        built = []

        def make_search(**kw):
            built.append(kw)
            return websearch.WebSearch(session_factory=session, **kw)
        with mock.patch.object(app_mod, "WebSearch", side_effect=make_search), \
                mock.patch.object(app_mod.webanswer, "WebQuestion", side_effect=AssertionError("no web question")):
            for text in ("Who won the game last night?", "What is the latest Python version?"):
                self.say(text)
                self.speak("command")
            self.say("Search for the latest Python release")     # off: still a command, exactly as before
            self.speak("command")
        session.assert_not_called()
        self.assertEqual((built, a._websearch), ([], None))
        self.assertEqual([c.args for c in a.cleaner.answer.call_args_list],
                         [("Who won the game last night?", "", "notepad.exe"),
                          ("What is the latest Python version?", "", "notepad.exe")])
        self.assertTrue(all("web" not in c.kwargs for c in a.cleaner.answer.call_args_list))
        a.cleaner.command.assert_called_once()
        self.assertNotIn(("processing", twa.wa.STATUS_SEARCHING), a.overlay.calls)

    def test_on_a_question_gets_a_web_question(self):
        a = self.app
        self.web_on()
        self.say("Who won the game last night?")
        self.speak("command")
        args, kw = a.cleaner.answer.call_args
        self.assertEqual(args, ("Who won the game last night?", "", "notepad.exe"))
        web = kw["web"]
        self.assertIsInstance(web, app_mod.webanswer.WebQuestion)
        self.assertFalse(web.forced)
        self.assertIs(web.searcher, a._web_searcher())          # one searcher kept between questions
        self.assertEqual(a.overlay.answers[0][1], "Jane Austen")
        self.assertIn("[answer]", a.history.list()[0]["raw"])   # (mock cleaner: no search ran)
        self.assertGateIdle()

    def test_forced_and_forbidden_prefixes(self):
        a = self.app
        self.web_on()
        self.say("Search for the latest Python release")         # not a question by itself: the card anyway
        self.speak("command")
        a.cleaner.command.assert_not_called()
        args, kw = a.cleaner.answer.call_args
        self.assertEqual(args[0], "the latest Python release")
        self.assertTrue(kw["web"].forced)
        self.assertEqual(a.overlay.answers[-1][0], "Search for the latest Python release")
        a.cleaner.answer.reset_mock()
        self.say("Look up what's 15% of 240")                     # forced: not worked out locally
        self.speak("command")
        self.assertEqual(a.cleaner.answer.call_args.args[0], "what's 15% of 240")
        self.assertTrue(a.cleaner.answer.call_args.kwargs["web"].forced)
        a.cleaner.answer.reset_mock()
        self.say("No web, who wrote Pride and Prejudice?")       # forbidden: today's answer from memory
        self.speak("command")
        a.cleaner.answer.assert_called_once_with("who wrote Pride and Prejudice?", "", "notepad.exe",
                                                 on_status=mock.ANY)
        self.say("No web, what's 15% of 240?")
        self.speak("command")
        self.assertEqual(a.overlay.answers[-1][1], "36")
        a.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])
        self.assertGateIdle()

    def test_selection_questions_never_search(self):
        a = self.app
        self.web_on()
        self.say("What does this mean?")
        self.speak("command")
        a.cleaner.answer.assert_called_once_with("What does this mean?", "hey team hi", "notepad.exe",
                                                 on_status=mock.ANY)
        self.say("Search this paragraph for typos")               # about the selection: stays a command
        self.speak("command")
        a.cleaner.command.assert_called_once_with("Search this paragraph for typos", "hey team hi", "notepad.exe",
                                                  on_status=mock.ANY)
        self.assertEqual(a.cleaner.answer.call_count, 1)

    def test_currency_conversion_is_always_searched(self):
        a = self.app
        self.web_on()
        for text in ("Ugh. 20 GBP to JPY.", "What is twelve dollars in yen?"):
            a.cleaner.answer.reset_mock()
            self.say(text)                      # the first is not a question by itself: the card anyway
            self.speak("command")
            self.assertTrue(a.cleaner.answer.call_args.kwargs["web"].forced, text)
        a.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted, [])

    def test_editing_amounts_in_selected_text_stays_a_command(self):
        a = self.app
        self.web_on()
        self.say("Change 20 GBP to JPY")
        self.speak("command")
        a.cleaner.answer.assert_not_called()
        a.cleaner.command.assert_called_once_with("Change 20 GBP to JPY", "hey team hi", "notepad.exe",
                                                  on_status=mock.ANY)

    def test_currency_conversion_without_web_search_is_not_guessed(self):
        a = self.app
        self.real_cleaner([])                   # any model request would fail the test (no replies)
        self.say("20 GBP to JPY")
        self.speak("command")
        self.assertEqual(self.bodies, [])
        self.assertEqual(self.inserted, [])
        self.assertIn(("error", "Couldn't answer: " + pycalc.REASON_NEEDS_WEB), a.overlay.calls)
        self.assertGateIdle()

    def test_searcher_follows_the_settings(self):
        a = self.app
        s1 = a._web_searcher()
        self.assertIs(a._web_searcher(), s1)
        self.assertEqual([n for n, _f in s1.providers()], ["duckduckgo", "bing", "wikipedia"])
        a.cfg.set("command_mode.searxng_url", "10.0.0.2:8888", save=False)
        s2 = a._web_searcher()
        self.assertIsNot(s2, s1)
        self.assertEqual(s2.searxng_url, "http://10.0.0.2:8888")
        self.assertEqual([n for n, _f in s2.providers()][0], "searxng")

    # ---- a SearXNG server on the tailnet (localflow.tailnet)
    def fake_finder(self, server=None):
        """Replace the app's finder with one whose discovery is faked (records each run; never a real lookup)."""
        runs = []

        def discover(hosts, port):
            runs.append((list(hosts), port))
            return server
        self.app.search_finder = tailnet.ServerFinder(discover_fn=discover, interval_s=60)
        self.addCleanup(self.app.search_finder.configure, False)
        return runs

    def test_off_by_default_no_discovery_at_all(self):
        a = self.app
        self.assertFalse(a.cfg.get("command_mode.web_search"))
        self.assertTrue(a.cfg.get("command_mode.searxng_discover"))
        self.assertEqual(a.cfg.get("command_mode.searxng_url"), "")
        no = AssertionError("no lookup while web search is off")
        with mock.patch.object(tailnet, "discover", side_effect=no), \
                mock.patch.object(tailnet.subprocess, "run", side_effect=no), \
                mock.patch.object(tailnet.socket, "getaddrinfo", side_effect=no), \
                mock.patch.object(tailnet.requests, "Session", side_effect=no):
            a._sync_search_discovery()
            a._apply_config(lambda *path: True)         # any settings change
            self.say("Who won the game last night?")
            self.speak("command")
        self.assertEqual(a.search_finder.status(), ("off", None))
        self.assertEqual(a.search_server_status(), {"state": "off"})

    def test_discovery_follows_the_settings(self):
        a = self.app
        runs = self.fake_finder()
        self.web_on()
        a._sync_search_discovery()
        self.assertTrue(wait_until(lambda: runs == [(["hp", "searxng", "search"], 8888)]))
        self.assertTrue(wait_until(lambda: a.search_server_status() == {"state": "none"}))
        a.cfg.set("command_mode.searxng_url", "http://10.0.0.2:8888", save=False)    # a typed address: no discovery
        a._sync_search_discovery()
        self.assertEqual((a.search_finder.status()[0], a.search_server_status()),
                         ("off", {"state": "custom", "url": "http://10.0.0.2:8888"}))
        a.cfg.set("command_mode.searxng_url", "", save=False)
        a.cfg.set("command_mode.searxng_discover", False, save=False)
        a._sync_search_discovery()
        self.assertEqual((a.search_finder.status()[0], a.search_server_status()), ("off", {"state": "manual"}))
        a.cfg.set("command_mode.searxng_discover", True, save=False)
        a.cfg.set("command_mode.searxng_discover_hosts", ["Search", "bad name"], save=False)
        a.cfg.set("command_mode.searxng_discover_port", 9000, save=False)
        a._sync_search_discovery()
        self.assertTrue(wait_until(lambda: (["search"], 9000) in runs))
        a.cfg.set("command_mode.web_search", False, save=False)
        a._sync_search_discovery()
        self.assertEqual(a.search_finder.status(), ("off", None))

    def test_found_server_is_used_and_never_saved(self):
        a = self.app
        server = tailnet.Server("http://100.82.1.2:8888", "hp search", "hp.example.ts.net", "100.82.1.2")
        self.fake_finder(server)
        self.web_on()
        a._sync_search_discovery()
        self.assertTrue(wait_until(lambda: a.search_finder.current() == server))
        self.assertEqual(a.search_server_status(), {"state": "found", "name": "hp search",
                                                    "host": "hp.example.ts.net"})
        s = a._web_searcher()
        self.assertEqual(s.searxng_url, "")
        self.assertEqual([n for n, _f in s.providers()][0], "searxng")
        a.cfg.save()
        saved = a.cfg.path.read_text(encoding="utf-8")
        self.assertNotIn("100.82.1.2", saved)
        self.assertNotIn("hp.example.ts.net", saved)
        self.assertNotIn("hp search", saved)
        self.assertEqual(a.cfg.get("command_mode.searxng_url"), "")

    def test_found_server_named_in_history(self):
        a = self.app
        self.web_on()
        self.real_cleaner(["SEARCH: super bowl 2026 winner", "The Seattle Seahawks won Super Bowl LX."])
        fs = twa.FakeSearch([websearch.Result("Super Bowl LX - Wikipedia", "https://en.wikipedia.org/wiki/Super_Bowl_LX",
                                              "Seattle won the Super Bowl")], server="hp search")
        a._web_searcher = lambda: fs
        self.say("Who won the last Super Bowl?")
        self.speak("command")
        raw = a.history.list()[0]["raw"]
        self.assertIn("[answer, web: searxng 'hp search' on Tailscale]", raw)
        self.assertEqual(a.overlay.labels[-1], "Answer · en.wikipedia.org")
        self.assertGateIdle()

    def test_searched_answer_end_to_end(self):
        a = self.app
        self.web_on()
        self.real_cleaner(["SEARCH: super bowl 2026 winner", "The Seattle Seahawks won Super Bowl LX."])
        fs = twa.FakeSearch([websearch.Result("Super Bowl LX - Wikipedia", "https://en.wikipedia.org/wiki/Super_Bowl_LX",
                                              "Seattle won the Super Bowl"),
                             websearch.Result("Super Bowl LX recap", "https://www.nfl.com/news/sb-lx", "Seattle beat")])
        a._web_searcher = lambda: fs
        self.say("Who won the last Super Bowl?")
        self.speak("command")
        calls = a.overlay.calls
        i = calls.index(("processing", "Searching the web…"))
        self.assertEqual(calls[i + 1], ("processing", "Reading results…"))
        self.assertEqual(a.overlay.answers[-1][:2], ("Who won the last Super Bowl?",
                                                     "The Seattle Seahawks won Super Bowl LX."))
        self.assertEqual(a.last_text, "The Seattle Seahawks won Super Bowl LX.")    # paste-last inserts it
        raw = a.history.list()[0]["raw"]
        self.assertIn("[answer, web: searxng]", raw)
        self.assertIn("[sources: en.wikipedia.org, nfl.com]", raw)
        self.assertEqual(a.overlay.labels[-1], "Answer · en.wikipedia.org, nfl.com")    # the pill names the sites
        self.assertEqual(fs.queries, ["super bowl 2026 winner"])
        self.assertIn("<sources>", self.bodies[-1]["messages"][-1]["content"])
        self.assertEqual(self.inserted, [])
        self.assertGateIdle()

    def test_search_that_found_nothing_keeps_the_plain_pill(self):
        a = self.app
        self.web_on()
        self.real_cleaner(["SEARCH: super bowl 2026 winner", "The web search did not find the winner."])
        fs = twa.FakeSearch([websearch.Result("Super Bowl LX - Wikipedia", "https://en.wikipedia.org/wiki/Super_Bowl_LX",
                                              "Super Bowl LX is the championship game")])
        a._web_searcher = lambda: fs
        self.say("Who won the last Super Bowl?")
        self.speak("command")
        self.assertEqual(a.overlay.answers[-1][1], "The web search did not find the winner.")
        self.assertEqual(a.overlay.labels[-1], "Answer")        # nothing was taken from the sites
        self.assertIn("[answer, web: searxng]", a.history.list()[0]["raw"])     # the history still says it searched
        self.assertGateIdle()

    def test_search_failure_answers_from_memory_end_to_end(self):
        a = self.app
        self.web_on()
        self.real_cleaner(["SEARCH: super bowl winner", "The Kansas City Chiefs, as far as I know."])
        a._web_searcher = lambda: twa.FakeSearch([], error="searxng: ConnectionError")
        self.say("Who won the last Super Bowl?")
        self.speak("command")
        self.assertEqual(a.overlay.answers[-1][1], "The Kansas City Chiefs, as far as I know.")
        self.assertEqual(a.overlay.labels[-1], "Answer")        # from memory: no sites on the pill
        raw = a.history.list()[0]["raw"]
        self.assertIn("[answer]", raw)
        self.assertNotIn("web:", raw)
        self.assertNotIn(("processing", "Reading results…"), a.overlay.calls)
        self.assertEqual([c for c in a.overlay.calls if c[0] == "processing"][-1], ("processing", "Working…"))
        self.assertNotIn("<sources>", self.bodies[-1]["messages"][-1]["content"])
        self.assertGateIdle()

    def test_newer_recording_wins_during_a_search(self):
        a = self.app
        self.web_on()
        self.real_cleaner(["SEARCH: super bowl winner", "The Seattle Seahawks."])
        fs = twa.FakeSearch([websearch.Result("Super Bowl LX", "https://en.wikipedia.org/wiki/Super_Bowl_LX",
                                              "Seattle won the super bowl")])
        search = fs.search

        def slow_search(*x, **k):
            a._rec_id += 1                  # the user started (and released) another recording meanwhile
            return search(*x, **k)
        fs.search = slow_search
        a._web_searcher = lambda: fs
        self.say("Who won the last Super Bowl?")
        self.speak("command")
        self.assertNotIn(("processing", "Reading results…"), a.overlay.calls)   # its pill wins
        self.assertEqual(getattr(a.overlay, "answers", []), [])
        self.assertEqual(a.last_text, "The Seattle Seahawks.")


# ============================================================================ Cleaner.command (mock HTTP)
class FakeResp:
    def __init__(self, content, finish="stop"):
        self._j = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}

    def raise_for_status(self):
        pass

    def json(self):
        return self._j


class CleanerCommand(unittest.TestCase):
    def make(self, model="models/LFM3-1.7B-Q8_0.gguf"):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
        cfg.set("cleanup.model_path", model, save=False)
        c = cleanup.Cleaner(cfg)
        c.server.ready = True
        c.server.loaded_model  # noqa: B018 (property exists)
        c.server.proc = None
        self.bodies = []
        return c

    def post(self, content, finish="stop"):
        def f(url, json=None, timeout=None):
            self.bodies.append((json, timeout))
            return FakeResp(content, finish)
        return f

    def test_word_stops_dropped_tag_stops_kept(self):
        c = self.make()
        with mock.patch.object(type(c.server), "loaded_model", new_callable=mock.PropertyMock,
                               return_value=None):
            c.http = SimpleNamespace(post=self.post("Note: done.\n\nActually fine."))
            out, info = c.command("rewrite", "some text here", "notepad.exe")
        body, timeout = self.bodies[0]
        self.assertEqual(out, "Note: done.\n\nActually fine.")
        self.assertTrue(info["llm"])
        self.assertTrue(body["stop"])
        self.assertTrue(all(s.startswith("<") for s in body["stop"]))
        self.assertEqual(timeout, 30.0)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIn("<selection>\nsome text here\n</selection>", body["messages"][1]["content"])

    def test_raw_reasoning_format_keeps_first_line_indent(self):
        # llama-server's reasoning parser lstrips content after <think></think>: commands ask for the raw text
        c = self.make()
        c.http = SimpleNamespace(post=self.post("<think></think>        return result"))
        out, info = c.command("fix the typo", "        retrun result", "Code.exe")
        self.assertEqual(out, "        return result")
        self.assertEqual(self.bodies[-1][0]["reasoning_format"], "none")
        c.http = SimpleNamespace(post=self.post("<think></think>\tif x:\n\t\tpass"))
        out, _ = c.command("indent this by one tab", "if x:\n\tpass", "")
        self.assertEqual(out, "\tif x:\n\t\tpass")
        # thinking on: the server must split the reasoning, so the default parser is kept
        c.cfg.set("cleanup.model_reasoning", {"LFM3-1.7B-Q8_0.gguf": {"enabled": True, "budget": 256}}, save=False)
        self.assertGreater(c.reasoning_budget(), 0)
        body, _t, _w = c.command_request("fix the typo", "x", "")
        self.assertNotIn("reasoning_format", body)

    def test_max_tokens_and_generate_only(self):
        c = self.make("models/Qwen3.5-4B-Q8_0.gguf")
        c.http = SimpleNamespace(post=self.post("ok"))
        c.command("shorten", "x" * 3500, "")
        self.assertEqual(self.bodies[-1][0]["max_tokens"], 2500)
        c.command("shorten", "short", "")
        self.assertEqual(self.bodies[-1][0]["max_tokens"], 256)
        c.command("write a haiku", "", "")
        self.assertEqual(self.bodies[-1][0]["max_tokens"], 768)
        self.assertNotIn("stop", self.bodies[-1][0])
        self.assertIn("<instruction>write a haiku</instruction>\n<selection></selection>",
                      self.bodies[-1][0]["messages"][1]["content"])
        out, info = c.command("shorten", "x" * 40000, "")          # does not fit the 8k context
        self.assertEqual(out, "")
        self.assertIn("too long", info["reason"])

    def test_failures_return_empty(self):
        c = self.make()
        c.http = SimpleNamespace(post=self.post("half an ans", finish="length"))
        self.assertEqual(c.command("x", "y", "")[0], "")
        c.http = SimpleNamespace(post=self.post("<think>only thinking"))
        self.assertEqual(c.command("x", "y", "")[0], "")

        def boom(*a, **k):
            raise cleanup.requests.Timeout("slow")
        c.http = SimpleNamespace(post=boom)
        out, info = c.command("x", "y", "")
        self.assertEqual((out, info["reason"]), ("", "AI request timed out"))
        c.server.suspended = True
        self.assertIn("game mode", c.command("x", "y", "")[1]["reason"])
        c.server.suspended = False
        c.cfg.set("cleanup.enabled", False, save=False)
        self.assertIn("disabled", c.command("x", "y", "")[1]["reason"])

    def test_no_selection_sentinel_and_prompt_leak(self):
        c = self.make()
        c.http = SimpleNamespace(post=self.post("NO_SELECTION"))
        self.assertEqual(c.command("make this formal", "", ""), ("", mock.ANY))
        self.assertEqual(c.command("make this formal", "", "")[1]["reason"], "nothing selected")
        c.http = SimpleNamespace(post=self.post("[APP: NOTEPAD.EXE]\n[INSTRUCTION: MAKE THIS ALL UPPERCASE]"))
        self.assertEqual(c.command("make this all uppercase", "", "")[0], "")
        c.http = SimpleNamespace(post=self.post("<instruction>x</instruction> HELLO"))
        self.assertEqual(c.command("x", "hello", "")[0], "")            # echoed instruction tag: rejected
        c.http = SimpleNamespace(post=self.post("<selection>\nHELLO\n</selection>"))
        self.assertEqual(c.command("x", "hello", "")[0], "HELLO")       # a wrapped selection is just unwrapped

    def test_not_ready_waits_then_gives_up(self):
        c = self.make()
        c.server.ready = False
        c.server.failed = None
        with mock.patch.object(cleanup.time, "monotonic", side_effect=[0.0, 0.0, 99.0, 99.0, 99.0]):
            out, info = c.command("x", "y", "")
        self.assertEqual((out, info["reason"]), ("", "AI model not ready"))

    def test_tidy_output(self):
        t = cleanup.tidy_command_output
        self.assertEqual(t("```\nhello\n```", "hi\n"), "hello\n")
        self.assertEqual(t("```\nhello\n```", "```\nhi\n```"), "```\nhello\n```")
        self.assertEqual(t('"Hello there."', "  hi there"), "  Hello there.")
        self.assertEqual(t('"Hello"', '"hi"'), '"Hello"')
        self.assertEqual(t("<selection>Done</selection>", "x"), "Done")
        self.assertEqual(t("<think>hm</think>A list:\n- a\n- b", ""), "A list:\n- a\n- b")

    def test_tidy_keeps_deliberate_changes(self):
        t = cleanup.tidy_command_output
        # asked to remove indentation / trailing blank lines: not undone (one line break kept for a whole line)
        self.assertEqual(t("x = 1\ny = 2", "    x = 1\n    y = 2\n\n\n", "remove the indentation"), "x = 1\ny = 2\n")
        # asked to quote: the quotes stay
        self.assertEqual(t('"hello world"', "hello world", "put this in quotes"), '"hello world"')
        # model kept its own indentation: not doubled
        self.assertEqual(t("    y = 1", "    x = 1", "rename x to y"), "    y = 1")
        self.assertEqual(t("y = 1", "    x = 1", "rename x to y"), "    y = 1")
        self.assertEqual(t("use New;", "    use Old;", "rename the namespace to new"), "    use New;")   # not "space"
        self.assertEqual(t("x", "    y", "convert tabs to spaces"), "x")

    def test_fence_request_regex(self):
        r = cleanup._FENCE_REQUEST_RE
        for ins in ("paste a python snake game here in a code block", "put it in a codeblock", "Code-Block please",
                    "write it fenced", "use a code fence", "wrap it in a fence", "in triple backticks",
                    "wrap the result in backticks", "format it as markdown code", "IN A CODE BLOCK", "with ``` around it",
                    "fence this Python snippet", "fence the result", "fence the whole sql query"):
            self.assertTrue(r.search(ins), ins)
        for ins in ("write some python code", "code", "python code for a snake game", "write a function", "fix this code",
                    "a poem about a white picket fence", "make the code blocky", "put the name in single backticks",
                    "fence the yard with wood", "they fence in the garden"):
            self.assertFalse(r.search(ins), ins)

    def test_tidy_keeps_requested_fence(self):
        t = cleanup.tidy_command_output
        fenced = "```python\nprint('hi')\n```"
        self.assertEqual(t(fenced, "", "paste a python snake game here in a code block"), fenced)
        self.assertEqual(t(fenced, "", "write it in triple backticks"), fenced)
        self.assertEqual(t(fenced, "", "write some python code"), "print('hi')")
        self.assertEqual(t(fenced, "x = 1", "rewrite this in python"), "print('hi')")
        self.assertEqual(t(fenced, "```\nx = 1\n```", "rewrite this"), fenced)

    def test_command_prompt_allows_requested_fence(self):
        self.assertIn("unless the selection was one or the instruction asks for one", cleanup.COMMAND_SYSTEM_PROMPT)

    def test_overrides_cannot_raise_max_tokens(self):
        c = self.make("models/Qwen3.5-4B-Q8_0.gguf")
        c.cfg.set("cleanup.model_request", {"Qwen3.5-4B-Q8_0.gguf": {"max_tokens": 20000, "top_k": 5}}, save=False)
        with mock.patch.object(type(c.server), "loaded_model", new_callable=mock.PropertyMock, return_value=None):
            c.http = SimpleNamespace(post=self.post("ok"))
            c.command("write an essay", "", "")
        body = self.bodies[-1][0]
        self.assertEqual(body["max_tokens"], 768)
        self.assertEqual(body["top_k"], 5)                      # other per-model extras still apply


class CleanerAnswer(unittest.TestCase):
    make = CleanerCommand.make
    post = CleanerCommand.post
    NOW = dt.datetime(2026, 11, 10, 15, 42)

    def test_request_body(self):
        c = self.make()
        c.http = SimpleNamespace(post=self.post("<think></think>**About 384,400 km.**"))
        out, info = c.answer("How far is the moon?", "", "notepad.exe", now=self.NOW)
        self.assertEqual(out, "About 384,400 km.")
        self.assertTrue(info["llm"])
        body, timeout = self.bodies[-1]
        self.assertEqual(body["messages"][0], {"role": "system", "content": cleanup.ANSWER_SYSTEM_PROMPT})
        self.assertEqual(body["messages"][1]["content"],
                         "<now>Tuesday, November 10, 2026, 3:42 PM</now>\n<app>notepad.exe</app>\n"
                         "<question>How far is the moon?</question>")
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(timeout, 30.0)
        self.assertEqual(body["reasoning_format"], "none")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertFalse(body["stream"])
        c.cfg.set("command_mode.answer_max_tokens", 100, save=False)
        c.cfg.set("command_mode.timeout_s", 12, save=False)
        c.answer("What does this mean?", "carpe\r\ndiem", "", now=dt.datetime(2026, 1, 3, 0, 5))
        body, timeout = self.bodies[-1]
        self.assertEqual(body["messages"][1]["content"],
                         "<now>Saturday, January 3, 2026, 12:05 AM</now>\n<app>unknown</app>\n"
                         "<question>What does this mean?</question>\n<selection>\ncarpe\ndiem\n</selection>")
        self.assertEqual((body["max_tokens"], timeout), (100, 12.0))

    def test_answer_prompt(self):
        p = cleanup.ANSWER_SYSTEM_PROMPT
        for s in ("<question>", "<now>", "<selection>", "60 words", "no markdown", "not sure"):
            self.assertIn(s, p)
        self.assertNotEqual(p, cleanup.COMMAND_SYSTEM_PROMPT)

    def test_failure_reasons(self):
        c = self.make()
        c.http = SimpleNamespace(post=self.post("half an ans", finish="length"))
        self.assertEqual(c.answer("q?")[1]["reason"], "answer too long (cut off)")
        for empty in ("<think>only thinking", "<think></think>   ", "", "**  **"):
            c.http = SimpleNamespace(post=self.post(empty))
            out, info = c.answer("q?")
            self.assertEqual((out, info["reason"]), ("", "empty answer"), empty)

        def boom(*a, **k):
            raise cleanup.requests.Timeout("slow")
        c.http = SimpleNamespace(post=boom)
        self.assertEqual(c.answer("q?")[1]["reason"], "AI request timed out")

        def refused(*a, **k):
            raise cleanup.requests.ConnectionError("down")
        c.http = SimpleNamespace(post=refused)
        with mock.patch.object(c, "_recover") as rec:
            out, info = c.answer("q?")
        self.assertEqual((out, info["reason"]), ("", "error: ConnectionError"))
        rec.assert_called_once()
        out, info = c.answer("q?", "x" * 40000)
        self.assertIn("too long", info["reason"])
        c.server.suspended = True
        self.assertIn("game mode", c.answer("q?")[1]["reason"])
        c.server.suspended = False
        c.cfg.set("cleanup.enabled", False, save=False)
        self.assertIn("disabled", c.answer("q?")[1]["reason"])

    def test_not_ready_waits_then_gives_up(self):
        c = self.make()
        c.server.ready = False
        c.server.failed = None
        with mock.patch.object(cleanup.time, "monotonic", side_effect=[0.0, 0.0, 99.0, 99.0, 99.0]):
            out, info = c.answer("q?")
        self.assertEqual((out, info["reason"]), ("", "AI model not ready"))


# ============================================================================ inserter strict paths (mocked Win32)
class InserterStrict(unittest.TestCase):
    def setUp(self):
        from localflow import inserter
        self.ins = inserter
        self.sent = []
        self.restored = []
        self.fg = [111]
        p = [mock.patch.object(inserter, "wait_modifiers_released", return_value=True),
             mock.patch.object(inserter, "foreground_hwnd", side_effect=lambda: self.fg[0]),
             mock.patch.object(inserter, "save_clipboard_checked", return_value=[(13, b"o\x00\x00\x00")]),
             mock.patch.object(inserter, "set_clipboard_text", return_value=True),
             mock.patch.object(inserter, "_paste_keystroke", side_effect=lambda: self.sent.append("paste")),
             mock.patch.object(inserter, "_copy_keystroke", side_effect=lambda: self.sent.append("copy")),
             mock.patch.object(inserter, "type_text", side_effect=lambda t: self.sent.append("type")),
             mock.patch.object(inserter, "restore_clipboard",
                               side_effect=lambda s: self.restored.append(s) or True),
             mock.patch.object(inserter, "_open_clipboard", return_value=True),
             mock.patch.object(inserter.u32, "EmptyClipboard", create=True),
             mock.patch.object(inserter.u32, "CloseClipboard", create=True)]
        self.m = [x.start() for x in p]
        self.addCleanup(lambda: [x.stop() for x in p])

    def test_insert_refuses_when_target_lost_focus(self):
        self.fg[0] = 222
        r = self.ins.insert_text("hi", restore_delay_ms=0, require_release=True, target_hwnd=111)
        self.assertEqual((r["ok"], r["reason"]), (False, "window changed"))
        self.assertEqual(self.sent, [])
        r = self.ins.insert_text("hi", mode="type", require_release=True, target_hwnd=111)
        self.assertEqual(self.sent, [])
        self.fg[0] = 111
        r = self.ins.insert_text("hi", restore_delay_ms=0, require_release=True, target_hwnd=111)
        self.assertTrue(r["ok"])
        self.assertEqual(self.sent, ["paste"])

    def test_focus_lost_after_clipboard_set_restores_original(self):
        seq = iter([111, 222])            # ok before set_clipboard_text, changed right before the keystroke
        self.m[1].side_effect = lambda: next(seq)
        r = self.ins.insert_text("hi", restore_delay_ms=0, require_release=True, target_hwnd=111)
        self.assertFalse(r["ok"])
        self.assertEqual(self.sent, [])
        self.assertEqual(self.restored, [[(13, b"o\x00\x00\x00")]])

    def test_clipboard_snapshot_failure(self):
        self.m[2].return_value = None
        r = self.ins.insert_text("hi", restore_delay_ms=0, require_release=True)
        self.assertEqual((r["ok"], r["reason"]), (False, "clipboard busy"))
        self.assertEqual(self.sent, [])
        r = self.ins.insert_text("hi", restore_delay_ms=0)       # dictation: pastes, but never empties the clipboard
        self.assertTrue(r["ok"])
        self.assertEqual(self.sent, ["paste"])
        self.assertEqual(self.restored, [])

    def test_capture_window_changed_restores_and_skips_copy(self):
        seq = iter([111, 222])            # ok before marking, changed before Ctrl+C
        self.m[1].side_effect = lambda: next(seq)
        self.assertEqual(self.ins.capture_selection(50, target_hwnd=111), ("window", ""))
        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.restored), 1)

    def test_capture_restore_failure_aborts(self):
        self.m[7].side_effect = lambda s: False
        with mock.patch.object(self.ins.u32, "GetClipboardSequenceNumber", side_effect=[1, 2, 2]), \
                mock.patch.object(self.ins, "read_clipboard_text", return_value="selected"):
            self.assertEqual(self.ins.capture_selection(200, target_hwnd=111), ("busy", ""))
        self.assertEqual(self.sent, ["copy"])

    def test_post_paste_restore_retries_while_busy(self):
        results = iter([False, False, True])
        self.m[7].side_effect = lambda s: self.restored.append(s) or next(results)
        with mock.patch.object(self.ins.u32, "GetClipboardSequenceNumber", return_value=5):
            r = self.ins.insert_text("hi", restore_delay_ms=0, require_release=True, target_hwnd=111)
        self.assertTrue(r["ok"])
        self.assertEqual(len(self.restored), 3)

    def test_post_paste_restore_skipped_when_user_copied(self):
        with mock.patch.object(self.ins.u32, "GetClipboardSequenceNumber", side_effect=[5, 9]):
            self.ins.insert_text("hi", restore_delay_ms=0, require_release=True, target_hwnd=111)
        self.assertEqual(self.restored, [])

    def test_capture_text(self):
        with mock.patch.object(self.ins.u32, "GetClipboardSequenceNumber", side_effect=[1, 2, 2]), \
                mock.patch.object(self.ins, "read_clipboard_text", return_value="selected"):
            self.assertEqual(self.ins.capture_selection(200, target_hwnd=111), ("text", "selected"))
        self.assertEqual(len(self.restored), 1)


if __name__ == "__main__":
    unittest.main()
