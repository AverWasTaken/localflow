"""Offline tests: a command-mode answer never silently disappears (the owner's "the pill goes away with no answer")."""
import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import app as app_mod, fieldprobe, pycalc  # noqa: E402
from tests import test_unit_command as tuc  # noqa: E402

END = ("answer", "error", "info")


class _Base(tuc.AppBase):
    def setUp(self):
        super().setUp()
        self.capture.return_value = ("none", "")
        self.copied = []
        p = mock.patch.object(app_mod, "set_clipboard_text", side_effect=lambda t, **k: self.copied.append(t) or True)
        p.start()
        self.patches.append(p)

    def say(self, text):
        self.app.stt.transcribe.return_value = SimpleNamespace(text=text, ms=5, dropped="")

    def answers(self):
        return getattr(self.app.overlay, "answers", [])

    def shown(self):
        return [a[1] for a in self.answers()]

    def flush(self):
        self.app._answer_until = 0.0
        self.app._toast_timer = True        # no Qt timer in the test
        self.app._flush_toasts()


class TheReports(_Base):
    def test_lost_what_is_gets_the_card_and_the_right_number(self):
        a = self.app
        self.say("9'3' in inches in inches.")
        self.speak("command")
        self.assertEqual(self.shown(), ["111 inches (9 ft 3 in)"])
        self.assertEqual(a.overlay.labels, [pycalc.LABEL_CALCULATED])
        self.assertEqual(self.inserted, [])
        a.cleaner.command.assert_not_called()
        a.cleaner.answer.assert_not_called()
        self.assertIn("[answer]", a.history.list()[0]["raw"])
        self.assertIn(pycalc.NOTE_EXACT, a.history.list()[0]["raw"])

    def test_clear_question(self):
        self.say("What is 10 foot 3 inches in inches?")
        self.speak("command")
        self.assertEqual(self.shown(), ["123 inches"])

    def test_unsupported_bare_conversion_gets_the_card_too(self):
        self.app.cleaner.answer.return_value = ("3000 megabytes", {"llm": True, "ms": 9, "reason": "", "python": True, "calc": "ok"})
        self.say("3 gigabytes in megabytes")
        self.speak("command")
        self.assertEqual(self.shown(), ["3000 megabytes"])
        self.assertEqual(self.inserted, [])

    def test_answer_questions_off_still_types_the_exact_result(self):
        self.app.cfg.set("command_mode.answer_questions", False, save=False)
        self.say("9'3' in inches")
        self.speak("command")
        self.app.cleaner.command.assert_not_called()
        self.assertEqual(self.inserted[0][0], "111 inches")
        self.assertEqual(self.shown(), ["111 inches"])
        self.assertIn(pycalc.NOTE_EXACT, self.app.history.list()[0]["raw"])


class HalfHeard(_Base):
    def test_a_torn_conversion_says_what_was_heard_and_types_nothing(self):
        self.say("9 foot 3 inches.")
        self.speak("command")
        self.assertEqual(self.app.overlay.calls[-1], ("error", "Heard “9 foot 3 inches”, say it again"))
        self.assertEqual(self.inserted, [])
        self.app.cleaner.command.assert_not_called()

    def test_slip(self):
        self.say("9 for 3 inches in inches")
        self.speak("command")
        self.assertEqual(self.shown(), ["111 inches (9 ft 3 in)"])


class TypedCommands(_Base):
    def test_text_box_gets_the_text_and_the_pill_says_so(self):
        self.say("write a greeting")
        self.speak("command")
        self.assertEqual(len(self.inserted), 1)
        self.assertEqual(self.app.overlay.calls[-1], ("info", app_mod.CARD_TYPED))

    def test_no_text_field_shows_and_copies_the_result(self):
        self.field = fieldprobe.NONE
        self.say("write a greeting")
        self.speak("command")
        self.assertEqual(self.shown(), ["Dear team, hello."])
        self.assertEqual(self.app.overlay.labels, [app_mod.CARD_COPIED])
        text, kw = self.inserted[0]         # same as a dictation: pasted, clipboard kept
        self.assertFalse(kw["restore"])
        self.assertTrue(kw["require_release"])
        self.assertEqual(kw["target_hwnd"], 111)

    def test_desktop_copies_without_a_keystroke(self):
        self.field, self.shell = fieldprobe.NONE, True
        self.say("write a greeting")
        self.speak("command")
        self.assertEqual((self.inserted, self.copied), ([], ["Dear team, hello."]))
        self.assertEqual(self.shown(), ["Dear team, hello."])

    def test_unknown_field_types_and_shows(self):
        self.field = fieldprobe.UNKNOWN
        self.say("write a greeting")
        self.speak("command")
        self.assertEqual(len(self.inserted), 1)
        self.assertEqual(self.shown(), ["Dear team, hello."])
        self.assertEqual(self.app.overlay.labels, [app_mod.CARD_TYPED])

    def test_convert_types_the_exact_result_unless_text_is_selected(self):
        self.say("convert 9'3\" to inches")
        self.speak("command")
        self.assertEqual(self.inserted[0][0], "111 inches")
        self.assertEqual(self.app.overlay.labels, [app_mod.CARD_TYPED_CALC])
        self.app.cleaner.command.assert_not_called()
        self.capture.return_value = ("text", "some text")
        self.speak("command")
        self.app.cleaner.command.assert_called_once()

    def test_long_text_is_not_repeated_in_the_card(self):
        self.field = fieldprobe.UNKNOWN
        self.app.cleaner.command.return_value = ("word " * 100, {"llm": True, "ms": 7, "reason": ""})
        self.say("write a long greeting")
        self.speak("command")
        self.assertEqual(self.app.overlay.calls[-1], ("info", app_mod.CARD_TYPED))

    def test_selection_rewrite_stays_quiet_but_visible(self):
        self.field = fieldprobe.UNKNOWN
        self.capture.return_value = ("text", "hey team")
        self.say("make it formal")
        self.speak("command")
        self.assertEqual(self.app.overlay.calls[-1], ("info", app_mod.CARD_TYPED))

    def test_focus_lost_says_why(self):
        self.fg.side_effect = [111, 111, 222]       # at the start, before the copy, after the model
        self.say("write a greeting")
        self.speak("command")
        self.assertEqual(self.inserted, [])
        self.assertEqual(self.app.overlay.calls[-1][0], "error")
        self.assertIn("Window changed", self.app.overlay.calls[-1][1])


class FailedQuestions(_Base):
    """Every failure of a question leaves an error with the reason on screen."""

    def test_reasons(self):
        for why in ("empty answer", "AI request timed out", "calculation failed", "AI model not ready",
                    "answer too long (cut off)", "error: ConnectionError", ""):
            with self.subTest(why):
                self.app.overlay.calls.clear()
                self.app.cleaner.answer.return_value = ("", {"llm": False, "ms": 3, "reason": why})
                self.say("Who wrote Pride and Prejudice?")
                self.speak("command")
                self.assertEqual(self.app.overlay.calls[-1], ("error", f"Couldn't answer: {why or 'no answer'}"))
                self.assertGateIdle()

    def test_exception(self):
        self.app.cleaner.answer.side_effect = RuntimeError("boom")
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        self.assertEqual(self.app.overlay.calls[-1], ("error", "Command failed"))

    def test_python_error_or_timeout_end_to_end(self):
        from localflow.cleanup import Cleaner
        for err in ("ZeroDivisionError: division by zero", "timed out after 5 s", "the script printed nothing"):
            with self.subTest(err):
                a = self.app
                a.cleaner = Cleaner(a.cfg)
                a.cleaner.server.ready = True
                reply = tuc.FakeResp("```python\nprint(17 * 23)\n```")
                with mock.patch.object(a.cleaner.http, "post", return_value=reply), \
                        mock.patch.object(a.cleaner, "_await_server", return_value=True), \
                        mock.patch.object(pycalc, "available", return_value=True), \
                        mock.patch.object(pycalc, "run_code", return_value=(False, err)):
                    self.say("what is 17 times 23 plus one half of 8 feet")
                    self.speak("command")
                self.assertEqual(a.overlay.calls[-1], ("error", "Couldn't answer: calculation failed"))

    def test_nothing_heard(self):
        self.say("")
        self.speak("command")
        self.assertEqual(self.app.overlay.calls[-1], ("info", "No command heard"))

    def test_controller_error_is_not_silent(self):
        a = self.app
        a._do_start("command")
        time.sleep(0.4)                     # not "too short"
        a.audio.end = mock.Mock(side_effect=OSError("mic gone"))
        a._ctl.put(("stop",))
        a._shutdown = mock.Mock(is_set=mock.Mock(side_effect=[False, True]))
        a._controller()
        self.assertEqual(a.overlay.calls[-1][0], "error")
        self.assertGateIdle()


class NewerRecording(_Base):
    def late(self, ans="Jane Austen"):
        a = self.app

        def answer(*x, **k):
            a._rec_id += 1
            a._recording = True             # the owner asks again while the first answer is worked out
            return ans, {"llm": True, "ms": 9, "reason": ""}
        a.cleaner.answer.side_effect = answer
        self.say("Who wrote Pride and Prejudice?")
        self.speak("command")
        a.cleaner.answer.side_effect = None

    def test_an_older_job_never_touches_the_new_pill_and_its_answer_comes_after(self):
        a = self.app
        a.overlay.calls.clear()
        self.late()
        self.assertEqual([c for c in a.overlay.calls if c[0] in ("hidden", "answer", "error")], [])
        self.flush()
        self.assertEqual(self.shown(), [])  # still recording
        a._recording = False                # cancelled / too short / a dictation that finished
        self.flush()
        self.assertEqual(self.shown(), ["Jane Austen"])
        self.assertEqual(self.answers()[0][0], "Who wrote Pride and Prejudice?")
        self.assertGreater(a._answer_until, time.monotonic())

    def test_two_questions_in_a_row_both_get_shown(self):
        a = self.app
        self.late()
        a._recording = False
        a.cleaner.answer.return_value = ("Mary Shelley", {"llm": True, "ms": 9, "reason": ""})
        self.say("Who wrote Frankenstein?")
        self.speak("command")
        self.assertEqual(self.shown(), ["Mary Shelley"])
        a._flush_toasts()                   # its card is still up: wait
        self.assertEqual(self.shown(), ["Mary Shelley"])
        self.flush()
        self.assertEqual(self.shown(), ["Mary Shelley", "Jane Austen"])

    def test_same_question_again_is_not_shown_twice(self):
        a = self.app
        self.late()
        a._recording = False
        a.cleaner.answer.return_value = ("Jane Austen", {"llm": True, "ms": 9, "reason": ""})
        self.speak("command")
        self.flush()
        self.assertEqual(self.shown(), ["Jane Austen"])

    def test_same_answer_to_an_older_question_is_still_shown(self):
        a = self.app
        a.cleaner.answer.return_value = ("Jane Austen", {"llm": True, "ms": 9, "reason": ""})
        self.say("Who wrote Emma?")
        self.speak("command")
        self.late()
        a._recording = False
        self.flush()
        self.assertEqual(self.shown(), ["Jane Austen", "Jane Austen"])

    def test_same_answer_to_a_different_question_in_between_is_still_shown(self):
        a = self.app
        self.late("Yes.")
        a._recording = False
        a.cleaner.answer.return_value = ("Yes.", {"llm": True, "ms": 9, "reason": ""})
        self.say("Is water wet?")
        self.speak("command")
        self.flush()
        self.assertEqual([x[0] for x in self.answers()], ["Is water wet?", "Who wrote Pride and Prejudice?"])

    def test_late_card_waits_for_the_newer_jobs_error(self):
        a = self.app
        self.late()
        a._recording = False
        a.cleaner.answer.return_value = ("", {"llm": False, "ms": 3, "reason": "AI request timed out"})
        self.say("Who wrote Frankenstein?")
        self.speak("command")
        a.overlay.current_state = lambda: "error"       # its pill is up
        self.flush()
        self.assertEqual(self.shown(), [])
        a.overlay.current_state = lambda: "hidden"
        self.flush()
        self.assertEqual(self.shown(), ["Jane Austen"])

    def test_nothing_replaces_a_card_held_by_the_mouse(self):
        a = self.app
        a.overlay.current_state = lambda: "answer"
        a.overlay.hover_held = lambda: True
        a._answer_until = 0.0
        a._toasts.append(("info", "Transcript ready"))
        self.flush()
        self.assertNotIn(("info", "Transcript ready"), a.overlay.calls)
        self.assertFalse(a._overlay_free())
        a.overlay.current_state, a.overlay.hover_held = (lambda: "hidden"), (lambda: False)
        self.flush()
        self.assertEqual(a.overlay.calls[-1], ("info", "Transcript ready"))

    def test_late_card_is_never_stranded(self):
        a = self.app
        self.late()
        a._recording = False
        real = a.gate.busy
        calls = []

        def busy():                     # a recording starts between the idle check and the lock
            calls.append(1)
            return len(calls) > 1 or real()
        with mock.patch.object(app_mod.QTimer, "singleShot") as timer, mock.patch.object(a.gate, "busy", busy):
            a._answer_until, a._toast_timer = 0.0, False
            a._flush_toasts()
        self.assertEqual(self.shown(), [])
        self.assertEqual(len(a._late), 1)
        timer.assert_called_once()

    def test_stale_answers_and_game_mode_are_dropped(self):
        a = self.app
        self.late()
        a._recording = False
        a._late = [(time.monotonic() - app_mod.LATE_CARD_S - 1, *a._late[0][1:])]
        self.flush()
        self.assertEqual(self.shown(), [])
        self.assertEqual(a.overlay.calls[-1], ("info", app_mod.LATE_TOAST))
        self.late()
        a._recording = False
        a._game_ui = True
        self.flush()
        self.assertEqual((self.shown(), a._late), ([], []))

    def test_errors_wait_behind_a_late_card(self):
        a = self.app
        self.late()
        a._recording = False
        a._toasts.append(("error", "Couldn't insert text"))
        self.flush()
        self.assertEqual(self.shown(), ["Jane Austen"])
        self.assertNotIn(("error", "Couldn't insert text"), a.overlay.calls)
        self.flush()
        self.assertEqual(a.overlay.calls[-1], ("error", "Couldn't insert text"))

    def test_dictation_during_an_answer_takes_the_pill_and_the_card_is_gone(self):
        a = self.app
        a.cleaner.answer.return_value = ("Jane Austen", {"llm": True, "ms": 9, "reason": ""})
        self.say("Who wrote Emma?")
        self.speak("command")
        a._do_start("dictate")
        time.sleep(0.3)
        self.assertEqual(a.overlay.calls[-1][0], "recording")
        self.assertEqual(a._answer_until, 0.0)
        a._do_cancel("esc")

    def test_loading_pill_never_replaces_an_answer(self):
        a = self.app
        a.cleaner.answer.return_value = ("Jane Austen", {"llm": True, "ms": 9, "reason": ""})
        self.say("Who wrote Emma?")
        self.speak("command")
        self.assertFalse(a.gate.busy())
        a._show_loading("Loading AI model...")
        a._end_loading("info", "Ready")
        self.assertEqual(a.overlay.calls[-1], ("answer", "Jane Austen"))

    def test_recording_that_starts_during_the_handover_wins(self):
        a = self.app
        a._answer_until = 0.0
        a._recording = True
        a._show_card(a._rec_id - 1, "q", "x")
        self.assertEqual(self.shown(), [])
        self.assertEqual(len(a._late), 1)


class EveryCommandEndsVisibly(_Base):
    """The pill's last state after any released command is something to read, never "hidden"."""

    def test_matrix(self):
        ok = {"llm": True, "ms": 7, "reason": ""}
        for text in ("write a greeting", "make it formal", "convert 10 km to miles", "9'3' in inches"):
            for field in (fieldprobe.FIELD, fieldprobe.NONE, fieldprobe.UNKNOWN):
                for sel in (("none", ""), ("text", "hello")):
                    for info in (ok, {**ok, "python": True, "calc": "ok"}, {**ok, "calc": "declined"},
                                 {**ok, "exact": True, "calc": "ok"}):
                        with self.subTest((text, field, sel, info)):
                            self.field, self.capture.return_value = field, sel
                            self.app.cleaner.command.return_value = ("Result", info)
                            self.say(text)
                            self.app._jobs.put(("command", self.app._rec_id, self.app.audio.end(),
                                                (111, "notepad.exe", "t"), time.perf_counter()))
                            self.app.overlay.calls.clear()
                            self.run_jobs()
                            self.assertIn(self.app.overlay.calls[-1][0], END)


if __name__ == "__main__":
    unittest.main(verbosity=2)
