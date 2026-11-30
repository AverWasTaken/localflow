"""Offline tests for what the user sees around a calculation: which spoken questions reach the calculator (the
question set in tests/calc_questions.py), the pill statuses Cleaner._calc reports while the model writes and the
script runs, and info["calc"] (computed / declined / failed) that the card label and history note are built from.
The script run itself is mocked here (tests/test_unit_pycalc.py runs real scripts); no LLM server is used.

   .venv\\Scripts\\python.exe -m unittest tests.test_unit_calc_status
"""
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import ask, cleanup, pycalc  # noqa: E402
from localflow.config import Config  # noqa: E402
from tests import calc_questions as cq  # noqa: E402

PY = "```python\n{}\n```".format


def route(text: str) -> str:
    """Where app._run_command sends ``text`` (command mode, answer_questions on, web search off, nothing selected):
    quick (exact, no model), calc-card / card (answer card, with / without the calculator), calc-insert / command
    (typed at the cursor, with / without the calculator)."""
    if ask.is_question(text) or pycalc.calc_question(text):
        q = ask.question_text(text)
        if ask.quick_answer(q, datetime(2026, 11, 30, 12, 0)):
            return "quick"
        return "calc-card" if pycalc.looks_like_calc(q) else "card"
    return "calc-insert" if pycalc.looks_like_calc(text, insert=True) else "command"


class QuestionSetRouting(unittest.TestCase):
    def test_every_calculation_reaches_the_calculator(self):
        missed = [(q, route(q)) for q, _exp in cq.CALC if route(q) not in ("quick", "calc-card", "calc-insert")]
        self.assertEqual(missed, [])

    def test_calculation_questions_get_the_card(self):
        # only a bare conversion command is typed at the cursor; everything phrased as a question gets the card
        typed = [q for q, _exp in cq.CALC if route(q) == "calc-insert"]
        self.assertEqual(typed, ["convert 10 kilometers to miles"])

    def test_plain_questions_and_live_data_never_run_code(self):
        for q in cq.NOT_CALC + cq.LIVE:
            with self.subTest(q=q):
                self.assertEqual(route(q), "card")

    def test_expected_values_are_well_formed(self):
        for q, spec in cq.CALC:
            exp = cq.expected(spec)
            self.assertTrue(exp and all(isinstance(x, (int, float, str)) for x in exp), q)


class GateFixes(unittest.TestCase):
    """One regression test per routing fix (each of these went to the plain model answer before)."""

    def test_how_many_x_is_y(self):
        for q in ("how many minutes is 3.5 hours", "how many seconds is 2 days", "how many inches is 3 feet"):
            with self.subTest(q=q):
                self.assertTrue(pycalc.looks_like_calc(q))
        self.assertFalse(pycalc.looks_like_calc("how many hours is the flight to Paris"))

    def test_statistics_over_a_spoken_list(self):
        for q in ("what's the standard deviation of 2, 4, 4, 4, 5, 5, 7 and 9", "what's the variance of 3, 5 and 10",
                  "what's the mode of 1, 2, 2 and 3", "what's the range of 4, 19 and 7"):
            with self.subTest(q=q):
                self.assertTrue(pycalc.looks_like_calc(q))
        for q in ("what's the range of 2024 electric cars", "what is the mode of 2 player games"):
            with self.subTest(q=q):
                self.assertFalse(pycalc.looks_like_calc(q))       # one number is not a list

    def test_what_percent(self):
        for q in ("what percent of 80 is 18", "what percentage of 250 is 40",
                  "what's the percent change from 40 to 50", "what's the percentage increase from 1200 to 1500"):
            with self.subTest(q=q):
                self.assertTrue(pycalc.looks_like_calc(q))
        for q in ("what percent of people like pizza", "what was the percent change in inflation in 2022",
                  "what is the percent of 2023 GDP spent on defense"):
            with self.subTest(q=q):
                self.assertFalse(pycalc.looks_like_calc(q))       # live data / facts, not two numbers

    def test_calculation_without_a_question_word_is_a_question(self):
        for q in ("if I split 147 dollars four ways how much does each person pay",
                  "I ran 5 kilometers in 27 minutes what was my pace per mile",
                  "if I invest 5000 dollars at 4 percent interest compounded yearly how much will I have after "
                  "10 years"):
            with self.subTest(q=q):
                self.assertFalse(ask.is_question(q))
                self.assertTrue(pycalc.calc_question(q))
        for q in ("convert 10 kilometers to miles",                 # a bare conversion is still typed at the cursor
                  "tell them the total is 50 dollars", "make this 20% shorter",
                  "write that the box weighs 3 pounds, what a pain",
                  "the trip is 300 miles so what time should we leave",
                  "rewrite this so it says what the 5 dollar fee is for"):
            with self.subTest(q=q):
                self.assertFalse(pycalc.calc_question(q))


class FakeResp:
    def __init__(self, content, finish="stop"):
        self._j = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}

    def raise_for_status(self):
        pass

    def json(self):
        return self._j


class CalcStatuses(unittest.TestCase):
    def make(self, replies, runs=()):
        """A Cleaner whose model replies ``replies`` in order and whose script runs return ``runs`` in order
        ((ok, out) or (seconds, ok, out) to take that long)."""
        cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
        cfg.set("cleanup.model_path", "models/LFM3-1.7B-Q8_0.gguf", save=False)
        c = cleanup.Cleaner(cfg)
        c.server.ready = True
        c.server.proc = None
        replies, runs = list(replies), list(runs)
        self.bodies = []

        def post(url, json=None, timeout=None):
            self.bodies.append(json)
            r = replies.pop(0)
            if isinstance(r, tuple):        # (seconds, reply): a model that takes that long
                time.sleep(r[0])
                r = r[1]
            return r if isinstance(r, FakeResp) else FakeResp(r)

        def run_code(code, timeout_s=5.0):
            r = runs.pop(0)
            if len(r) == 3:
                time.sleep(r[0])
                r = r[1:]
            return r
        c.http.post = post
        for target, new in (("available", lambda: True), ("run_code", run_code)):
            p = mock.patch.object(pycalc, target, new)
            p.start()
            self.addCleanup(p.stop)
        self.statuses = []
        return c

    def on_status(self, text):
        self.statuses.append(text)

    def test_fast_script_shows_writing_only(self):
        c = self.make([PY("print(12)")], [(True, "12 inches")])
        out, info = c.answer("how many inches in a foot", "", "x", on_status=self.on_status)
        self.assertEqual((out, info["calc"], info["python"]), ("12 inches", "ok", True))
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING])   # the run was over before the "running" delay

    def test_slow_script_shows_running(self):
        c = self.make([PY("print(12)")], [(pycalc.RUNNING_DELAY_S + 0.3, True, "12 inches")])
        out, info = c.answer("how many inches in a foot", "", "x", on_status=self.on_status)
        self.assertEqual(out, "12 inches")
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, pycalc.STATUS_RUNNING])

    def test_retry_shows_fixing(self):
        c = self.make([PY("print(1 / 0)"), PY("print(12)")], [(False, "ZeroDivisionError: division by zero"),
                                                               (True, "12")])
        out, info = c.command("convert one foot to inches", "", "x", on_status=self.on_status)
        self.assertEqual((out, info["calc"]), ("12", "ok"))
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, pycalc.STATUS_RETRY])

    def test_quick_decline_does_not_flash_working(self):
        c = self.make(["NO_CALC", "About 12 inches."])
        out, info = c.answer("how many inches in a foot", "", "x", on_status=self.on_status)
        self.assertEqual(out, "About 12 inches.")
        self.assertEqual(info["calc"], "declined")
        self.assertFalse(info.get("python"))
        time.sleep(pycalc.MIN_STATUS_S + 0.1)
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING])     # the card (Not calculated) comes next

    def test_slow_answer_after_a_decline_goes_back_to_working(self):
        c = self.make(["NO_CALC", (pycalc.MIN_STATUS_S + 0.3, "About 12 inches.")])
        out, info = c.answer("how many inches in a foot", "", "x", on_status=self.on_status)
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, cleanup.STATUS_WORKING])
        c = self.make(["NO_CALC", (pycalc.MIN_STATUS_S + 0.3, "about 12 inches")])
        c.command("convert one foot to inches", "", "x", on_status=self.on_status)
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, cleanup.STATUS_WORKING])

    def test_decline_then_no_search_goes_back_to_working(self):
        c = self.make(["NO_CALC", (pycalc.MIN_STATUS_S + 0.3, "About 12 inches.")])
        web = mock.Mock(forced=False)
        web.request.return_value = (None, 0.0)          # the router said no search
        web.cap.side_effect = lambda t: t
        web.tidy.side_effect = lambda t: t
        out, info = c.answer("how many inches in a foot", "", "x", web=web, on_status=self.on_status)
        self.assertEqual(out, "About 12 inches.")
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, cleanup.STATUS_WORKING])

    def test_no_status_after_the_answer_returns(self):
        c = self.make(["NO_CALC", "About 12 inches."])
        c.answer("how many inches in a foot", "", "x", on_status=self.on_status)
        n = len(self.statuses)
        time.sleep(pycalc.MIN_STATUS_S + 0.2)
        self.assertEqual(len(self.statuses), n)

    def test_prose_and_copied_example_are_declined_too(self):
        for first in ("It is 12 inches.",
                      cleanup.CALC_SHOTS[0][1]):        # the first example script, copied word for word
            with self.subTest(first=first[:20]):
                c = self.make([first, "12 inches"])
                out, info = c.answer("how many inches in a foot", "", "x")
                self.assertEqual((out, info["calc"]), ("12 inches", "declined"))

    def test_two_failures_show_nothing_and_say_why(self):
        c = self.make([PY("print(1 / 0)"), PY("print(2 / 0)")],
                      [(False, "ZeroDivisionError"), (False, "ZeroDivisionError")])
        out, info = c.answer("how many inches in a foot", "", "x", on_status=self.on_status)
        self.assertEqual((out, info["calc"], info["reason"]), ("", "failed", pycalc.REASON_FAILED))
        self.assertEqual(len(self.bodies), 2)                    # never a third, mental-maths request
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, pycalc.STATUS_RETRY])

    def test_not_a_calculation_has_no_status_and_no_calc_key(self):
        c = self.make(["Jane Austen"])
        out, info = c.answer("who wrote Pride and Prejudice", "", "x", on_status=self.on_status)
        self.assertEqual(out, "Jane Austen")
        self.assertNotIn("calc", info)
        self.assertEqual(self.statuses, [])

    def test_status_callback_errors_never_fail_the_answer(self):
        c = self.make([PY("print(12)")], [(True, "12")])

        def boom(text):
            raise RuntimeError("ui gone")
        out, info = c.answer("how many inches in a foot", "", "x", on_status=boom)
        self.assertEqual(out, "12")

    def test_without_a_callback(self):
        c = self.make([PY("print(12)")], [(True, "12")])
        self.assertEqual(c.answer("how many inches in a foot", "", "x")[0], "12")


class ScriptChecks(CalcStatuses):
    def test_number_borrowed_from_an_example_gets_a_retry(self):
        # "a dozen eggs at 30 cents each" once came back as print(84 * 0.30): the 84 dollars of the tip example
        c = self.make([PY("print(f'${84 * 0.30:.2f}')"), PY("print(f'${12 * 0.30:.2f}')")], [(True, "$3.60")])
        out, info = c.answer("how much is a dozen eggs at 30 cents each", "", "x", on_status=self.on_status)
        self.assertEqual((out, info["calc"]), ("$3.60", "ok"))
        retry = self.bodies[1]["messages"][-1]["content"]
        self.assertIn("84", retry)
        self.assertIn("not in the request", retry)
        self.assertEqual(self.statuses, [pycalc.STATUS_WRITING, pycalc.STATUS_RETRY])

    def test_example_number_said_by_the_user_is_fine(self):
        c = self.make([PY("print(84 * 0.2)")], [(True, "16.8")])
        self.assertEqual(c.answer("what's 20% of 84", "", "x")[0], "16.8")
        self.assertEqual(len(self.bodies), 1)

    def test_small_example_numbers_are_not_checked(self):
        self.assertEqual(cleanup._SHOT_NUMBERS, frozenset({84.0}))
        self.assertEqual(cleanup._borrowed_numbers("how many feet in 3 yards", "print(3 * 3 + 2 * 0)"), [])

    def test_unparsable_script_is_left_to_the_run(self):
        self.assertEqual(cleanup._borrowed_numbers("x", "print(84 *"), [])


class DelayedStatus(unittest.TestCase):
    def test_cancel_before_the_delay_shows_nothing(self):
        seen = []
        d = cleanup._DelayedStatus(seen.append, "x", 0.2)
        d.cancel()
        time.sleep(0.3)
        self.assertEqual(seen, [])

    def test_fires_once_after_the_delay(self):
        seen = []
        d = cleanup._DelayedStatus(seen.append, "x", 0.01)
        time.sleep(0.2)
        d.cancel()
        self.assertEqual(seen, ["x"])

    def test_nothing_after_cancel_returns(self):
        # a status already being shown finishes before cancel() returns, so it can't land on top of the answer card
        seen, started = [], threading.Event()

        def slow(text):
            started.set()
            time.sleep(0.2)
            seen.append(text)
        d = cleanup._DelayedStatus(slow, "x", 0.0)
        started.wait(1.0)
        d.cancel()
        self.assertEqual(seen, ["x"])

    def test_no_callback(self):
        cleanup._DelayedStatus(None, "x", 0.0).cancel()


if __name__ == "__main__":
    unittest.main()
