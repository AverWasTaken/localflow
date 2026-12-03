"""Overlay pill + answer card (command-mode questions), rendered offscreen."""
import os
import threading
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

Q = "How many hours is it from 7:30am to 5pm?"
A = "9 hours 30 minutes (9.5 hours)"
LONG = ("It says the deadline moved to Friday because the vendor missed two deliveries, and asks the team to stop "
        "work on the import screen until the new files arrive. The tone is firm but not rude. Softening the first "
        "sentence and adding a thank-you at the end would make it read as collaborative rather than annoyed. "
        "You could also drop the line about the vendor being careless, since it adds blame without adding facts, "
        "and your manager will likely forward it to the vendor anyway, so keep it short and specific.")


class _Screen:
    def __init__(self, rect):
        self._rect = rect

    def availableGeometry(self):
        return self._rect


class _OverlayBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        from localflow import overlay
        self.O = overlay
        self.ov = overlay.Overlay()

    def tearDown(self):
        self.ov._auto.stop()
        self.ov._frame.stop()
        self.ov.hide()
        self.ov.deleteLater()
        self.qapp.processEvents()

    # ------------------------------------------------------------- helpers
    def finish(self):
        """Run every running animation to its end (emits valueChanged + finished)."""
        ov = self.ov
        for _ in range(3):
            for a in (ov._fade, ov._wanim, ov._lanim, ov._xanim):
                if a.state() == a.State.Running:
                    a.setCurrentTime(a.duration())

    def show_answer(self, q=Q, a=A, ms=5000):
        self.ov._apply_answer(q, a, ms)
        self.finish()

    def card_bottom(self):
        rect, _alpha = self.ov._card_geometry()
        return rect.bottom()


class OverlayAnswerCard(_OverlayBase):
    def test_loading_pill_stays_until_replaced(self):
        self.assertIn("loading", self.O.VALID_STATES)
        self.ov._apply_state("loading", "Loading speech model…")
        self.finish()
        self.assertEqual(self.ov._mode, "loading")
        self.assertTrue(self.ov._frame.isActive())                         # spinner animates
        self.assertGreater(self.ov._auto.interval(), int(self.O.INFO_SECS * 1000) * 10)   # no quick auto-hide
        self.assertGreater(self.ov._pw, 200)                               # sized to its text
        self.ov.grab()                                                     # paints without errors
        self.ov._apply_state("info", "Ready - hold Ctrl+Alt to dictate")
        self.assertEqual(self.ov._mode, "info")
        self.assertFalse(self.ov._frame.isActive())
        self.assertEqual(self.ov._auto.interval(), int(self.O.INFO_SECS * 1000))

    def test_loading_without_text_has_a_default(self):
        self.ov._apply_state("loading", "")
        self.assertEqual(self.ov._text, "Loading…")

    def test_answer_is_a_valid_state(self):
        self.assertIn("answer", self.O.VALID_STATES)

    def test_show_answer_from_hidden(self):
        ov, O = self.ov, self.O
        self.assertFalse(ov.isVisible())
        ov._apply_answer(Q, A, 5000)
        self.assertTrue(ov.isVisible())
        self.assertEqual(ov._state, "answer")
        self.assertEqual(ov._text, O.ANSWER_LABEL)
        self.assertTrue(ov._lanim.state() == ov._lanim.State.Running)
        self.assertEqual(ov._lanim.duration(), O.LIFT_IN_MS)
        self.assertTrue(ov._auto.isActive())
        self.assertEqual(ov._auto.interval(), 5000)
        # mid-way the pill has started to rise and the card is not fully in yet
        ov._lanim.setCurrentTime(O.LIFT_IN_MS // 3)
        self.assertLess(ov._pill_y(), O.REST_Y)
        self.assertLess(ov._card_a, 1.0)
        self.finish()
        self.assertAlmostEqual(ov._lift, 1.0)
        self.assertAlmostEqual(ov._card_a, 1.0)
        self.assertAlmostEqual(ov._card_rise, 0.0)
        card = ov._card
        self.assertEqual((card.question, card.answer), (Q, A))
        self.assertAlmostEqual(ov._pill_y(), O.REST_Y - (card.h + O.CARD_GAP))
        # card bottom lands where the resting pill bottom is
        self.assertAlmostEqual(self.card_bottom(), O.CANVAS_H - O.MARGIN)
        self.assertFalse(ov.grab().isNull())

    def test_pill_never_overlaps_visible_card_while_lifting(self):
        ov, O = self.ov, self.O
        ov._apply_answer(Q * 2, LONG * 2, 5000)          # tallest card = longest travel
        ov._card.h = O.CARD_MAX_H                          # worst case regardless of the test font
        for ms in range(0, O.LIFT_IN_MS + 1, 5):
            ov._lanim.setCurrentTime(ms)
            rect, alpha = ov._card_geometry()
            if rect is not None and alpha > 0.02:
                self.assertLessEqual(ov._pill_y() + O.PILL_H, rect.top() + 0.5, f"overlap at {ms} ms")
        self.finish()
        ov._apply_state("recording", "")                 # and on the way back down
        for ms in range(0, O.LIFT_OUT_MS + 1, 5):
            ov._lanim.setCurrentTime(ms)
            rect, alpha = ov._card_geometry()
            if rect is not None and alpha > 0.02:
                self.assertLessEqual(ov._pill_y() + O.PILL_H, rect.top() + 0.5, f"overlap at {ms} ms (out)")

    def test_answer_label_names_the_sources(self):
        ov, O = self.ov, self.O
        ov._apply_answer(Q, A, 5000)
        self.finish()
        self.assertEqual((ov._mode, ov._text), ("answer", O.ANSWER_LABEL))      # default: plain "Answer"
        plain = ov._pw
        # a short label: the offscreen test platform has no Segoe UI and its fallback glyphs are about twice as wide,
        # so two long site names would hit MAX_PILL_W there (see the elide test below); on a real PC they fit
        label = "Answer · nfl.com"
        ov._apply_answer(Q, A, 5000, label)
        self.finish()
        self.assertEqual((ov._mode, ov._text), ("answer", label))
        tw = ov._target_width("answer", label)
        why = f"pw={ov._pw} plain={plain} target={tw} textw={ov._text_width(label)}"
        self.assertLess(tw, O.MAX_PILL_W, why)
        self.assertGreater(ov._pw, plain, why)
        self.assertLessEqual(ov._pw, O.MAX_PILL_W, why)
        self.assertAlmostEqual(ov._pw, tw, delta=0.6, msg=why)                  # the pill grew to fit the label
        self.assertEqual(ov._elided(label, ov._pw - 34 - 16), label, why)       # it fits: not cut
        self.assertIsNotNone(ov._card)                                          # the card itself is unchanged
        self.assertFalse(ov.grab().toImage().isNull())

    def test_long_answer_label_is_elided_at_the_pill_width(self):
        ov, O = self.ov, self.O
        label = "Answer · " + ", ".join(f"a-very-long-site-name-{i}.example.org" for i in range(6))
        ov._apply_answer(Q, A, 5000, label)
        self.finish()
        self.assertEqual(ov._pw, O.MAX_PILL_W)
        shown = ov._elided(label, ov._pw - 34 - 16)
        self.assertTrue(shown.endswith("…"))
        self.assertTrue(shown.startswith("Answer · a-very-long"))
        ov._apply_answer(Q, A, 5000, "   ")                                     # blank label: the default
        self.finish()
        self.assertEqual(ov._text, O.ANSWER_LABEL)

    def test_show_answer_passes_the_label(self):
        ov = self.ov
        ov.show_answer(Q, A, 4200, "Answer · nfl.com")
        self.qapp.processEvents()
        self.finish()
        self.assertEqual(ov._text, "Answer · nfl.com")

    def test_show_answer_is_thread_safe(self):
        ov = self.ov
        t = threading.Thread(target=ov.show_answer, args=(Q, A, 4200))
        t.start()
        t.join()
        self.qapp.processEvents()
        self.assertEqual(ov._state, "answer")
        self.assertEqual(ov._card.answer, A)
        self.assertEqual(ov._auto.interval(), 4200)

    def test_show_answer_over_card_replaces_smoothly(self):
        ov = self.ov
        self.show_answer()
        old = ov._card
        ov._apply_answer("Who wrote Pride and Prejudice?", LONG, 9000)
        self.assertIs(ov._card_prev, old)
        self.assertEqual(ov._card.answer, LONG)
        self.assertTrue(ov._xanim.state() == ov._xanim.State.Running)
        self.assertAlmostEqual(ov._lift, 1.0)          # the pill does not drop between answers
        self.assertAlmostEqual(ov._card_a, 1.0)
        ov._xanim.setCurrentTime(ov._xanim.duration() // 2)
        w, h = ov._card_size()
        self.assertTrue(old.h < h < ov._card.h)        # card eases to the new size
        self.assertFalse(ov.grab().isNull())
        self.finish()
        self.assertIsNone(ov._card_prev)
        self.assertEqual(ov._auto.interval(), 9000)
        self.assertAlmostEqual(ov._pill_y(), self.O.REST_Y - (ov._card.h + self.O.CARD_GAP))

    def test_show_answer_during_hide_fade_recovers(self):
        ov = self.ov
        self.show_answer()
        ov._begin_hide()
        ov._fade.setCurrentTime(90)
        ov._apply_answer(Q, "8 hours", 5000)
        self.finish()
        self.assertTrue(ov.isVisible())
        self.assertAlmostEqual(ov.windowOpacity(), 1.0)
        self.assertEqual(ov._card.answer, "8 hours")
        self.assertAlmostEqual(ov._lift, 1.0)

    def test_set_state_collapses_card(self):
        O = self.O
        for state, text in (("recording", ""), ("handsfree", ""), ("processing", "Working…"),
                            ("error", "Microphone not found"), ("info", "Paused")):
            with self.subTest(state=state):
                ov = self.ov
                self.show_answer()
                ov._apply_state(state, text)
                self.assertEqual(ov._mode, state)
                self.assertEqual(ov._lift_dir, "out")
                self.assertTrue(ov._lanim.state() == ov._lanim.State.Running)
                # mid-collapse the outgoing card still paints from its own stored state
                ov._lanim.setCurrentTime(O.LIFT_OUT_MS // 4)
                self.assertIsNotNone(ov._card)
                self.assertEqual(ov._card.answer, A)
                self.assertLess(ov._card_a, 1.0)
                self.assertFalse(ov.grab().isNull())
                self.finish()
                self.assertAlmostEqual(ov._lift, 0.0)
                self.assertIsNone(ov._card)
                self.assertAlmostEqual(ov._pill_y(), O.REST_Y)
                self.assertTrue(ov.isVisible())
                ov._apply_state("hidden", "")
                self.finish()

    def test_hidden_fades_card_out_with_window(self):
        ov = self.ov
        self.show_answer()
        ov._apply_state("hidden", "")
        self.assertTrue(ov._hiding)
        self.assertAlmostEqual(ov._lift, 1.0)          # card stays put while the window fades
        self.finish()
        self.assertFalse(ov.isVisible())
        self.assertAlmostEqual(ov._lift, 0.0)          # reset only once the fade has finished
        self.assertIsNone(ov._card)

    def test_auto_hide_after_duration(self):
        ov = self.ov
        self.show_answer(ms=3000)
        self.assertEqual(ov._auto.interval(), 3000)
        ov._auto.timeout.emit()
        self.finish()
        self.assertFalse(ov.isVisible())

    def test_collapse_mid_rise_and_mid_swap(self):
        ov, O = self.ov, self.O
        ov._apply_answer(Q, A, 5000)
        ov._lanim.setCurrentTime(O.LIFT_IN_MS // 2)
        lift = ov._lift
        ov._apply_state("recording", "")
        self.assertAlmostEqual(ov._lift, lift)          # no jump when reversing
        self.finish()
        self.assertAlmostEqual(ov._lift, 0.0)
        self.show_answer()
        ov._apply_answer(Q, LONG, 5000)
        ov._xanim.setCurrentTime(ov._xanim.duration() // 2)
        ov._apply_state("processing", "")
        self.assertIsNone(ov._card_prev)
        self.finish()
        self.assertIsNone(ov._card)

    def test_long_answer_elides_within_max_height(self):
        ov, O = self.ov, self.O
        card = ov._layout_card(Q * 3, LONG * 2)
        self.assertLessEqual(len(card.lines), O.CARD_MAX_LINES)
        self.assertGreaterEqual(len(card.lines), 2)
        self.assertLessEqual(card.h, O.CARD_MAX_H)
        self.assertLessEqual(card.w, O.CARD_MAX_W)
        self.assertTrue(card.lines[-1].endswith("…"))
        self.assertTrue(card.q_line.endswith("…"))
        # the lifted pill + card still fit inside the fixed canvas
        self.assertGreaterEqual(O.REST_Y - (card.h + O.CARD_GAP), O.MARGIN - 0.5)

    def test_six_lines_fit_with_question_in_segoe(self):
        path = r"C:\Windows\Fonts\segoeui.ttf"
        if not os.path.exists(path):
            self.skipTest("Segoe UI not installed")
        from PySide6.QtGui import QFontDatabase, QFontInfo
        QFontDatabase.addApplicationFont(path)
        ov, O = self.ov, self.O
        if "Segoe UI" not in QFontInfo(ov._a_font).family():
            self.skipTest("Segoe UI not picked up offscreen")
        card = ov._layout_card(Q, LONG * 2)
        self.assertEqual(len(card.lines), O.CARD_MAX_LINES)
        self.assertLessEqual(card.h, O.CARD_MAX_H)

    def test_emoji_wrap_stays_inside_card(self):
        from PySide6.QtGui import QFontMetricsF
        ov, O = self.ov, self.O
        text = "Sure \U0001F600 " * 30 + "done"
        card = ov._layout_card(Q, text)
        fm = QFontMetricsF(ov._a_font)
        inner = card.w - 2 * O.CARD_PAD_X
        for ln in card.lines:
            self.assertLessEqual(fm.horizontalAdvance(ln), inner + 1.0, ln)
        self.assertNotIn("\ufffd", "".join(card.lines))

    def test_lone_surrogate_does_not_break_layout(self):
        card = self.ov._layout_card(Q, "bad \ud83d char")
        self.assertTrue(card.lines)

    def test_interrupted_swap_keeps_text_alpha(self):
        ov = self.ov
        self.show_answer()
        ov._apply_answer(Q, LONG, 5000)
        ov._xanim.setCurrentTime(int(ov._xanim.duration() * 0.375))
        old_a, new_a = ov._swap_alphas()
        visible = max(old_a, new_a)
        self.assertLess(visible, 0.2)
        ov._apply_state("recording", "")            # collapse freezes the card as drawn
        self.assertAlmostEqual(ov._card.text_a, visible, places=3)
        self.finish()
        self.show_answer()
        ov._apply_answer(Q, LONG, 5000)
        ov._xanim.setCurrentTime(int(ov._xanim.duration() * 0.375))
        ov._apply_answer(Q, "8 hours", 5000)        # replace mid-swap: outgoing text keeps its alpha
        self.assertAlmostEqual(ov._card_prev.text_a, visible, places=3)
        self.assertEqual(ov._card.text_a, 1.0)

    def test_text_alpha_reaches_the_paint(self):
        ov, O = self.ov, self.O
        self.show_answer()
        rect, _a = ov._card_geometry()
        dpr = ov.devicePixelRatioF()

        def text_energy():
            img = ov.grab().toImage()
            total = 0
            y0 = int((rect.top() + O.CARD_PAD_T) * dpr)
            y1 = int((rect.bottom() - O.CARD_PAD_B) * dpr)
            x0 = int((rect.left() + O.CARD_PAD_X) * dpr)
            x1 = int((rect.right() - O.CARD_PAD_X) * dpr)
            for y in range(y0, y1, 2):
                for x in range(x0, x1, 2):
                    total += img.pixelColor(x, y).lightness()
            return total

        ov._card.text_a = 1.0
        full = text_energy()
        ov._card.text_a = 0.0
        none = text_energy()
        self.assertGreater(full, none * 1.2)

    def test_show_answer_during_collapse_reverses(self):
        ov, O = self.ov, self.O
        self.show_answer()
        ov._apply_state("recording", "")
        ov._lanim.setCurrentTime(O.LIFT_OUT_MS // 2)
        lift, alpha = ov._lift, ov._card_a
        ov._apply_answer(Q, "8 hours", 5000)
        self.assertEqual(ov._lift_dir, "in")
        self.assertAlmostEqual(ov._lift, lift)       # no jump when reversing
        self.assertAlmostEqual(ov._card_a, alpha)
        self.finish()
        self.assertAlmostEqual(ov._lift, 1.0)
        self.assertEqual(ov._card.answer, "8 hours")
        self.assertEqual(ov._mode, "answer")

    def test_error_info_timers_and_recording_stops_answer_timer(self):
        ov, O = self.ov, self.O
        ov._apply_state("error", "Microphone not found")
        self.assertEqual(ov._auto.interval(), int(O.ERROR_SECS * 1000))
        self.assertTrue(ov._auto.isActive())
        ov._apply_state("info", "Paused")
        self.assertEqual(ov._auto.interval(), int(O.INFO_SECS * 1000))
        self.show_answer(ms=7000)
        self.assertTrue(ov._auto.isActive())
        ov._apply_state("recording", "")
        self.assertFalse(ov._auto.isActive())        # recording never auto-hides

    def test_short_answer_card_width_clamps(self):
        ov, O = self.ov, self.O
        card = ov._layout_card("", "42")
        self.assertEqual(card.lines, ["42"])
        self.assertGreaterEqual(card.w, O.CARD_MIN_W)
        self.assertEqual(card.q_line, "")

    def test_bare_answer_state_and_empty_answer(self):
        ov = self.ov
        ov._apply_answer(Q, "   ", 5000)
        self.assertFalse(ov.isVisible())
        ov._apply_state("answer", "Paris")
        self.finish()
        self.assertEqual(ov._state, "answer")
        self.assertEqual(ov._card.question, "")
        self.assertEqual(ov._card.answer, "Paris")

    def test_resting_pill_bottom_48px_above_work_area(self):
        from PySide6.QtCore import QRect
        ov, O = self.ov, self.O
        for av in (QRect(0, 0, 1920, 1032), QRect(-2560, 120, 2560, 1400), QRect(1920, 0, 1366, 728)):
            with self.subTest(av=av):
                ov._target_screen = lambda av=av: _Screen(av)
                ov._do_reposition()
                pill_bottom = ov.y() + O.REST_Y + O.PILL_H
                self.assertEqual(pill_bottom, av.y() + av.height() - O.BOTTOM_OFFSET)
                self.assertEqual(ov.x() + O.CANVAS_W / 2, av.x() + av.width() / 2)
                self.assertLessEqual(ov.y() + O.CANVAS_H, av.y() + av.height())

    def test_existing_states_still_paint(self):
        ov, O = self.ov, self.O
        for state, text in (("recording", ""), ("recording", "casual · Discord"), ("handsfree", ""),
                            ("processing", ""), ("processing", "Working…"), ("error", "Microphone not found"),
                            ("info", "Paused")):
            with self.subTest(state=state, text=text):
                ov._apply_state(state, text)
                self.finish()
                img = ov.grab().toImage()
                self.assertFalse(img.isNull())
                # the pill is painted at its resting place (bottom of the canvas)
                c = img.pixelColor(int(O.CANVAS_W / 2 * img.devicePixelRatio()),
                                   int((O.REST_Y + O.PILL_H / 2) * img.devicePixelRatio()))
                self.assertGreater(c.alpha(), 200)
                top = img.pixelColor(int(O.CANVAS_W / 2 * img.devicePixelRatio()), 4)
                self.assertEqual(top.alpha(), 0)       # canvas above the resting pill stays transparent


class _FakeUser32:
    """Records the Win32 extended style the overlay sets (no real window calls)."""

    def __init__(self):
        self.ex = 0
        self.pos_flags = []

    def get(self, h, idx):
        return self.ex

    def set(self, h, idx, value):
        self.ex = value
        return 0

    def pos(self, h, after, x, y, cx, cy, flags):
        self.pos_flags.append(flags)
        return 1


NOTICE = "Update 10.20.30 available - click to view"


class OverlayUpdateState(unittest.TestCase):
    """State "update": the only clickable state (click inside the pill -> ``clicked``), never activating."""
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    setUp = OverlayAnswerCard.setUp
    tearDown = OverlayAnswerCard.tearDown
    finish = OverlayAnswerCard.finish

    def _mouse(self, kind, x, y, button=None):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        button = Qt.LeftButton if button is None else button
        t = {"press": QEvent.Type.MouseButtonPress, "release": QEvent.Type.MouseButtonRelease,
             "move": QEvent.Type.MouseMove}[kind]
        pt = QPointF(x, y)
        ev = QMouseEvent(t, pt, pt, Qt.NoButton if kind == "move" else button,
                         Qt.NoButton if kind == "release" else button, Qt.NoModifier)
        {"press": self.ov.mousePressEvent, "release": self.ov.mouseReleaseEvent,
         "move": self.ov.mouseMoveEvent}[kind](ev)

    def _click(self, x, y, release_at=None, button=None):
        self._mouse("press", x, y, button)
        self._mouse("release", *(release_at or (x, y)), button=button)

    def _center(self):
        O = self.O
        return O.CANVAS_W / 2.0, O.REST_Y + O.PILL_H / 2.0

    def _clicks(self):
        got = []
        self.ov.clicked.connect(lambda: got.append(1))
        return got

    def test_update_is_a_valid_one_line_state(self):
        from PySide6.QtCore import Qt
        ov, O = self.ov, self.O
        self.assertIn("update", O.VALID_STATES)
        ov._apply_state("update", NOTICE)
        self.finish()
        self.assertEqual((ov._mode, ov._text), ("update", NOTICE))
        self.assertTrue(ov.isVisible())
        self.assertLessEqual(ov._pw, O.MAX_PILL_W)
        self.assertLessEqual(34.0 + ov._text_width(NOTICE) + 18.0, O.MAX_PILL_W)   # one line, not elided
        self.assertEqual(ov._auto.interval(), int(O.UPDATE_SECS * 1000))
        self.assertTrue(ov._auto.isActive())
        img = ov.grab().toImage()
        dpr = img.devicePixelRatio()
        x, y = self._center()
        self.assertGreater(img.pixelColor(int(x * dpr), int(y * dpr)).alpha(), 200)
        ov._auto.timeout.emit()                     # hides after UPDATE_SECS
        self.assertEqual(ov.current_state(), "hidden")
        self.assertTrue(ov.testAttribute(Qt.WA_TransparentForMouseEvents))
        self.finish()
        self.assertFalse(ov.isVisible())

    def test_click_through_off_only_in_update_state(self):
        from PySide6.QtCore import Qt
        ov = self.ov
        self.assertTrue(ov.testAttribute(Qt.WA_TransparentForMouseEvents))
        for state, text in (("recording", ""), ("handsfree", ""), ("processing", "Working…"),
                            ("error", "Microphone not found"), ("info", "Paused"), ("loading", "Loading…"),
                            ("update", NOTICE), ("answer", "Paris"), ("update", NOTICE), ("info", "Copied"),
                            ("update", NOTICE), ("hidden", "")):
            with self.subTest(state=state):
                ov._apply_state(state, text)
                upd = state == "update"
                self.assertEqual(ov.testAttribute(Qt.WA_TransparentForMouseEvents), not upd)
                self.assertEqual(ov._click_through, not upd)
                self.assertEqual(ov.hasMouseTracking(), upd)
                self.assertEqual(ov.focusPolicy(), Qt.NoFocus)
                self.assertTrue(ov.testAttribute(Qt.WA_ShowWithoutActivating))
                self.assertTrue(ov.windowFlags() & Qt.WindowDoesNotAcceptFocus)
        self.finish()

    def test_win32_styles_keep_noactivate_and_toggle_transparent(self):
        from types import SimpleNamespace
        from unittest import mock
        O, ov = self.O, self.ov
        fake = _FakeUser32()
        fake.ex = O._WS_EX_NOACTIVATE | O._WS_EX_TOOLWINDOW | O._WS_EX_TRANSPARENT | O._WS_EX_LAYERED
        ov._u32 = fake
        with mock.patch.object(O, "sys", SimpleNamespace(platform="win32")):
            ov._apply_state("update", NOTICE)
            self.assertFalse(fake.ex & O._WS_EX_TRANSPARENT)       # clicks reach the pill
            self.assertTrue(fake.ex & O._WS_EX_NOACTIVATE)         # ...but never activate it
            self.assertTrue(fake.ex & O._WS_EX_LAYERED)
            ov._apply_state("info", "Copied")
            self.assertTrue(fake.ex & O._WS_EX_TRANSPARENT)        # click-through again
            self.assertTrue(fake.ex & O._WS_EX_NOACTIVATE)
            ov._apply_state("update", NOTICE)
            ov._apply_state("hidden", "")
            self.assertTrue(fake.ex & O._WS_EX_TRANSPARENT)        # restored as soon as the hide starts
        for flags in fake.pos_flags:
            self.assertTrue(flags & O._SWP_NOACTIVATE)
        self.finish()

    def test_ex_style_helper(self):
        O = self.O
        for ex in (0, O._WS_EX_TRANSPARENT, 0x100):
            on, off = O._ex_style(ex, True), O._ex_style(ex, False)
            for v in (on, off):
                self.assertTrue(v & O._WS_EX_NOACTIVATE and v & O._WS_EX_TOOLWINDOW and v & O._WS_EX_LAYERED)
            self.assertTrue(on & O._WS_EX_TRANSPARENT)
            self.assertFalse(off & O._WS_EX_TRANSPARENT)
            self.assertEqual(off & 0x100, ex & 0x100)              # other bits left alone

    def test_click_inside_pill_emits_clicked(self):
        ov = self.ov
        got = self._clicks()
        ov._apply_state("update", NOTICE)
        self.finish()
        x, y = self._center()
        self._click(x, y)
        self.assertEqual(got, [1])
        r = ov._pill_rect()
        self._click(r.left() + 4, r.center().y())                  # anywhere inside the pill
        self.assertEqual(len(got), 2)

    def test_clicks_outside_pill_or_other_states_ignored(self):
        from PySide6.QtCore import Qt
        ov, O = self.ov, self.O
        got = self._clicks()
        ov._apply_state("update", NOTICE)
        self.finish()
        r = ov._pill_rect()
        x, y = self._center()
        self._click(4, 4)                                          # transparent canvas above the pill
        self._click(r.left() - 6, y)                               # just left of the pill
        self._click(x, r.top() - 4)                                # just above it
        self._click(x, y, release_at=(4, 4))                       # pressed inside, released outside
        self._click(x, y, button=Qt.RightButton)
        self.assertEqual(got, [])
        for state, text in (("info", "Paused"), ("recording", ""), ("error", "x")):
            ov._apply_state(state, text)
            self.finish()
            self._click(x, y)
        ov._apply_state("hidden", "")
        self._click(x, y)
        self.assertEqual(got, [])
        self.assertLessEqual(r.width(), O.MAX_PILL_W)

    def test_hand_cursor_over_pill_only(self):
        from PySide6.QtCore import Qt
        ov = self.ov
        ov._apply_state("update", NOTICE)
        self.finish()
        x, y = self._center()
        self._mouse("move", x, y)
        self.assertEqual(ov.cursor().shape(), Qt.PointingHandCursor)
        self._mouse("move", 4, 4)
        self.assertEqual(ov.cursor().shape(), Qt.ArrowCursor)
        self._mouse("move", x, y)
        ov._apply_state("info", "Paused")
        self.assertEqual(ov.cursor().shape(), Qt.ArrowCursor)      # cursor reset when the state ends
        self.finish()

    def test_never_hides_under_the_cursor(self):
        ov, O = self.ov, self.O
        ov._apply_state("update", NOTICE)
        self.finish()
        self.assertTrue(ov._auto.isActive())
        x, y = self._center()
        self._mouse("move", x, y)                   # cursor on the pill: the 5 s stop counting
        self.assertTrue(ov._hover)
        self.assertFalse(ov._auto.isActive())
        self.assertEqual(ov.current_state(), "update")
        self._mouse("move", 4, 4)                   # left the pill: hides 1.5 s later
        self.assertFalse(ov._hover)
        self.assertTrue(ov._auto.isActive())
        self.assertEqual(ov._auto.interval(), int(O.UPDATE_LEAVE_SECS * 1000))
        self._mouse("move", x, y)                   # back on it: waits again
        self.assertFalse(ov._auto.isActive())
        from PySide6.QtCore import QEvent
        ov.leaveEvent(QEvent(QEvent.Type.Leave))    # cursor left the window altogether
        self.assertFalse(ov._hover)
        self.assertTrue(ov._auto.isActive())
        ov._auto.timeout.emit()
        self.assertEqual(ov.current_state(), "hidden")

    def test_hover_ends_with_the_state_and_other_states_keep_their_timer(self):
        ov, O = self.ov, self.O
        ov._apply_state("update", NOTICE)
        self.finish()
        x, y = self._center()
        self._mouse("move", x, y)
        self.assertTrue(ov._hover)
        ov._apply_state("info", "Paused")           # replaced while hovered: info keeps its own auto-hide
        self.assertFalse(ov._hover)
        self.assertTrue(ov._auto.isActive())
        self.assertEqual(ov._auto.interval(), int(O.INFO_SECS * 1000))
        self._mouse("move", x, y)                   # click-through again: moves change nothing
        self.assertFalse(ov._hover)
        self.assertTrue(ov._auto.isActive())
        self.finish()

    def test_hover_border_paints(self):
        ov = self.ov
        ov._apply_state("update", NOTICE)
        self.finish()
        x, y = self._center()
        self._mouse("move", x, y)
        self.assertFalse(ov.grab().toImage().isNull())



class HoverHold(_OverlayBase):
    """Answers and errors stay while the mouse is over the pill or the card, and 3 s after it left."""

    def setUp(self):
        super().setUp()
        ov, O = self.ov, self.O
        self.now = 1000.0
        self.pos, self.visible, self.readable = (2.0, 2.0), True, True
        self.shift = 0.0        # the window moved under the mouse
        ov._read_cursor = lambda: (((self.pos[0] + self.shift, self.pos[1]), self.visible, self.pos)
                                   if self.readable else None)
        p = mock.patch.object(O.time, "monotonic", lambda: self.now)
        p.start()
        self.addCleanup(p.stop)

    def on_pill(self):
        return (self.O.CANVAS_W / 2, self.ov._pill_y() + 10)

    def go(self, secs, step=0.1):
        """Run the clock: polls every 0.1 s and the auto-hide timer, like the Qt event loop would."""
        ov, left = self.ov, secs
        while left > 1e-9:
            self.now += step
            left -= step
            if ov._poll.isActive():
                ov._hover_poll()
            if ov._auto.isActive():
                self.due = getattr(self, "due", None)
                if self.due is None:
                    self.due = (ov._auto.interval() / 1000.0) + self.now - step
                if self.now >= self.due:
                    self.due = None
                    ov._auto.stop()
                    ov._auto_due()
            else:
                self.due = None

    def ask(self, ms=2000):
        self.due = None
        self.show_answer(ms=ms)

    def test_no_mouse_is_the_normal_time(self):
        self.ask()
        self.go(1.8)
        self.assertEqual(self.ov._state, "answer")
        self.go(0.4)
        self.assertEqual(self.ov._state, "hidden")
        self.assertFalse(self.ov._poll.isActive())       # no polling once nothing is held

    def test_arrives_under_the_mouse_and_stays(self):
        self.pos = self.on_pill()
        self.ask()
        self.pos = self.on_pill()
        self.go(30)
        self.assertEqual(self.ov._state, "answer")
        self.assertTrue(self.ov.hover_held())
        self.pos = (2.0, 2.0)
        self.go(2.5)
        self.assertEqual(self.ov._state, "answer")       # 3 more seconds
        self.go(1.0)
        self.assertEqual(self.ov._state, "hidden")

    def test_leaving_and_coming_back(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(4)
        self.pos = (2.0, 2.0)
        self.go(2)
        self.pos = self.on_pill()
        self.go(10)
        self.assertEqual(self.ov._state, "answer")
        self.pos = (2.0, 2.0)
        self.go(3.5)
        self.assertEqual(self.ov._state, "hidden")

    def test_never_shorter_than_the_normal_time(self):
        self.ask(8000)
        self.pos = self.on_pill()
        self.go(1)
        self.pos = (2.0, 2.0)
        self.go(6.5)
        self.assertEqual(self.ov._state, "answer")
        self.go(1)
        self.assertEqual(self.ov._state, "hidden")

    def test_card_counts_and_nothing_around_it_does(self):
        self.ask()
        card, _a = self.ov._card_geometry()
        for pos, want in (((card.center().x(), card.center().y()), True), ((card.right() + 5, card.center().y()), True),
                          ((card.right() + 12, card.center().y()), False), ((2.0, 2.0), False)):
            self.assertEqual(self.ov._shape_at(pos), want, pos)

    def test_new_answer_while_hovering_starts_again(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(5)
        self.ask()
        self.pos = self.on_pill()
        self.go(5)
        self.assertEqual(self.ov._state, "answer")
        self.ov._apply_state("recording", "")            # a new job replaces it even under the mouse
        self.assertEqual(self.ov._state, "recording")
        self.assertFalse(self.ov._poll.isActive())
        self.assertFalse(self.ov.hover_held())

    def test_error_is_held_info_and_processing_are_not(self):
        self.due = None
        self.pos = self.on_pill()
        self.ov._apply_state("error", "Couldn't answer: AI request timed out")
        self.go(9)
        self.assertEqual(self.ov._state, "error")
        self.due = None
        self.ov._apply_state("info", "Copied to clipboard")
        self.assertFalse(self.ov._poll.isActive())
        self.go(2.5)
        self.assertEqual(self.ov._state, "hidden")
        self.ov._apply_state("processing", "Working…")
        self.assertFalse(self.ov._poll.isActive())

    def test_lock_screen_and_sleep(self):
        for how in ("lock", "sleep"):
            with self.subTest(how):
                self.pos = self.on_pill()
                self.ask()
                self.pos = self.on_pill()
                self.go(5)
                if how == "lock":
                    self.readable = False
                    self.go(1)
                    self.readable = True
                else:
                    self.now += 3600
                self.go(4)          # the mouse lies where it was: that is not hovering
                self.assertEqual(self.ov._state, "hidden")

    def test_pill_moves_away_from_a_resting_mouse(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(5)
        self.assertEqual(self.ov._state, "answer")
        self.ov._pill_rect = lambda: __import__("PySide6.QtCore", fromlist=["QRectF"]).QRectF(0, -500, 10, 10)
        self.ov._card_geometry = lambda: (None, 0.0)
        self.go(3.5)
        self.assertEqual(self.ov._state, "hidden")

    def test_mouse_hidden_while_typing(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(1)
        self.visible = False        # over, then hidden without moving: still over
        self.go(6)
        self.assertEqual(self.ov._state, "answer")
        self.pos = (self.pos[0] + 1, self.pos[1])       # a game moves the hidden cursor: not over
        self.go(3.5)
        self.assertEqual(self.ov._state, "hidden")
        self.pos = self.on_pill()                       # hidden from the start: not over
        self.ask()
        self.go(2.5)
        self.assertEqual(self.ov._state, "hidden")

    def test_no_answer_messages_are_held_too(self):
        for text in self.O.HOVER_INFO:
            self.due = None
            self.pos = self.on_pill()
            self.ov._apply_state("info", text)
            self.go(9)
            self.assertEqual(self.ov._state, "info", text)
            self.pos = (2.0, 2.0)
            self.go(4)
            self.assertEqual(self.ov._state, "hidden", text)

    def test_window_moved_after_unlock_is_not_the_mouse_moving(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(5)
        self.readable = False
        self.go(0.5)
        self.readable, self.shift = True, 4.0
        self.go(4)
        self.assertEqual(self.ov._state, "hidden")

    def test_cursor_hidden_for_long_lets_go(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(1)
        self.visible = False
        self.go(self.O.HOVER_HIDDEN_SECS + 4)
        self.assertEqual(self.ov._state, "hidden")

    def test_stays_click_through(self):
        self.ask()
        self.pos = self.on_pill()
        self.go(5)
        self.assertTrue(self.ov._click_through)

if __name__ == "__main__":
    unittest.main()
