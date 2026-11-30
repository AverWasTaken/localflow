"""The mouse wheel must not change dropdowns, spin boxes or sliders in the LocalFlow window while the cursor merely
passes over them: the event is ignored so the page scrolls instead (offscreen; no window is shown on screen)."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _wheel(delta_y: int):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    p = QPointF(5, 5)
    return QWheelEvent(p, p, QPoint(0, 0), QPoint(0, delta_y), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)


def _value(ctl):
    from PySide6.QtWidgets import QComboBox
    return ctl.currentIndex() if isinstance(ctl, QComboBox) else ctl.value()


def _make_movable(ctl) -> None:
    """Give the control room to move both ways, so a wheel event that got through would show."""
    from PySide6.QtWidgets import QComboBox
    ctl.blockSignals(True)
    try:
        if isinstance(ctl, QComboBox):
            while ctl.count() < 3:
                ctl.addItem(f"extra {ctl.count()}", f"extra{ctl.count()}")
            ctl.setCurrentIndex(1)
        else:
            ctl.setValue((ctl.minimum() + ctl.maximum()) // 2)
    finally:
        ctl.blockSignals(False)


def _send(ctl, delta_y: int) -> bool:
    """Deliver one wheel notch to ``ctl``; returns whether the event was accepted."""
    from PySide6.QtWidgets import QApplication
    ev = _wheel(delta_y)
    if ctl.isEnabled():
        QApplication.sendEvent(ctl, ev)
    else:
        ctl.wheelEvent(ev)              # a disabled widget drops wheel events before wheelEvent; test the handler
    return ev.isAccepted()


def _focus(wdg) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    wdg.show()
    wdg.activateWindow()
    wdg.setFocus(Qt.OtherFocusReason)
    for _ in range(50):
        QApplication.processEvents()
        if wdg.hasFocus():
            return
        time.sleep(0.01)
    wdg.hasFocus = lambda: True         # platform without window activation: stand in for "clicked into"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def make_window(self):
        from localflow.config import Config
        from localflow.settings_ui import SettingsWindow
        d = Path(tempfile.mkdtemp())
        cfg = Config(path=d / "config.json")
        devs = {"inputs": ["Mic A", "Mic B"], "outputs": ["Phones A", "Phones B"], "default_input": "Mic A",
                "default_output": "Phones A"}
        w = SettingsWindow(cfg, lambda: ["Mic A", "Mic B"], lambda: False, lambda v: None,
                           get_last_ctx=lambda: ("", ""), get_default_mic=lambda: "", get_devices=lambda: devs)
        w.reload()
        from test_unit_history_load import wait_devices
        wait_devices(w)                 # the device pickers fill from a background scan; let it land first
        self.addCleanup(w.deleteLater)
        return w

    @staticmethod
    def controls(root):
        from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QSlider
        out = []
        for cls in (QComboBox, QAbstractSpinBox, QSlider):
            out += root.findChildren(cls)
        return out

    def assert_wheel_ignored(self, ctl, name: str = ""):
        from PySide6.QtCore import Qt
        label = name or f"{type(ctl).__name__} {ctl.objectName()!r}"
        self.assertNotEqual(ctl.focusPolicy(), Qt.WheelFocus, f"{label} takes focus from the wheel")
        self.assertFalse(ctl.hasFocus(), label)
        _make_movable(ctl)
        before = _value(ctl)
        for delta in (120, -120, 240, -240):
            accepted = _send(ctl, delta)
            self.assertFalse(accepted, f"{label} accepted a wheel event (delta {delta})")
            self.assertEqual(_value(ctl), before, f"{label} changed from the wheel (delta {delta})")


class SettingsWindowWheel(Base):
    def test_every_control_ignores_the_wheel_without_focus(self):
        w = self.make_window()
        ctls = self.controls(w)
        named = {"mic_combo": w.mic_combo, "voice_combo": w.voice_combo, "lang_combo": w.lang_combo,
                 "tts_out_combo": w.tts_out_combo, "model_combo": w.model_combo, "insert_combo": w.insert_combo,
                 "llm_combo": w.llm_combo,
                 "reason_spin": w.reason_spin, "minwords_spin": w.minwords_spin,
                 "meet_mic_combo": w.meet_mic_combo, "meet_out_combo": w.meet_out_combo,
                 "meet_style_combo": w.meet_style_combo, "file_style_combo": w.file_style_combo,
                 "retention_combo": w.retention_combo, "game_mode_combo": w.game_mode_combo,
                 "vol_slider": w.vol_slider, "transcripts style_combo": w.transcripts_page.style_combo}
        for name, ctl in named.items():
            self.assertIn(ctl, ctls, f"{name} not found in the window")
        names = {id(c): n for n, c in named.items()}
        for ctl in ctls:
            with self.subTest(control=names.get(id(ctl), type(ctl).__name__)):
                self.assert_wheel_ignored(ctl, names.get(id(ctl), ""))

    def test_focused_spin_box_and_slider_still_take_the_wheel(self):
        w = self.make_window()
        for name in ("minwords_spin", "vol_slider"):
            ctl = getattr(w, name)
            with self.subTest(control=name):
                ctl.setParent(None)             # a top-level of its own, so it can get focus offscreen
                self.addCleanup(ctl.deleteLater)
                _make_movable(ctl)
                _focus(ctl)
                before = ctl.value()
                accepted = _send(ctl, 120)
                self.assertNotEqual(ctl.value(), before, f"{name} ignored the wheel while focused")
                self.assertTrue(accepted, name)
                ctl.close()


class TranscriptsPageWheel(Base):
    def test_style_combo_ignores_the_wheel(self):
        from localflow.config import Config
        from localflow.transcripts_ui import TranscriptsPage
        tp = TranscriptsPage(None, Config(path=Path(tempfile.mkdtemp()) / "config.json"))
        self.addCleanup(tp.deleteLater)
        self.assertIn(tp.style_combo, self.controls(tp))
        for ctl in self.controls(tp):
            with self.subTest(control=type(ctl).__name__):
                self.assert_wheel_ignored(ctl)


class Helpers(Base):
    def test_plain_widgets_would_change(self):
        """Control check: the same event does change plain Qt widgets, so the tests above can catch a regression."""
        from PySide6.QtWidgets import QComboBox, QSpinBox
        combo = QComboBox()
        spin = QSpinBox()
        spin.setRange(0, 50)
        for ctl in (combo, spin):
            _make_movable(ctl)
            before = _value(ctl)
            self.assertTrue(_send(ctl, -120), type(ctl).__name__)
            self.assertNotEqual(_value(ctl), before, type(ctl).__name__)

    def test_shared_helpers(self):
        from localflow import settings_ui, theme
        self.assertIs(settings_ui._NoWheelCombo, theme.NoWheelCombo)
        self.assertIs(settings_ui._FocusWheelSpin, theme.FocusWheelSpin)
        self.assertIsInstance(settings_ui._combo(), theme.NoWheelCombo)


if __name__ == "__main__":
    unittest.main()
