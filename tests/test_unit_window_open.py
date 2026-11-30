"""Opening the LocalFlow window must not freeze it: the window is built ahead of time while the app is idle, the
first open runs reload() once, the history list builds its first page right away and the rest in batches, and the
Settings device pickers are filled from a background scan (offscreen; nothing on screen)."""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pump(until, timeout: float = 10.0) -> bool:
    """Run the event loop until ``until()`` holds (True) or the timeout passes (False)."""
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if until():
            return True
        time.sleep(0.002)
    return until()


def wait_devices(w, timeout: float = 5.0) -> None:
    """Wait for SettingsWindow's background device scan to land in the pickers."""
    ok = pump(lambda: w._devices is not None and not (w._dev_scan is not None and w._dev_scan.is_alive()), timeout)
    pump(lambda: False, 0.02)       # deliver the queued result
    assert ok, "device scan did not finish"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])


class HistoryBatching(Base):
    N = 60

    def make(self, n: int = N):
        from localflow.history import History
        from localflow.history_ui import HistoryList
        h = History(path=Path(tempfile.mkdtemp()) / "h.db")
        for i in range(n):
            h.add(f"raw words number {i}", f"Clean words number {i}.", "code.exe", 1.0, 10, 20, 30)
        lst = HistoryList(h)
        lst.resize(700, 500)
        self.addCleanup(lst.deleteLater)
        return h, lst

    @staticmethod
    def shown_ids(lst) -> list:
        from localflow.history_ui import _Entry
        out = []
        for i in range(lst.vbox.count()):
            w = lst.vbox.itemAt(i).widget()
            if isinstance(w, _Entry):
                out.append(w._row["id"])
        return out

    def test_first_page_now_rest_in_batches(self):
        from localflow.history_ui import FIRST_PAGE
        h, lst = self.make()
        lst.refresh(force=True)
        self.assertEqual(len(lst._cards), FIRST_PAGE)       # only the first page is built synchronously
        self.assertTrue(lst.loading())
        self.assertEqual(lst.count_label.text(), f"{self.N} entries")     # the count is right straight away
        self.assertTrue(pump(lambda: not lst.loading()))
        want = [r["id"] for r in h.list(200)]
        self.assertEqual(self.shown_ids(lst), want)         # every row, in order
        self.assertEqual(len(lst._cards), self.N)
        self.assertIsNone(lst.vbox.itemAt(lst.vbox.count() - 1).widget())     # stretch stays last

    def test_small_list_has_no_batches(self):
        h, lst = self.make(5)
        lst.refresh(force=True)
        self.assertFalse(lst.loading())
        self.assertEqual(len(self.shown_ids(lst)), 5)

    def test_refresh_during_batching_cancels(self):
        h, lst = self.make()
        lst.refresh(force=True)
        from unittest import mock
        import localflow.history_ui as hui
        with mock.patch.object(hui, "BATCH_MS", 0):         # one entry per batch, so a fast machine can't finish here
            lst._add_batch()                                # part way through
        self.assertTrue(lst.loading())
        lst.search.setText("number 1")                      # 1, 10-19 match
        lst._debounce.stop()
        lst.refresh(force=True)
        self.assertTrue(pump(lambda: not lst.loading()))
        want = [r["id"] for r in h.list(200, "number 1")]
        self.assertEqual(len(want), 11)
        self.assertEqual(self.shown_ids(lst), want)
        self.assertEqual({k[0] for k in lst._cards}, set(want))     # cards for hidden rows were dropped
        self.assertEqual(lst.count_label.text(), "11 matches")
        lst.search.setText("")                              # back to everything: cached rows reused, rest batched
        lst._debounce.stop()
        lst.refresh(force=True)
        self.assertTrue(pump(lambda: not lst.loading()))
        self.assertEqual(self.shown_ids(lst), [r["id"] for r in h.list(200)])

    def test_delete_during_batching(self):
        h, lst = self.make()
        lst.refresh(force=True)
        gone = h.list(200)[40]["id"]                        # not built yet
        h.delete(gone)
        lst.refresh()
        self.assertTrue(pump(lambda: not lst.loading()))
        self.assertNotIn(gone, self.shown_ids(lst))
        self.assertEqual(self.shown_ids(lst), [r["id"] for r in h.list(200)])

    def test_same_rows_do_not_rebuild(self):
        h, lst = self.make(5)
        seen = []
        lst.changed.connect(lambda: seen.append(1))
        lst.refresh(force=True)
        first = lst.vbox.itemAt(0).widget()
        lst.refresh(force=True)                             # e.g. the window is opened again
        self.assertIs(lst.vbox.itemAt(0).widget(), first)
        self.assertEqual(len(seen), 1)

    def test_new_row_while_loading_keeps_order(self):
        h, lst = self.make()
        lst.refresh(force=True)
        lst._add_batch()
        h.add("a fresh one", "A fresh one.", "code.exe", 1.0, 10, 20, 30)
        lst.refresh()                                       # the 3 s poll
        self.assertTrue(pump(lambda: not lst.loading()))
        self.assertEqual(self.shown_ids(lst), [r["id"] for r in h.list(200)])

    def _shown_and_loaded(self):
        h, lst = self.make()
        lst.show()
        lst.refresh(force=True)
        self.assertTrue(pump(lambda: not lst.loading()))
        sb = lst.scroll.verticalScrollBar()
        self.assertTrue(pump(lambda: sb.maximum() > 2000))
        return h, lst, sb

    def _rewrite_all(self, h):
        """Change every row's text so every entry is new (forces batching again)."""
        h._run(lambda c: c.execute("UPDATE history SET cleaned = cleaned || '!'"))

    def test_scroll_position_kept_when_a_row_arrives(self):
        h, lst, sb = self._shown_and_loaded()
        sb.setValue(1500)
        h.add("a fresh one", "A fresh one.", "code.exe", 1.0, 10, 20, 30)
        lst.refresh()
        pump(lambda: False, 0.3)
        self.assertEqual(sb.value(), 1500)

    def test_scroll_position_restored_after_batches(self):
        h, lst, sb = self._shown_and_loaded()
        sb.setValue(2000)
        self._rewrite_all(h)
        lst.refresh(force=True)
        self.assertTrue(lst.loading())
        self.assertTrue(pump(lambda: not lst.loading()))
        pump(lambda: False, 0.3)
        self.assertEqual(sb.value(), 2000)
        self.assertIsNone(lst._restore)

    def test_user_scroll_during_batches_wins(self):
        from PySide6.QtWidgets import QAbstractSlider
        h, lst, sb = self._shown_and_loaded()
        sb.setValue(2000)
        self._rewrite_all(h)
        lst.refresh(force=True)
        lst._add_batch()
        sb.triggerAction(QAbstractSlider.SliderToMinimum)   # the user scrolls to the top while it loads
        self.assertTrue(pump(lambda: not lst.loading()))
        pump(lambda: False, 0.3)
        self.assertEqual(sb.value(), 0)


class WrapLabel(Base):
    def test_height_kept_per_width_and_cleared_on_change(self):
        from PySide6.QtWidgets import QLabel
        from localflow.history_ui import _WrapLabel
        text = "word " * 80
        lab, ref = _WrapLabel(text), QLabel(text)
        ref.setWordWrap(True)
        self.assertEqual(lab.heightForWidth(200), ref.heightForWidth(200))
        self.assertIn(200, lab._hfw)
        self.assertGreater(lab.heightForWidth(100), lab.heightForWidth(400))
        lab.setText("short")
        self.assertEqual(lab._hfw, {})
        self.assertLess(lab.heightForWidth(200), ref.heightForWidth(200))
        f = lab.font()
        lab.heightForWidth(200)
        f.setPointSize(f.pointSize() + 6)
        lab.setFont(f)
        self.assertEqual(lab._hfw, {})


class SettingsBase(Base):
    def make(self, cfg_values: dict, slow: threading.Event | None = None):
        from localflow.config import Config
        from localflow.settings_ui import SettingsWindow
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        cfg.update(cfg_values)
        calls = {"mics": 0, "devices": 0}

        def mics():
            calls["mics"] += 1
            if slow is not None:
                slow.wait(5)
            return ["Mic A", "Mic B"]

        def devices():
            calls["devices"] += 1
            return {"inputs": ["Mic A", "Mic B"], "outputs": ["Phones A"], "default_input": "Mic A",
                    "default_output": "Phones A"}
        w = SettingsWindow(cfg, mics, lambda: False, lambda v: None, get_last_ctx=lambda: ("", ""),
                           get_default_mic=lambda: "Mic A", get_devices=devices)
        self.addCleanup(w.deleteLater)
        return cfg, w, calls

    @staticmethod
    def items(combo) -> list:
        return [combo.itemText(i) for i in range(combo.count())]


class DevicePickers(SettingsBase):
    def test_filled_in_background_keeping_saved_picks(self):
        slow = threading.Event()
        cfg, w, calls = self.make({"mic": {"device": "Mic B"}, "meetings": {"mic": "Mic A"}}, slow)
        # the constructor returned while the scan is still blocked: saved names are shown as they are
        self.assertEqual(self.items(w.mic_combo), ["Auto (Windows default)", "Mic B"])
        self.assertEqual(w.mic_combo.currentData(), "Mic B")
        self.assertEqual(w.meet_mic_combo.currentData(), "Mic A")
        w.reload()                                          # opening the window reloads again: no second scan
        w.show()
        self.assertEqual(calls["mics"], 1)
        threads = []
        orig = w._fill_devices

        def spy(want):
            threads.append(threading.current_thread())
            orig(want)
        w._fill_devices = spy
        slow.set()
        wait_devices(w)
        self.assertEqual(threads, [threading.main_thread()])        # the result is applied on the UI thread
        self.assertEqual(self.items(w.mic_combo), ["Auto (Windows default: Mic A)", "Mic A", "Mic B"])
        self.assertEqual(w.mic_combo.currentData(), "Mic B")
        self.assertEqual(w.meet_mic_combo.currentData(), "Mic A")
        self.assertEqual(self.items(w.meet_out_combo), ["Windows default (Phones A)", "Phones A"])
        self.assertEqual(w.meet_out_combo.currentData(), "")
        self.assertTrue(w.save())                           # nothing changed: saving keeps the same picks
        self.assertEqual(cfg.get("mic.device"), "Mic B")
        self.assertEqual(cfg.get("meetings.mic"), "Mic A")
        self.assertEqual(cfg.get("meetings.output_device"), "")
        self.assertEqual(cfg.get("command_mode.tts_device"), "")

    def test_pick_made_before_scan_lands_is_kept(self):
        slow = threading.Event()
        cfg, w, calls = self.make({"mic": {"device": "Mic B"}}, slow)
        w.mic_combo.setCurrentIndex(0)                      # the user picks Auto while the scan runs
        slow.set()
        wait_devices(w)
        self.assertEqual(w.mic_combo.currentData(), "")
        self.assertEqual(cfg.get("mic.device"), "Mic B")    # not saved until Save

    def test_missing_device_marked_after_scan(self):
        cfg, w, calls = self.make({"mic": {"device": "Old Mic"}, "command_mode": {"tts_device": "Old Phones"}})
        wait_devices(w)
        self.assertEqual(w.mic_combo.currentText(), "Old Mic (not connected)")
        self.assertEqual(w.mic_combo.currentData(), "Old Mic")
        self.assertEqual(w.tts_out_combo.currentText(), "Old Phones (not connected)")

    def test_each_open_rescans_with_cached_list_meanwhile(self):
        cfg, w, calls = self.make({"mic": {"device": "Mic B"}})
        wait_devices(w)
        n = calls["devices"]
        w.reload()                                          # cached list shows at once, a fresh scan follows
        self.assertEqual(self.items(w.mic_combo), ["Auto (Windows default: Mic A)", "Mic A", "Mic B"])
        wait_devices(w)
        self.assertEqual(calls["devices"], n + 1)

    def test_failing_scan_leaves_defaults(self):
        from localflow.config import Config
        from localflow.settings_ui import SettingsWindow

        def boom():
            raise OSError("no PortAudio")
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        w = SettingsWindow(cfg, boom, lambda: False, lambda v: None, get_default_mic=boom, get_devices=boom)
        self.addCleanup(w.deleteLater)
        wait_devices(w)
        self.assertEqual(self.items(w.mic_combo), ["Auto (Windows default: none found)"])
        self.assertEqual(self.items(w.meet_mic_combo), ["Same as dictation"])


class FirstOpenReload(SettingsBase):
    def test_first_open_reloads_once(self):
        from PySide6.QtCore import Qt
        cfg, w, calls = self.make({})
        self.assertFalse(w.isVisible())
        self.assertFalse(w.testAttribute(Qt.WA_WState_Created))    # built hidden: no native window, no taskbar entry
        reloads = []
        w.reload = lambda: reloads.append(1)
        w.show()                                            # straight after the constructor: its reload is current
        self.assertEqual(reloads, [])
        wait_devices(w)
        self.assertEqual(calls["mics"], 1)                  # one device scan for the first open
        w.hide()
        w.show()                                            # every later open reloads
        self.assertEqual(reloads, [1])

    def test_window_built_ahead_reloads_on_first_open(self):
        cfg, w, calls = self.make({})
        w._loaded_at -= 60                                  # built a minute before the first open
        reloads = []
        w.reload = lambda: reloads.append(1)
        w.show()
        self.assertEqual(reloads, [1])

    def test_config_change_before_first_open_reloads(self):
        cfg, w, calls = self.make({})
        cfg.set("insert.mode", "type", save=False)          # e.g. a tray switch right after the window was built
        reloads = []
        w.reload = lambda: reloads.append(1)
        w.show()
        self.assertEqual(reloads, [1])


class Prebuild(unittest.TestCase):
    """LocalFlowApp._prebuild_settings on a stand-in app (the real window build is covered above)."""

    IDLE = {"_ready": True, "_loading_msg": "", "_recording": False, "_fg_rids": set(), "_meeting_starting": 0,
            "_meeting_on": False, "meeting_recording": False, "_game_ui": False}
    BUSY = {"_ready": False, "_loading_msg": "Loading speech model", "_recording": True, "_fg_rids": {3},
            "_meeting_starting": 1, "_meeting_on": True, "meeting_recording": True, "_game_ui": True}

    def setUp(self):
        from localflow import app as app_mod
        self.mod = app_mod
        self.timers = []
        self._qtimer = app_mod.QTimer
        app_mod.QTimer = type("T", (), {"singleShot": staticmethod(lambda ms, fn: self.timers.append((ms, fn)))})
        self.addCleanup(lambda: setattr(app_mod, "QTimer", self._qtimer))
        self.built = []
        state = {"busy": False}
        self.state = state
        fake = type("FakeApp", (), {})()
        fake.settings_win = None
        for k, v in self.IDLE.items():
            setattr(fake, k, v)
        fake.gate = type("G", (), {"busy": staticmethod(lambda: state["busy"])})()

        def build():
            self.built.append(1)
            fake.settings_win = object()
            return fake.settings_win
        fake._settings_window = build
        fake._prebuild_busy = lambda: app_mod.LocalFlowApp._prebuild_busy(fake)
        fake._prebuild_settings = lambda: app_mod.LocalFlowApp._prebuild_settings(fake)
        self.app = fake

    def test_builds_when_idle(self):
        self.app._prebuild_settings()
        self.assertEqual(self.built, [1])
        self.assertEqual(self.timers, [])
        self.app._prebuild_settings()                       # already built (or opened from the tray): nothing
        self.assertEqual(self.built, [1])

    def test_waits_while_busy(self):
        for attr in self.BUSY:
            with self.subTest(attr):
                self.built.clear()
                self.timers.clear()
                self.app.settings_win = None
                setattr(self.app, attr, self.BUSY[attr])
                self.app._prebuild_settings()
                self.assertEqual(self.built, [])
                self.assertEqual([ms for ms, _fn in self.timers], [self.mod.PREBUILD_RETRY_MS])
                setattr(self.app, attr, self.IDLE[attr])
                self.timers[0][1]()                         # the retry fires once it is quiet
                self.assertEqual(self.built, [1])
        self.state["busy"] = True                           # a foreground job holds the gate
        self.app.settings_win = None
        self.timers.clear()
        self.app._prebuild_settings()
        self.assertEqual(len(self.timers), 1)

    def test_keeps_retrying_until_quiet(self):
        self.app._meeting_on = True                         # a long meeting: no cap on the retries
        self.app._prebuild_settings()
        for _ in range(200):
            self.assertEqual(len(self.timers), 1)
            ms, fn = self.timers.pop()
            fn()
        self.assertEqual(self.built, [])
        self.app._meeting_on = False
        self.timers.pop()[1]()
        self.assertEqual(self.built, [1])
        self.assertEqual(self.timers, [])                   # stops once built

    def test_tray_open_first_wins(self):
        self.app._recording = True
        self.app._prebuild_settings()
        self.app.settings_win = "opened from the tray"      # built on demand before the retry fired
        self.app._recording = False
        self.timers[0][1]()
        self.assertEqual(self.built, [])
        self.assertEqual(len(self.timers), 1)               # and nothing more is scheduled

    def test_build_error_is_not_raised(self):
        def boom():
            raise RuntimeError("no")
        self.app._settings_window = boom
        self.app._prebuild_settings()                       # logged; the window is built on first open instead


if __name__ == "__main__":
    unittest.main()
