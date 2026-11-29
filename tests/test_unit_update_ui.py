"""Offline tests for localflow/update_ui.py (the update prompt and its controller). The network, the download and
starting setup are mocked; the app is a stand-in with just what the controller uses."""
import dataclasses
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from PySide6.QtWidgets import QApplication
    from localflow import update_ui, updater
except ImportError:         # pragma: no cover - PySide6 missing
    QApplication = None

INFO = None if QApplication is None else updater.UpdateInfo(
    version="9.9.9", tag="v9.9.9", html_url="https://example.invalid/r", asset_name="LocalFlow-Setup-9.9.9.exe",
    asset_url="https://example.invalid/s.exe", size=10, sha256=None, notes="* Something new")
NEWER = None if QApplication is None else dataclasses.replace(INFO, version="9.9.10", tag="v9.9.10")
H = 3600.0


class _Cfg:
    def __init__(self):
        self.d = {"updates.check_on_launch": True, "updates.skipped_version": ""}

    def get(self, k, default=None):
        return self.d.get(k, default)

    def set(self, k, v, save=True):
        self.d[k] = v


@unittest.skipIf(QApplication is None, "PySide6 not installed")
class UpdateControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.blocker = ""
        self.app = SimpleNamespace(cfg=_Cfg(), tray=None, game_active=False, quit=mock.Mock(),
                                   update_blocker=lambda: self.blocker)
        self.ctl = update_ui.UpdateController(self.app)
        self.now = [1_800_000_000.0]                # fake wall clock
        self.ctl._clock = lambda: self.now[0]

    def tearDown(self):
        self.ctl._ticker.stop()
        if self.ctl.dialog is not None:
            self.ctl._state = "idle"
            self.ctl.dialog.close()
            self.ctl.dialog.deleteLater()

    def _pump(self, cond, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.qapp.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False

    def _tray(self):
        tray = mock.Mock()
        self.app.tray = tray
        p = mock.patch.object(update_ui.QSystemTrayIcon, "supportsMessages", return_value=True)
        p.start()
        self.addCleanup(p.stop)
        return tray

    def _tick(self, result=None, exc=None):
        """One periodic timer tick; returns how many GitHub requests it made (0 or 1)."""
        kw = {"side_effect": exc} if exc else {"return_value": result}
        with mock.patch.object(updater, "check_latest", **kw) as cl:
            self.ctl._tick()
            self.assertTrue(self._pump(lambda: not self.ctl._checking))
        return cl.call_count

    def _check(self, manual, result=None, exc=None):
        kw = {"side_effect": exc} if exc else {"return_value": result}
        with mock.patch.object(updater, "check_latest", **kw):
            self.ctl.check(manual=manual)
            self.assertTrue(self._pump(lambda: not self.ctl._checking))

    def test_manual_latest_and_error(self):
        self._check(True, None)
        self.assertTrue(self.ctl.dialog.isVisible())
        self.assertIn("latest version", self.ctl.dialog.title.text())
        self._check(True, exc=updater.UpdateError("could not reach GitHub: offline"))
        self.assertIn("offline", self.ctl.dialog.text.text())
        self.assertTrue(self.ctl.dialog.release_btn.isVisibleTo(self.ctl.dialog))

    def test_launch_check_quiet_when_nothing_or_error(self):
        self._check(False, None)
        self.assertIsNone(self.ctl.dialog)
        self._check(False, exc=updater.UpdateError("offline"))
        self.assertIsNone(self.ctl.dialog)

    def test_launch_check_disabled(self):
        self.app.cfg.d["updates.check_on_launch"] = False
        with mock.patch.object(updater, "check_latest") as cl:
            self.ctl.check(manual=False)
        cl.assert_not_called()

    def test_background_offer_is_pending_skip_and_manual_ignores_skip(self):
        self._check(False, INFO)
        self.assertIsNone(self.ctl.dialog)              # a background check never pops the window up by itself
        self.assertIs(self.ctl.pending(), INFO)
        self.ctl.open_offer()                           # pill / tray / balloon click
        d = self.ctl.dialog
        self.assertTrue(d.isVisible())
        self.assertIn("v9.9.9", d.title.text())
        self.assertIn("Something new", d.notes.text())
        d.skip_btn.click()
        self.assertEqual(self.app.cfg.d["updates.skipped_version"], "9.9.9")
        self.assertFalse(d.isVisible())
        self.assertIsNone(self.ctl.pending())
        self._check(False, INFO)            # background check: skipped version stays quiet
        self.assertFalse(d.isVisible())
        self.assertIsNone(self.ctl.pending())
        self._check(True, INFO)             # manual check: offered again
        self.assertTrue(d.isVisible())

    def test_later_and_close_hide(self):
        self._check(True, INFO)
        d = self.ctl.dialog
        d.later_btn.click()
        self.assertFalse(d.isVisible())
        self._check(True, None)
        self.assertTrue(d.isVisible())
        d.close_btn.click()
        self.assertFalse(d.isVisible())

    def test_closing_window_cancels_download(self):
        self._check(True, INFO)
        started = []

        def slow_download(info, progress=None, cancel=None):
            started.append(cancel)
            while not cancel.is_set():
                time.sleep(0.01)
            raise updater.UpdateCancelled("cancelled")
        with mock.patch.object(updater, "can_self_update", return_value=True), \
                mock.patch.object(updater, "download", side_effect=slow_download), \
                mock.patch.object(updater, "launch_installer") as li:
            self.ctl.download_and_install()
            self.assertTrue(self._pump(lambda: bool(started)))
            self.ctl.dialog.close()                 # title bar X / Esc
            self.assertFalse(self.ctl.dialog.isVisible())
            self.assertTrue(self._pump(lambda: self.ctl._state == "idle"))
        self.assertTrue(started[0].is_set())
        li.assert_not_called()
        self.app.quit.assert_not_called()

    def test_cancel_after_download_finished_does_not_install(self):
        self._check(True, INFO)
        with mock.patch.object(updater, "can_self_update", return_value=True), \
                mock.patch.object(updater, "launch_installer") as li:
            self.ctl._state = "downloading"
            self.ctl._cancel = threading.Event()
            self.ctl.cancel()                       # user cancels...
            self.ctl._on_downloaded("C:/t/s.exe", "")   # ...but the success signal was already queued
        li.assert_not_called()
        self.assertEqual(self.ctl._state, "idle")
        self.app.quit.assert_not_called()

    def test_installing_flag_set_before_setup_and_rechecked(self):
        self.app.installing_update = False
        seen = []
        with mock.patch.object(updater, "launch_installer",
                               side_effect=lambda p: seen.append(self.app.installing_update)):
            self._check(True, INFO)
            self.ctl._installer, self.ctl._state = "C:/t/s.exe", "waiting"
            self.ctl._install_when_free()
        self.assertEqual(seen, [True])          # new recordings blocked before setup starts
        # a recording is running when the flag goes up: keep waiting, flag cleared
        self.ctl._state = "waiting"
        self.app.installing_update = False
        self.blocker = "the current dictation"
        with mock.patch.object(updater, "launch_installer") as li:
            self.ctl._install_when_free()
        li.assert_not_called()
        self.assertFalse(self.app.installing_update)
        self.assertEqual(self.ctl._state, "waiting")
        self.ctl._wait_timer.stop()

    def test_recording_starting_after_flag_keeps_waiting(self):
        self._check(True, INFO)
        flags, answers = [], iter(["", "the current dictation"])   # clear, then a dictation got in first

        def blocker():
            flags.append(self.app.installing_update)
            return next(answers)
        self.app.update_blocker = blocker
        self.app.installing_update = False
        self.ctl._installer, self.ctl._state = "C:/t/s.exe", "waiting"
        with mock.patch.object(updater, "launch_installer") as li:
            self.ctl._install_when_free()
        self.assertEqual(flags, [False, True])          # flag only goes up after a clear first check
        li.assert_not_called()
        self.assertFalse(self.app.installing_update)
        self.assertEqual(self.ctl._state, "waiting")
        self.ctl._wait_timer.stop()

    def test_deferred_balloon_respects_skip_and_switch(self):
        tray = self._tray()
        self.blocker = "the current dictation"
        with mock.patch.object(update_ui.QTimer, "singleShot"):
            self._check(False, INFO)
        tray.showMessage.assert_not_called()
        self.app.cfg.d["updates.skipped_version"] = "9.9.9"      # skipped from a manual check meanwhile
        self.blocker = ""
        self.ctl._balloon_when_quiet()
        tray.showMessage.assert_not_called()
        self.app.cfg.d["updates.skipped_version"] = ""
        self.app.cfg.d["updates.check_on_launch"] = False        # automatic checks turned off meanwhile
        self.ctl._balloon_when_quiet()
        tray.showMessage.assert_not_called()
        self.assertIsNone(self.ctl.dialog)

    def test_balloon_waits_while_busy_and_shows_once_per_version(self):
        tray = self._tray()
        self.blocker = "the current dictation"
        with mock.patch.object(update_ui.QTimer, "singleShot") as ss:
            self._check(False, INFO)
        tray.showMessage.assert_not_called()
        self.assertEqual(ss.call_args[0][0], update_ui.DEFER_MS)
        self.blocker = ""
        self.ctl._balloon_when_quiet()
        tray.showMessage.assert_called_once()
        self.assertIn("9.9.9", tray.showMessage.call_args[0][1])
        self.assertIsNone(self.ctl.dialog)              # balloon only, no window
        self.now[0] += 5 * H
        self._check(False, INFO)                        # a later check finds the same version: no second balloon
        tray.showMessage.assert_called_once()
        self._check(False, NEWER)                       # a newer one gets its own balloon
        self.assertEqual(tray.showMessage.call_count, 2)
        self.assertIn("9.9.10", tray.showMessage.call_args[0][1])

    def test_balloon_click_opens_offer(self):
        self._check(False, INFO)
        self.ctl._balloon_clicked()
        self.assertTrue(self.ctl.dialog.isVisible())
        self.assertIn("v9.9.9", self.ctl.dialog.title.text())

    # ----- periodic checks (fake wall clock) -----
    def test_start_schedules_launch_check_and_short_ticker(self):
        self.app.overlay = SimpleNamespace(clicked=mock.Mock())
        tray = mock.Mock()
        self.app.tray = tray
        with mock.patch.object(update_ui.QTimer, "singleShot") as ss:
            self.ctl.start()
        self.assertEqual(ss.call_args[0], (update_ui.LAUNCH_DELAY_MS, self.ctl._tick))
        self.assertTrue(self.ctl._ticker.isActive())
        self.assertEqual(self.ctl._ticker.interval(), update_ui.TICK_MS)
        self.assertLessEqual(update_ui.TICK_MS, 15 * 60 * 1000)
        self.app.overlay.clicked.connect.assert_called_once_with(self.ctl._pill_clicked)
        tray.messageClicked.connect.assert_called_once_with(self.ctl._balloon_clicked)

    def test_interval_with_fake_clock(self):
        self.assertTrue(self.ctl._due())                    # never checked: the launch tick checks
        self.assertEqual(self._tick(None), 1)
        self.now[0] += 4 * H - 60
        self.assertEqual(self._tick(None), 0)               # 10 min ticks in between make no request
        self.now[0] += 60
        self.assertEqual(self._tick(None), 1)               # 4 h after the last good check
        self.assertEqual(self._tick(None), 0)
        self.now[0] += 11 * H                               # PC slept / hibernated: wall clock moved on
        self.assertEqual(self._tick(None), 1)
        self.now[0] -= 2 * H                                # clock set back: check rather than wait for it
        self.assertEqual(self._tick(None), 1)
        self.assertEqual(self._tick(None), 0)

    def test_failed_check_retried_after_30_min(self):
        self.assertEqual(self._tick(exc=updater.UpdateError("could not reach GitHub: offline")), 1)
        self.assertIsNone(self.ctl.dialog)                  # background failure stays quiet
        self.now[0] += update_ui.RETRY_S - 60
        self.assertEqual(self._tick(None), 0)
        self.now[0] += 60
        self.assertEqual(self._tick(exc=RuntimeError("boom")), 1)     # still failing: another 30 min
        self.now[0] += update_ui.RETRY_S
        self.assertEqual(self._tick(None), 1)               # works again
        self.now[0] += update_ui.RETRY_S
        self.assertEqual(self._tick(None), 0)               # back to the normal interval
        self.now[0] += 4 * H
        self.assertEqual(self._tick(None), 1)
        self.assertGreaterEqual(update_ui.RETRY_S, 30 * 60)  # far below GitHub's 60 requests per hour

    def test_manual_check_counts_as_a_check(self):
        self._check(True, None)
        self.now[0] += 2 * H
        self.assertEqual(self._tick(None), 0)
        self.now[0] += 2 * H
        self.assertEqual(self._tick(None), 1)

    def test_interval_setting_and_minimum(self):
        cfg = self.app.cfg.d
        self.assertEqual(self.ctl.interval_s(), 4 * H)      # default
        for value, want in ((8, 8 * H), (0.25, 1 * H), (0, 1 * H), (-3, 1 * H), ("2", 2 * H), ("x", 4 * H),
                            (None, 4 * H), (float("nan"), 4 * H)):
            with self.subTest(value=value):
                cfg["updates.check_interval_hours"] = value
                self.assertEqual(self.ctl.interval_s(), want)
        cfg["updates.check_interval_hours"] = 8
        self._tick(None)
        self.now[0] += 5 * H
        self.assertEqual(self._tick(None), 0)
        self.now[0] += 3 * H
        self.assertEqual(self._tick(None), 1)

    def test_checks_off_stops_automatic_checks_balloon_and_notice(self):
        tray = self._tray()
        self._check(False, INFO)
        tray.showMessage.reset_mock()
        self.app.cfg.d["updates.check_on_launch"] = False
        self.now[0] += 100 * H
        self.assertFalse(self.ctl._due())
        self.assertEqual(self._tick(None), 0)
        self.assertEqual(self.ctl.notice_text(), "")
        self._check(True, NEWER)                            # a manual check still works
        self.assertTrue(self.ctl.dialog.isVisible())
        tray.showMessage.assert_not_called()

    def test_only_one_request_in_flight(self):
        release, calls = threading.Event(), []

        def slow():
            calls.append(1)
            release.wait(5)
            return None
        with mock.patch.object(updater, "check_latest", side_effect=slow):
            self.ctl.check(manual=False)
            self.assertTrue(self._pump(lambda: bool(calls)))
            self.now[0] += 10 * H
            self.ctl._tick()
            self.ctl.check(manual=False)
            self.ctl.check(manual=True)                     # joins the running request
            release.set()
            self.assertTrue(self._pump(lambda: not self.ctl._checking))
        self.assertEqual(len(calls), 1)
        self.assertIn("latest version", self.ctl.dialog.title.text())   # the manual check still got its answer

    # ----- pending update: pill notice, tray entry, pill click -----
    def test_notice_throttle(self):
        self.assertEqual(self.ctl.notice_text(), "")        # nothing pending
        self._check(False, INFO)
        text = "Update 9.9.9 available - click to view"     # the version, and "view": the click opens the offer
        self.assertEqual(self.ctl.notice_text(), text)      # first dictation after it was found
        self.ctl.notice_shown()
        self.assertEqual(self.ctl.notice_text(), "")
        self.now[0] += update_ui.NOTICE_EVERY_S - 1
        self.assertEqual(self.ctl.notice_text(), "")
        self.now[0] += 1
        self.assertEqual(self.ctl.notice_text(), text)      # then at most once every 4 h
        self.ctl.notice_shown()
        self._check(False, NEWER)
        self.assertEqual(self.ctl.notice_text(), "Update 9.9.10 available - click to view")  # newer: shown again
        self.ctl.notice_shown()
        self.assertEqual(update_ui.NOTICE_EVERY_S, 4 * H)

    def test_notice_never_for_skipped_busy_or_gone(self):
        self._check(False, INFO)
        self.app.cfg.d["updates.skipped_version"] = "9.9.9"
        self.assertEqual(self.ctl.notice_text(), "")
        self.app.cfg.d["updates.skipped_version"] = ""
        self.ctl._state = "downloading"                     # already being installed
        self.assertEqual(self.ctl.notice_text(), "")
        self.ctl._state = "idle"
        self.assertEqual(self.ctl.notice_text(), update_ui.NOTICE_FMT.format(version="9.9.9"))
        self.now[0] += 5 * H
        self._check(False, None)                            # the release is gone / we are up to date
        self.assertIsNone(self.ctl.pending())
        self.assertEqual(self.ctl.notice_text(), "")

    def test_manual_check_skipped_version_is_not_pending(self):
        self.app.cfg.d["updates.skipped_version"] = "9.9.9"
        self._check(True, INFO)
        self.assertTrue(self.ctl.dialog.isVisible())        # manual: offered anyway
        self.assertIsNone(self.ctl.pending())               # but no pill / tray nagging for it
        self.assertEqual(self.ctl.notice_text(), "")

    def test_tray_entry(self):
        self.assertEqual(self.ctl.menu_text(), "Check for updates...")
        self._check(False, INFO)
        self.assertEqual(self.ctl.menu_text(), "Update to 9.9.9...")
        with mock.patch.object(updater, "check_latest") as cl:
            self.ctl.menu_action()
        cl.assert_not_called()                              # opens the known offer, no new request
        d = self.ctl.dialog
        self.assertTrue(d.isVisible())
        self.assertIn("v9.9.9", d.title.text())
        d.later_btn.click()
        self.assertEqual(self.ctl.menu_text(), "Update to 9.9.9...")    # Later keeps it pending
        self.app.cfg.d["updates.skipped_version"] = "9.9.9"
        self.assertEqual(self.ctl.menu_text(), "Check for updates...")
        with mock.patch.object(updater, "check_latest", return_value=None) as cl:
            self.ctl.menu_action()                          # nothing pending: a manual check
            self.assertTrue(self._pump(lambda: not self.ctl._checking))
        cl.assert_called_once()
        self.assertIn("latest version", d.title.text())

    def test_pill_click_hides_pill_and_opens_offer(self):
        self.app.overlay = mock.Mock()
        self._check(False, INFO)
        self.ctl._pill_clicked()
        self.app.overlay.set_state.assert_called_with("hidden")
        self.assertTrue(self.ctl.dialog.isVisible())
        self.assertIn("v9.9.9", self.ctl.dialog.title.text())
        self.assertTrue(self.ctl.dialog.ok_btn.isVisibleTo(self.ctl.dialog))

    def test_source_copy_opens_release_page(self):
        self._check(True, INFO)
        with mock.patch.object(updater, "can_self_update", return_value=False), \
                mock.patch.object(update_ui.QDesktopServices, "openUrl") as ou, \
                mock.patch.object(updater, "download") as dl:
            self.ctl.download_and_install()
        ou.assert_called_once()
        dl.assert_not_called()

    def test_download_install_and_quit(self):
        self._check(True, INFO)
        with mock.patch.object(updater, "can_self_update", return_value=True), \
                mock.patch.object(updater, "download", return_value=Path("C:/t/LocalFlow-Setup-9.9.9.exe")), \
                mock.patch.object(updater, "launch_installer") as li:
            self.ctl.download_and_install()
            self.ctl.download_and_install()     # second click while busy: ignored
            self.assertTrue(self._pump(lambda: li.called))
        li.assert_called_once()
        self.assertEqual(self.ctl._state, "installing")
        self.assertTrue(self._pump(lambda: self.app.quit.called, 3))

    def test_install_waits_for_recording(self):
        self._check(True, INFO)
        self.blocker = "the meeting recording"
        with mock.patch.object(updater, "can_self_update", return_value=True), \
                mock.patch.object(updater, "download", return_value=Path("C:/t/s.exe")), \
                mock.patch.object(updater, "launch_installer") as li:
            self.ctl.download_and_install()
            self.assertTrue(self._pump(lambda: self.ctl._state == "waiting"))
            self.assertIn("meeting recording", self.ctl.dialog.text.text())
            self._pump(lambda: False, 0.3)
            li.assert_not_called()
            self.blocker = ""
            self.assertTrue(self._pump(lambda: li.called, 3))

    def test_cancel_while_waiting(self):
        self._check(True, INFO)
        self.blocker = "the current dictation"
        with mock.patch.object(updater, "can_self_update", return_value=True), \
                mock.patch.object(updater, "download", return_value=Path("C:/t/s.exe")), \
                mock.patch.object(updater, "launch_installer") as li:
            self.ctl.download_and_install()
            self.assertTrue(self._pump(lambda: self.ctl._state == "waiting"))
            self.ctl.dialog.cancel_btn.click()
            self.blocker = ""
            self._pump(lambda: False, 1.3)
        li.assert_not_called()
        self.assertEqual(self.ctl._state, "idle")
        self.app.quit.assert_not_called()

    def test_download_failure_shows_error(self):
        self._check(True, INFO)
        with mock.patch.object(updater, "can_self_update", return_value=True), \
                mock.patch.object(updater, "download", side_effect=updater.UpdateError("checksum")):
            self.ctl.download_and_install()
            self.assertTrue(self._pump(lambda: self.ctl._state == "idle"))
        self.assertIn("checksum", self.ctl.dialog.text.text())
        self.assertTrue(self.ctl.dialog.release_btn.isVisibleTo(self.ctl.dialog))
        self.app.quit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
