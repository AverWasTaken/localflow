"""The config.json trouble banner in the LocalFlow window (issue #4). Offscreen; no window is shown on screen."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from localflow import config_notice  # noqa: E402

BROKEN = '{"hotkey": "ctrl+shift",}'


class ConfigBanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def make(self, text=None):
        from localflow.config import Config
        from localflow.settings_ui import SettingsWindow
        d = Path(tempfile.mkdtemp())
        p = d / "config.json"
        if text is not None:
            p.write_text(text, encoding="utf-8")
        cfg = Config(path=p)
        w = SettingsWindow(cfg, lambda: [], lambda: False, lambda v: None, get_last_ctx=lambda: ("", ""),
                           get_default_mic=lambda: "")
        self.addCleanup(w.deleteLater)
        return cfg, w

    def test_hidden_for_good_config(self):
        cfg, w = self.make()
        self.assertIsNone(cfg.status()["broken"])
        self.assertTrue(w.config_banner.isHidden())

    def test_shown_for_broken_file_on_every_page(self):
        cfg, w = self.make(BROKEN)
        b = cfg.status()["broken"]
        self.assertIsNotNone(b)
        self.assertFalse(w.config_banner.isHidden())
        title, body = config_notice.banner_broken(b)
        self.assertEqual(w.banner_title.text(), title)
        self.assertEqual(w.banner_body.text(), body)
        self.assertFalse(w.banner_open.isHidden())
        self.assertFalse(w.banner_reset.isHidden())
        self.assertEqual(w.banner_open.text(), config_notice.OPEN_FILE)
        self.assertEqual(w.banner_reset.text(), config_notice.RESET)
        for page in ("home", "general", "about"):
            w.show_page(page)
            self.assertFalse(w.config_banner.isHidden())

    def test_status_updates_and_hides(self):
        cfg, w = self.make()
        w.set_config_status({"broken": None, "save_error": "disk full"})
        self.assertFalse(w.config_banner.isHidden())
        self.assertEqual(w.banner_title.text(), config_notice.banner_save_failed("disk full")[0])
        self.assertTrue(w.banner_reset.isHidden())
        w.set_config_status({"broken": None, "save_error": None})
        self.assertTrue(w.config_banner.isHidden())

    def test_broken_wins_over_save_error(self):
        cfg, w = self.make()
        b = {"path": str(cfg.path), "backup": None, "reason": "Expecting value", "line": 1, "col": 2,
             "defaults": True, "unreadable": False, "hash": "x"}
        w.set_config_status({"broken": b, "save_error": "locked"})
        self.assertEqual(w.banner_title.text(), config_notice.banner_broken(b)[0])
        self.assertFalse(w.banner_reset.isHidden())

    def test_fake_config_without_status(self):
        from localflow.settings_ui import SettingsWindow

        class Fake:
            data = {}

            def get(self, key, default=None):
                return default

        w = SettingsWindow(Fake(), lambda: [], lambda: False, lambda v: None)
        self.addCleanup(w.deleteLater)
        self.assertTrue(w.config_banner.isHidden())

    def test_reset_writes_defaults_and_hides(self):
        cfg, w = self.make(BROKEN)
        with mock.patch.object(w, "_confirm", return_value=True) as conf:
            w.banner_reset.click()
        self.assertEqual(conf.call_args[0][0], config_notice.RESET_CONFIRM_TITLE)
        self.assertEqual(conf.call_args[0][2], config_notice.RESET)
        self.assertIsNone(cfg.status()["broken"])
        self.assertTrue(w.config_banner.isHidden())
        json.loads(cfg.path.read_text(encoding="utf-8"))           # valid JSON again
        kept = list(cfg.path.parent.glob("config.broken-*.json"))
        self.assertTrue(kept)
        self.assertEqual(kept[0].read_text(encoding="utf-8"), BROKEN)

    def test_reset_cancelled_changes_nothing(self):
        cfg, w = self.make(BROKEN)
        with mock.patch.object(w, "_confirm", return_value=False), \
                mock.patch.object(cfg, "reset_to_defaults") as rd:
            w.banner_reset.click()
        rd.assert_not_called()
        self.assertFalse(w.config_banner.isHidden())

    def test_reset_failure_flashes(self):
        cfg, w = self.make(BROKEN)
        with mock.patch.object(w, "_confirm", return_value=True), \
                mock.patch.object(cfg, "reset_to_defaults", return_value=False):
            w.banner_reset.click()
        self.assertEqual(w.saved_label.text(), config_notice.RESET_FAILED)
        self.assertEqual(w.saved_label.objectName(), "savedErr")
        self.assertFalse(w.config_banner.isHidden())
        self.assertEqual(cfg.path.read_text(encoding="utf-8"), BROKEN)

    def test_save_while_broken(self):
        cfg, w = self.make(BROKEN)
        w.show_page("general")
        self.assertTrue(w.save())
        self.assertEqual(w.saved_label.text(), config_notice.SAVED_NOT_WRITTEN)
        self.assertEqual(w.saved_label.objectName(), "savedWarn")
        self.assertEqual(cfg.path.read_text(encoding="utf-8"), BROKEN)
        self.assertFalse(w.config_banner.isHidden())

    def test_save_write_failed(self):
        cfg, w = self.make()
        with mock.patch.object(cfg, "status", return_value={"broken": None, "save_error": "locked"}):
            self.assertTrue(w.save())
        self.assertEqual(w.saved_label.text(), config_notice.SAVED_WRITE_FAILED)
        self.assertFalse(w.config_banner.isHidden())

    def test_save_ok(self):
        cfg, w = self.make()
        self.assertTrue(w.save())
        self.assertEqual(w.saved_label.objectName(), "saved")
        self.assertTrue(w.config_banner.isHidden())

    def test_open_file_uses_config_path(self):
        cfg, w = self.make(BROKEN)
        calls = []
        with mock.patch("os.startfile", create=True, side_effect=OSError("no app")), \
                mock.patch("subprocess.Popen", side_effect=lambda a, *k, **kw: calls.append(a)):
            w.banner_open.click()
        self.assertEqual(calls, [["notepad.exe", str(cfg.path)]])

    def test_save_after_a_live_fix_keeps_the_fixed_file(self):
        bad = '{"hotkey": "ctrl+shift", "snippets": {"sig": "Best, J"},}'
        cfg, w = self.make(bad)                                     # window built on the stand-in defaults
        cfg.path.write_text(bad.replace("},}", "}}"), encoding="utf-8")
        self.assertTrue(cfg.reload_if_changed())
        w.set_config_status(cfg.status())                           # what the app forwards
        self.assertTrue(w.config_banner.isHidden())
        self.assertTrue(w.save())
        on_disk = json.loads(cfg.path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["hotkey"], "ctrl+shift")
        self.assertEqual(on_disk["snippets"], {"sig": "Best, J"})

    def test_save_keeps_a_hand_edit_to_a_setting_not_touched_in_the_window(self):
        cfg, w = self.make()
        on_disk = json.loads(cfg.path.read_text(encoding="utf-8"))
        on_disk["snippets"] = {"sig": "Best, J"}
        cfg.path.write_text(json.dumps(on_disk), encoding="utf-8")  # hand edit while the window is open
        w.mod_boxes["shift"].setChecked(True)                       # the user changes the hotkey only
        self.assertTrue(w.save())
        on_disk = json.loads(cfg.path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["snippets"], {"sig": "Best, J"})
        self.assertIn("shift", on_disk["hotkey"])
        self.assertTrue(w.save())                                   # a second Save does not bring the old map back
        self.assertEqual(json.loads(cfg.path.read_text(encoding="utf-8"))["snippets"], {"sig": "Best, J"})

    def test_reset_whose_save_fails_reloads_and_warns(self):
        cfg, w = self.make(BROKEN)
        with mock.patch.object(w, "_confirm", return_value=True), \
                mock.patch.object(cfg, "reset_to_defaults", return_value="unsaved"), \
                mock.patch.object(w, "reload") as rl:
            w.banner_reset.click()
        rl.assert_called()
        self.assertEqual(w.saved_label.text(), config_notice.RESET_NOT_SAVED)
        self.assertEqual(w.saved_label.objectName(), "savedWarn")

    def test_untouched_save_keeps_a_hand_edit_to_a_field_written_differently(self):
        d = Path(tempfile.mkdtemp())
        p = d / "config.json"
        from localflow.config import Config
        Config(path=p)                                              # a full file ...
        data = json.loads(p.read_text(encoding="utf-8"))
        data["hotkey"] = "alt+ctrl"                                 # ... with a hand-written key order
        p.write_text(json.dumps(data), encoding="utf-8")
        cfg, w = self.make(p.read_text(encoding="utf-8"))
        data["hotkey"] = "ctrl+shift"                               # hand edit while the window is open
        cfg.path.write_text(json.dumps(data), encoding="utf-8")
        self.assertTrue(w.save())                                   # nothing changed in the window
        self.assertEqual(json.loads(cfg.path.read_text(encoding="utf-8"))["hotkey"], "ctrl+shift")

    def test_form_reloaded_during_save_is_not_replaced_by_the_old_one(self):
        cfg, w = self.make()
        real_update = cfg.update

        def update_then_reload(d):          # what a live fix found by this Save does (status -> banner -> reload)
            real_update(d)
            w.reload()
        w.mod_boxes["shift"].setChecked(True)
        with mock.patch.object(cfg, "update", update_then_reload):
            self.assertTrue(w.save())
        data = json.loads(cfg.path.read_text(encoding="utf-8"))
        data["snippets"] = {"sig": "Best, J"}
        cfg.path.write_text(json.dumps(data), encoding="utf-8")
        self.assertTrue(w.save())
        self.assertEqual(json.loads(cfg.path.read_text(encoding="utf-8"))["snippets"], {"sig": "Best, J"})


if __name__ == "__main__":
    unittest.main()
