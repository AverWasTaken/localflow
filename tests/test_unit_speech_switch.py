"""Switching the speech model (Settings / tray) with fakes: download ok / fails / cancelled, the old model's files are
removed only after the new one loaded, game mode, the tray menu and the Settings choice. No download, no GPU."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import modeldl, parakeet, sttmodels  # noqa: E402
from localflow.config import Config  # noqa: E402
from localflow.stt import Transcriber  # noqa: E402

PK = "Parakeet TDT 0.6B v3"


class SwitchSTT:
    """Transcriber stand-in: load() swaps engines (or fails) and records the order of events."""

    def __init__(self, events, engine="whisper", model="large-v3-turbo"):
        self.events = events
        self.engine, self.model_name, self.device, self.compute = engine, model, "cuda", "float16"
        if engine == "parakeet":
            self.model_name = parakeet.PARAKEET_MODEL
        self.ready = True
        self.fail = None
        self.loads = []
        self.cancel = threading.Event()

    @property
    def display_name(self):
        return PK if self.engine == "parakeet" else self.model_name

    def loaded_matches(self, cfg):
        return Transcriber.loaded_matches(self, cfg)

    def load(self, strict=False, device=None, compute=None, name=None, cpu_threads=None, engine=None):
        self.loads.append({"engine": engine, "name": name, "strict": strict, "device": device})
        self.events.append("load")
        if self.fail:
            raise self.fail
        engine = engine or self.engine
        self.engine = engine
        self.model_name = parakeet.PARAKEET_MODEL if engine == "parakeet" else (name or self.model_name)
        self.ready = True


class Base(unittest.TestCase):
    def setUp(self):
        from tests import test_unit_app as ta
        self.ta = ta
        ta.AppWiring.setUp(self)
        a = self.app
        a.cfg.set("stt.engine", "whisper", save=False)          # an install updated from 1.6: Whisper
        self.events = []
        a.stt = SwitchSTT(self.events)
        a._spawn = lambda target, name: target()               # run the switch inline
        self.toasts = []
        a.bridge.toast.connect(lambda st, t: self.toasts.append((st, t)))
        self.statuses = []
        orig = a._set_status
        a._set_status = lambda text, icon: (self.statuses.append(text), orig(text, icon))
        self.size = 670_000_000
        self.enterContext(mock.patch.object(sttmodels, "download_size", side_effect=lambda *a, **k: self.size))
        self.enterContext(mock.patch.object(sttmodels, "entries", return_value=[{"path": "x"}]))
        self.dl = self.enterContext(mock.patch.object(sttmodels, "download", side_effect=self.fake_download))
        self.rm = self.enterContext(mock.patch.object(sttmodels, "remove_downloaded", side_effect=self.fake_remove))
        self.download_error = None

    def tearDown(self):
        self.ta.AppWiring.tearDown(self)

    def fake_download(self, engine, model, progress=None, cancel=None):
        self.events.append(("download", engine, model))
        progress(self.size // 2, self.size)
        if self.download_error:
            raise self.download_error
        progress(self.size, self.size)

    def fake_remove(self, engine, *a, **k):
        self.events.append(("remove", engine, self.app.cfg.get("stt.engine"), self.app.stt.engine))
        return ["old"]


class SwitchFlow(Base):
    def test_switch_to_parakeet_downloads_loads_saves_then_removes_whisper(self):
        a = self.app
        self.assertEqual(a.select_speech_engine("parakeet", ask=False), "")
        self.assertEqual(self.events, [("download", "parakeet", "large-v3-turbo"), "load",
                                       ("remove", "whisper", "parakeet", "parakeet")])
        self.assertEqual(a.stt.loads[0]["engine"], "parakeet")
        self.assertEqual(a.cfg.get("stt.engine"), "parakeet")
        self.assertIsNone(a._switch)
        self.assertEqual(a._switch_result, (True, f"Speech model: {PK}"))
        self.assertIn(("loading", "Downloading speech model… 50%"), a.overlay.calls)
        self.assertIn(("loading", "Loading speech model…"), a.overlay.calls)
        self.assertEqual(a.overlay.calls[-1], ("info", f"Speech model: {PK}"))
        self.assertIn(f"Downloading speech model {PK}... 50% (335 MB / 670 MB)", self.statuses)  # tray tooltip
        self.assertTrue(a._status.startswith(f"Ready - {PK} on GPU"))
        self.assertEqual(self.toasts, [])

    def test_failed_download_keeps_the_old_model_and_says_so(self):
        a = self.app
        self.download_error = modeldl.DownloadError("HTTP 503 Service Unavailable")
        a.select_speech_engine("parakeet", ask=False)
        self.assertEqual(self.events, [("download", "parakeet", "large-v3-turbo")])        # no load, no removal
        self.assertEqual(a.cfg.get("stt.engine"), "whisper")
        self.assertEqual((a.stt.engine, a.stt.ready), ("whisper", True))
        self.assertEqual(self.toasts, [("error", f"Switching to {PK} failed - keeping Whisper large-v3-turbo")])
        ok, msg = a._switch_result
        self.assertFalse(ok)
        self.assertIn("HTTP 503", msg)
        self.assertTrue(a._status.startswith("Ready - large-v3-turbo on GPU"))
        self.assertIsNone(a._switch)

    def test_cancelled_download_keeps_the_old_model(self):
        a = self.app

        def cancel_midway(engine, model, progress=None, cancel=None):
            self.events.append("download")
            a.cancel_speech_switch()
            self.assertTrue(cancel.is_set())
            raise modeldl.DownloadCancelled("cancelled")
        self.dl.side_effect = cancel_midway
        a.select_speech_engine("parakeet", ask=False)
        self.assertEqual(self.events, ["download"])
        self.assertEqual(a.cfg.get("stt.engine"), "whisper")
        self.assertEqual(a.overlay.calls[-1], ("info", "Speech model switch cancelled - keeping Whisper large-v3-turbo"))
        self.assertEqual(a._switch_result[0], False)

    def test_failed_load_keeps_the_old_model_and_its_files(self):
        a = self.app
        a.stt.fail = RuntimeError("CUDA out of memory")
        a.select_speech_engine("parakeet", ask=False)
        self.assertEqual(self.events, [("download", "parakeet", "large-v3-turbo"), "load"])
        self.rm.assert_not_called()
        self.assertEqual(a.cfg.get("stt.engine"), "whisper")
        self.assertEqual(self.toasts, [("error", f"Switching to {PK} failed - keeping Whisper large-v3-turbo")])

    def test_model_already_on_disk_is_not_downloaded(self):
        self.size = 0
        self.app.select_speech_engine("parakeet", ask=False)
        self.assertEqual(self.events, ["load", ("remove", "whisper", "parakeet", "parakeet")])

    def test_switch_to_whisper_saves_the_model_and_removes_parakeet(self):
        a = self.app
        a.cfg.set("stt.engine", "parakeet", save=False)
        a.stt = SwitchSTT(self.events, engine="parakeet")
        a.select_speech_engine("whisper", "small.en", ask=False)
        self.assertEqual(self.events, [("download", "whisper", "small.en"), "load",
                                       ("remove", "parakeet", "whisper", "whisper")])
        self.assertEqual(a.stt.loads[0], {"engine": "whisper", "name": "small.en", "strict": False, "device": None})
        self.assertEqual((a.cfg.get("stt.engine"), a.cfg.get("stt.model")), ("whisper", "small.en"))

    def test_confirm_declined_starts_nothing(self):
        a = self.app
        with mock.patch.object(a, "confirm_speech_switch", return_value=False) as ask:
            self.assertEqual(a.select_speech_engine("parakeet"), "cancelled")
        ask.assert_called_once_with("parakeet", "large-v3-turbo", None)
        self.assertEqual(self.events, [])
        self.assertIsNone(a._switch)

    def test_confirmed_switch_runs(self):
        a = self.app
        with mock.patch.object(a, "confirm_speech_switch", return_value=True):
            self.assertEqual(a.select_speech_engine("parakeet"), "")
        self.assertEqual(a.cfg.get("stt.engine"), "parakeet")

    def test_refused_in_game_mode_or_while_another_switch_runs(self):
        a = self.app
        a.game_active = True
        self.assertIn("Game mode", a.select_speech_engine("parakeet", ask=False))
        a.game_active = False
        a._switch = {"engine": "parakeet", "phase": "download", "label": PK, "done": 0, "total": 0,
                     "cancel": threading.Event()}
        self.assertIn("already running", a.select_speech_engine("parakeet", ask=False))
        self.assertEqual(self.events, [])

    def test_same_engine_is_a_no_op_unless_it_failed_to_load(self):
        a = self.app
        self.assertEqual(a.select_speech_engine("whisper"), "")
        self.assertEqual(self.events, [])
        a.stt.ready = False                     # picked again after a failed load: retried without asking
        self.size = 0
        with mock.patch.object(a, "confirm_speech_switch") as ask:
            self.assertEqual(a.select_speech_engine("whisper"), "")
        ask.assert_not_called()
        self.assertEqual(self.events, ["load"])
        self.rm.assert_not_called()             # same engine: nothing to remove

    def test_confirm_text(self):
        a = self.app
        head, rest = a.speech_switch_question("parakeet")
        self.assertEqual(head, f"Switch the speech model to {PK}?")
        self.assertIn("downloads Parakeet TDT 0.6B v3 (670 MB)", rest)
        self.assertIn("removes Whisper large-v3-turbo from this PC", rest)
        sttmodels.entries.return_value = [{"path": "a"}, {"path": "b"}]
        self.assertIn("and the small CPU Whisper model", a.speech_switch_question("parakeet")[1])
        sttmodels.entries.return_value = []
        self.assertIn("stays on this PC: LocalFlow did not download it", a.speech_switch_question("parakeet")[1])
        a.cfg.set("stt.language", "ja", save=False)
        self.assertIn("does not understand Japanese", a.speech_switch_question("parakeet")[1])
        self.size = 0
        self.assertIn("is already on this PC", a.speech_switch_question("parakeet")[1])

    def test_switch_progress_text(self):
        a = self.app
        a._switch = {"engine": "parakeet", "phase": "download", "label": PK, "done": 335_000_000,
                     "total": 670_000_000, "cancel": threading.Event()}
        self.assertEqual(a.speech_switch_text(), f"Downloading {PK}: 50% (335 MB / 670 MB)")
        self.assertNotIn("cancel", a.speech_switch_state())
        a._switch["phase"] = "load"
        self.assertEqual(a.speech_switch_text(), f"Loading {PK}...")
        a._switch = None
        self.assertEqual(a.speech_switch_text(), "")
        self.assertIsNone(a.speech_switch_state())


class AppWithEngines(Base):
    def test_config_change_after_a_switch_does_not_load_again(self):
        a = self.app
        a.cfg.set("stt.engine", "parakeet", save=False)
        a.stt = SwitchSTT(self.events, engine="parakeet")
        a._apply_config(lambda *p: p == ("stt", "engine"))
        self.assertEqual(self.events, [])
        a._apply_config(lambda *p: p == ("stt", "model"))               # Parakeet has no Whisper model setting
        self.assertEqual(self.events, [])
        a._apply_config(lambda *p: p == ("stt", "device"))
        self.assertEqual(self.events, ["load"])

    def test_engine_edited_by_hand_reloads(self):
        a = self.app
        a.cfg.set("stt.engine", "parakeet", save=False)                 # loaded: whisper
        a._apply_config(lambda *p: p == ("stt", "engine"))
        self.assertEqual(self.events, ["load"])

    def test_game_mode_cpu_model_follows_the_engine(self):
        a = self.app
        a.cfg.set("game_mode.while_active", "cpu", save=False)
        a.stt = mock.Mock()
        a.cfg.set("stt.engine", "parakeet", save=False)
        a._load_game_cpu_model()
        a.stt.load.assert_called_once_with(strict=True, device="cpu", cpu_threads=4, engine="parakeet")
        a.stt.load.reset_mock()
        a.cfg.set("stt.engine", "whisper", save=False)
        a._load_game_cpu_model()
        a.stt.load.assert_called_once_with(strict=True, device="cpu", compute="int8", name="small.en", cpu_threads=4)

    def test_boot_download_failure_is_shown(self):
        a = self.app
        a.stt.ready = False
        a.stt.fail = modeldl.DownloadError("could not connect")
        a.cleaner.start = lambda: None
        a.tts = SimpleNamespace(start=lambda: None)
        a._boot()
        msg = "Speech model download failed - see log (it resumes on the next start)"
        self.assertEqual(a._status, msg)
        self.assertEqual(self.toasts, [("error", msg)])

    def test_loading_tray_text_names_the_model(self):
        a = self.app
        self.assertEqual(a._speech_tray("Loading speech model..."), "Loading speech model Whisper large-v3-turbo...")
        a.cfg.set("stt.engine", "parakeet", save=False)
        a._on_stt_stage("Downloading speech model (first start only)...")      # no loading pill up: ignored
        a._show_loading("Loading speech model...", a._speech_tray("Loading speech model..."))
        a._on_stt_stage("Downloading speech model (first start only)... 10% (67 MB / 670 MB)")
        self.assertEqual(a._status, f"Downloading speech model {PK} (first start only)... 10% (67 MB / 670 MB)")
        self.assertEqual(a.overlay.calls[-1], ("loading", "Downloading speech model (first start only)… 10% (67 MB / 670 MB)"))

    def test_quit_stops_a_running_download(self):
        a = self.app
        a._switch = {"cancel": threading.Event()}
        cancel = a._switch["cancel"]
        a.tray = None
        a.qapp = SimpleNamespace(quit=lambda: None)
        a.watcher = SimpleNamespace(stop=lambda: None)
        a.hotkey = SimpleNamespace(stop=lambda: None)
        a.audio = SimpleNamespace(stop=lambda: None)
        a.cleaner = SimpleNamespace(shutdown=lambda: None)
        a.tts = SimpleNamespace(shutdown=lambda why: None)
        a.quit()
        self.assertTrue(cancel.is_set())
        self.assertTrue(a.stt.cancel.is_set())


class TrayMenu(Base):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def menu(self):
        from PySide6.QtWidgets import QMenu
        a = self.app
        a.speech_menu = QMenu()
        a._fill_speech_menu()
        return [act for act in a.speech_menu.actions()]

    def test_choices_and_check_mark(self):
        acts = self.menu()
        texts = [x.text() for x in acts if not x.isSeparator()]
        self.assertEqual(texts, [f"{PK} (default)", "Whisper large-v3-turbo", "Speech recognition settings..."])
        self.assertFalse(acts[0].isChecked())
        self.assertTrue(acts[1].isChecked())

    def test_picking_asks_through_select(self):
        a = self.app
        a.select_speech_engine = mock.Mock(return_value="")
        self.menu()[0].trigger()
        a.select_speech_engine.assert_called_once_with("parakeet")
        a.select_speech_engine = mock.Mock(return_value="Game mode is on - switch the speech model after the game")
        self.menu()[0].trigger()
        self.assertEqual(a.overlay.calls[-1], ("error", "Game mode is on - switch the speech model after the game"))

    def test_unsupported_language_and_running_switch(self):
        a = self.app
        a.cfg.set("stt.language", "ja", save=False)
        a._switch = {"engine": "parakeet", "phase": "download", "label": PK, "done": 0, "total": 670_000_000,
                     "cancel": threading.Event()}
        texts = [x.text() for x in self.menu() if not x.isSeparator()]
        self.assertEqual(texts[0], f"{PK} (no Japanese)")
        self.assertIn(f"Downloading {PK}: 0%", texts[2])
        self.assertEqual(texts[3], "Cancel the switch")
        [x for x in a.speech_menu.actions() if x.text() == "Cancel the switch"][0].trigger()
        self.assertTrue(a._switch["cancel"].is_set())


class FakeApp:
    def __init__(self):
        self.stt = SimpleNamespace(ready=True)
        self.state = None
        self.picks = []
        self.answer = ""
        self._switch_result = (True, "")

    def speech_switch_state(self):
        return self.state

    def speech_switch_text(self):
        return f"Downloading {PK}: 10% (67 MB / 670 MB)"

    def select_speech_engine(self, engine, whisper_model="", parent=None, ask=True):
        self.picks.append((engine, whisper_model, parent))
        if not self.answer:
            self.state = {"engine": engine, "phase": "download"}
        return self.answer


class SettingsChoice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def make(self, **cfg_over):
        from localflow.settings_ui import SettingsWindow
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        for k, v in cfg_over.items():
            cfg.set(k.replace("__", "."), v, save=False)
        w = SettingsWindow(cfg, lambda: [], lambda: False, lambda v: None, get_last_ctx=lambda: ("", ""),
                           get_default_mic=lambda: "")
        self.addCleanup(w.deleteLater)
        w.app = FakeApp()
        w.reload()
        return cfg, w

    def test_new_install_shows_parakeet_and_disables_whisper_settings(self):
        cfg, w = self.make()
        self.assertEqual(w.engine_combo.currentData(), "parakeet")
        self.assertEqual(w.engine_combo.itemText(0), f"{PK}  (recommended)")
        self.assertFalse(w.model_combo.isEnabled())
        self.assertIn("Parakeet ignores the Language and Whisper model settings", w.speech_note.text())
        self.assertFalse(w.speech_note.isHidden())

    def test_whisper_install_keeps_whisper_settings(self):
        cfg, w = self.make(stt__engine="whisper")
        self.assertEqual(w.engine_combo.currentData(), "whisper")
        self.assertTrue(w.model_combo.isEnabled())
        self.assertTrue(w.speech_note.isHidden())

    def test_unsupported_language_explains_why(self):
        cfg, w = self.make(stt__engine="whisper", stt__language="ja")
        self.assertEqual(w.engine_combo.itemText(0), f"{PK}  (no Japanese)")
        self.assertIn("Parakeet is not offered for Japanese", w.speech_note.text())
        cfg.set("stt.engine", "parakeet", save=False)
        w.refresh_speech_model()
        self.assertIn("Parakeet does not understand Japanese", w.speech_note.text())
        self.assertEqual(w.speech_note.objectName(), "fieldError")

    def test_pick_goes_through_the_app_and_a_no_puts_the_choice_back(self):
        cfg, w = self.make()
        w.app.answer = "cancelled"
        i = w.engine_combo.findData("whisper")
        w.engine_combo.setCurrentIndex(i)
        w._engine_picked(i)
        self.assertEqual(w.app.picks, [("whisper", "large-v3-turbo", w)])
        self.assertEqual(w.engine_combo.currentData(), "parakeet")
        self.assertEqual(cfg.get("stt.engine"), "parakeet")

    def test_running_switch_shows_progress_then_the_result(self):
        cfg, w = self.make(stt__engine="whisper")
        i = w.engine_combo.findData("parakeet")
        w.engine_combo.setCurrentIndex(i)
        w._engine_picked(i)
        self.assertEqual(w.app.picks[0][0], "parakeet")
        self.assertIn(f"Downloading {PK}: 10%", w.speech_note.text())
        self.assertFalse(w.engine_combo.isEnabled())
        self.assertTrue(w._speech_timer.isActive())
        cfg.set("stt.engine", "parakeet", save=False)          # the switch finished
        w.app.state = None
        w.app._switch_result = (True, f"Speech model: {PK}")
        w._refresh_speech()
        self.assertTrue(w.engine_combo.isEnabled())
        self.assertEqual(w.engine_combo.currentData(), "parakeet")
        self.assertEqual(w.saved_label.text(), f"Speech model: {PK}")
        self.assertFalse(w._speech_timer.isActive())

    def test_save_never_changes_the_engine(self):
        cfg, w = self.make(stt__engine="whisper")
        w.engine_combo.setCurrentIndex(w.engine_combo.findData("parakeet"))     # not picked (no confirm)
        self.assertTrue(w.save())
        self.assertEqual(cfg.get("stt.engine"), "whisper")

    def test_without_app_the_choice_is_saved_directly(self):
        cfg, w = self.make(stt__engine="whisper")
        w.app = None
        i = w.engine_combo.findData("parakeet")
        w._engine_picked(i)
        self.assertEqual(cfg.get("stt.engine"), "parakeet")


if __name__ == "__main__":
    unittest.main()
