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
        self.hub = Path(tempfile.mkdtemp())                     # an empty Hugging Face cache, never the real one
        self.enterContext(mock.patch.object(sttmodels, "hub_cache", return_value=self.hub))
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
        self.assertEqual(self.toasts, [("error", "Speech model switch failed - still on Whisper")])
        ok, msg = a._switch_result                              # Settings: the full text with the reason
        self.assertFalse(ok)
        self.assertTrue(msg.startswith(f"Switching to {PK} failed - keeping Whisper large-v3-turbo"))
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
        self.assertEqual(a.overlay.calls[-1], ("info", "Speech model switch cancelled - still on Whisper"))
        self.assertEqual(a._switch_result, (False, "Speech model switch cancelled - still on Whisper large-v3-turbo"))

    def test_failed_load_keeps_the_old_model_and_its_files(self):
        a = self.app
        a.stt.fail = RuntimeError("CUDA out of memory")
        a.select_speech_engine("parakeet", ask=False)
        self.assertEqual(self.events, [("download", "parakeet", "large-v3-turbo"), "load"])
        self.rm.assert_not_called()
        self.assertEqual(a.cfg.get("stt.engine"), "whisper")
        self.assertEqual(self.toasts, [("error", "Speech model switch failed - still on Whisper")])

    def test_failed_switch_back_to_whisper_names_parakeet(self):
        a = self.app
        a.cfg.set("stt.engine", "parakeet", save=False)
        a.stt = SwitchSTT(self.events, engine="parakeet")
        a.stt.fail = RuntimeError("CUDA out of memory")
        a.select_speech_engine("whisper", ask=False)
        self.assertEqual(self.toasts, [("error", "Speech model switch failed - still on Parakeet")])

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
        with mock.patch.object(a, "confirm_speech_switch", return_value=(False, False)) as ask:
            self.assertEqual(a.select_speech_engine("parakeet"), "cancelled")
        ask.assert_called_once_with("parakeet", "large-v3-turbo", None, [])
        self.assertEqual(self.events, [])
        self.assertIsNone(a._switch)

    def test_confirmed_switch_runs(self):
        a = self.app
        with mock.patch.object(a, "confirm_speech_switch", return_value=(True, True)):
            self.assertEqual(a.select_speech_engine("parakeet"), "")
        self.assertEqual(a.cfg.get("stt.engine"), "parakeet")

    def test_refused_in_game_mode_or_while_another_switch_runs(self):
        a = self.app
        a.game_active = True
        self.assertEqual(a.select_speech_engine("parakeet", ask=False), "Game mode is on - switch after the game")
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
        sttmodels.entries.return_value = [{"path": "a", "name": "large-v3-turbo"}]
        head, rest = a.speech_switch_question("parakeet")
        self.assertEqual(head, f"Switch to {PK}?")
        self.assertEqual(rest, "Downloads 670 MB. Once it works, Whisper large-v3-turbo (1.6 GB) is removed from this "
                               "PC, so only one speech model stays.\n\n"
                               "Dictation keeps using Whisper large-v3-turbo until then. If something fails or you "
                               "cancel, nothing changes.\n\n"
                               "Parakeet covers 25 European languages and detects the language itself. Dictionary "
                               "words are matched by how they sound.")
        self.assertEqual(a.speech_switch_checkbox("parakeet"), "")         # nothing untracked: no checkbox

    def test_confirm_text_with_the_cpu_model(self):
        sttmodels.entries.return_value = [{"path": "a", "name": "large-v3-turbo"}, {"path": "b", "name": "small.en"}]
        rest = self.app.speech_switch_question("parakeet")[1]
        self.assertTrue(rest.startswith("Downloads 670 MB. Once it works, Whisper large-v3-turbo and the small CPU "
                                        "model (2.1 GB) are removed from this PC, so only one speech model stays."))

    def test_confirm_text_already_on_disk_and_unsupported_language(self):
        a = self.app
        sttmodels.entries.return_value = [{"path": "a", "name": "large-v3-turbo"}]
        self.size = 0
        a.cfg.set("stt.language", "ja", save=False)
        paras = a.speech_switch_question("parakeet")[1].split("\n\n")
        self.assertEqual(paras[0], f"{PK} is already on this PC. Once it loads, Whisper large-v3-turbo (1.6 GB) is "
                                   "removed from this PC, so only one speech model stays.")
        self.assertEqual(paras[-1], "Parakeet does not understand Japanese.")
        self.assertEqual(len(paras), 4)

    def test_confirm_text_old_model_not_ours(self):
        sttmodels.entries.return_value = []
        rest = self.app.speech_switch_question("parakeet")[1]
        self.assertTrue(rest.startswith(
            "Downloads 670 MB. Whisper large-v3-turbo stays on this PC (1.6 GB in the Hugging Face cache): it was "
            "downloaded before LocalFlow kept track, or by another app, so LocalFlow leaves it alone.\n\n"))

    def test_confirm_text_to_whisper_has_two_paragraphs(self):
        a = self.app
        a.cfg.set("stt.engine", "parakeet", save=False)
        sttmodels.entries.return_value = [{"path": "p", "name": parakeet.PARAKEET_MODEL}]
        self.size = 1_620_000_000
        head, rest = a.speech_switch_question("whisper", "large-v3-turbo")
        self.assertEqual(head, "Switch to Whisper large-v3-turbo?")
        self.assertEqual(rest, f"Downloads 1.6 GB. Once it works, {PK} (670 MB) is removed from this PC, so only one "
                               "speech model stays.\n\n"
                               f"Dictation keeps using {PK} until then. If something fails or you cancel, nothing "
                               "changes.")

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
        self.assertEqual(a._status, "Speech model download failed - see log (it resumes on the next start)")  # tray
        self.assertEqual(self.toasts, [("error", "Speech model download failed - see log")])                    # pill

    def test_loading_tray_text_names_the_model(self):
        a = self.app
        self.assertEqual(a._speech_tray("Loading speech model..."), "Loading speech model Whisper large-v3-turbo...")
        a.cfg.set("stt.engine", "parakeet", save=False)
        a._on_stt_stage("Downloading speech model (first start only)...")      # no loading pill up: ignored
        a._show_loading("Loading speech model...", a._speech_tray("Loading speech model..."))
        a._on_stt_stage("Downloading speech model (first start only)... 10% (67 MB / 670 MB)")
        self.assertEqual(a._status, f"Downloading speech model {PK} (first start only)... 10% (67 MB / 670 MB)")
        self.assertEqual(a.overlay.calls[-1], ("loading", "Downloading speech model… 10%"))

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
        self.assertEqual(texts, [f"{PK} (recommended)", "Whisper large-v3-turbo", "Speech recognition settings..."])
        self.assertFalse(acts[0].isChecked())
        self.assertTrue(acts[1].isChecked())
        self.assertTrue(acts[0].isEnabled() and acts[1].isEnabled())

    def test_picking_asks_through_select(self):
        a = self.app
        a.select_speech_engine = mock.Mock(return_value="")
        self.menu()[0].trigger()
        a.select_speech_engine.assert_called_once_with("parakeet")
        a.select_speech_engine = mock.Mock(return_value="Game mode is on - switch after the game")
        self.menu()[0].trigger()
        self.assertEqual(a.overlay.calls[-1], ("error", "Game mode is on - switch after the game"))

    def test_unsupported_language_and_running_switch(self):
        a = self.app
        a.cfg.set("stt.language", "ja", save=False)
        a._switch = {"engine": "parakeet", "phase": "download", "label": PK, "done": 0, "total": 670_000_000,
                     "cancel": threading.Event()}
        acts = [x for x in self.menu() if not x.isSeparator()]
        texts = [x.text() for x in acts]
        self.assertEqual(texts[0], f"{PK} (no Japanese)")
        self.assertFalse(acts[0].isEnabled() or acts[1].isEnabled())       # no picking while a switch runs
        self.assertIn(f"Downloading {PK}: 0%", texts[2])
        self.assertEqual(texts[3], "Cancel switch")
        [x for x in a.speech_menu.actions() if x.text() == "Cancel switch"][0].trigger()
        self.assertTrue(a._switch["cancel"].is_set())


class UntrackedWhisper(Base):
    """An install updated from 1.6 or older: its Whisper model(s) are in the Hugging Face cache but not in LocalFlow's
    manifest. A switch to Parakeet offers a checkbox (ticked) to remove them once Parakeet works. Temp dirs only."""

    def setUp(self):
        super().setUp()
        sttmodels.entries.return_value = []                     # nothing in the manifest
        self.turbo = self.repo("h2oai/faster-whisper-large-v3-turbo", 2_000_000)
        # other things in the same cache that must never be touched
        self.other_whisper = self.repo("Systran/faster-whisper-medium.en", 1000)    # not configured
        self.other_repo = self.repo("someone/some-llm", 1000)
        (self.hub / "version.txt").write_text("1", encoding="utf-8")

    def repo(self, repo, size, sha="abc123") -> Path:
        d = self.hub / ("models--" + repo.replace("/", "--"))
        snap = d / "snapshots" / sha
        snap.mkdir(parents=True)
        with open(snap / "model.bin", "wb") as f:
            f.truncate(size)
        (snap / "config.json").write_text("{}", encoding="utf-8")
        (d / "refs").mkdir()
        (d / "refs" / "main").write_text(sha, encoding="utf-8")
        return d

    def add_cpu_model(self) -> Path:
        return self.repo("Systran/faster-whisper-small.en", 1_000_000)

    def untouched(self):
        self.assertTrue((self.other_whisper / "snapshots" / "abc123" / "model.bin").is_file())
        self.assertTrue((self.other_repo / "snapshots" / "abc123" / "model.bin").is_file())
        self.assertTrue((self.hub / "version.txt").is_file())

    def watch_load(self, *dirs):
        """Every folder must still be there while the new model loads."""
        stt = self.app.stt
        orig = stt.load

        def load(**kw):
            for d in dirs:
                self.assertTrue(d.is_dir(), f"{d} removed before the new model loaded")
            return orig(**kw)
        stt.load = load

    def test_checkbox_only_with_an_untracked_cached_whisper_model(self):
        a = self.app
        self.assertEqual(a.speech_switch_checkbox("parakeet"), "Also remove Whisper large-v3-turbo (2 MB)")
        # listed in the manifest (LocalFlow 1.7+ downloaded it): removed anyway, no checkbox
        sttmodels.entries.return_value = [{"path": str(self.turbo), "name": "large-v3-turbo"}]
        self.assertEqual(a.speech_switch_checkbox("parakeet"), "")
        sttmodels.entries.return_value = []
        # not in the cache (only a folder without model.bin): no checkbox
        import shutil
        shutil.rmtree(self.turbo / "snapshots")
        self.assertEqual(a.speech_switch_checkbox("parakeet"), "")

    def test_no_checkbox_when_switching_to_whisper(self):
        a = self.app
        a.cfg.set("stt.engine", "parakeet", save=False)
        self.assertEqual(a.untracked_speech_models("whisper"), [])
        self.assertEqual(a.speech_switch_checkbox("whisper"), "")

    def test_cpu_model_is_included_when_present(self):
        self.add_cpu_model()
        self.assertEqual(self.app.speech_switch_checkbox("parakeet"),
                         "Also remove Whisper large-v3-turbo and the small CPU model (3 MB)")

    def test_size_is_the_real_folder_size(self):
        found = self.app.untracked_speech_models("parakeet")
        self.assertEqual([e["name"] for e in found], ["large-v3-turbo"])
        self.assertEqual(found[0]["size"], 2_000_000 + 2 + len("abc123"))    # model.bin + config.json + refs/main

    def test_dialog_text_fits_the_checkbox(self):
        rest = self.app.speech_switch_question("parakeet")[1]
        self.assertTrue(rest.startswith(
            "Downloads 670 MB. Whisper large-v3-turbo was downloaded before LocalFlow kept track, or by another app. "
            "Once Parakeet works, it is removed if the box below is ticked, so only one speech model stays.\n\n"))
        self.assertNotIn("leaves it alone", rest)
        self.add_cpu_model()
        self.size = 0
        rest = self.app.speech_switch_question("parakeet")[1]
        self.assertTrue(rest.startswith(
            f"{PK} is already on this PC. Whisper large-v3-turbo and the small CPU model were downloaded before "
            "LocalFlow kept track, or by another app. Once Parakeet loads, they are removed if the box below is "
            "ticked, so only one speech model stays.\n\n"))

    def test_dialog_has_the_checkbox_ticked_and_passes_the_choice(self):
        a = self.app
        from localflow import theme
        with mock.patch.object(theme, "confirm_check", return_value=(True, True)) as box, \
                mock.patch.object(theme, "confirm") as plain:
            self.assertEqual(a.select_speech_engine("parakeet"), "")
        plain.assert_not_called()
        args, kw = box.call_args
        self.assertEqual(args[2], f"Switch to {PK}?")
        self.assertEqual(args[5], "Also remove Whisper large-v3-turbo (2 MB)")
        self.assertIs(kw["checked"], True)
        self.assertFalse(self.turbo.exists())
        self.untouched()

    def test_dialog_without_untracked_models_is_the_plain_one(self):
        import shutil
        shutil.rmtree(self.turbo)
        from localflow import theme
        with mock.patch.object(theme, "confirm_check") as box, \
                mock.patch.object(theme, "confirm", return_value=True) as plain:
            self.assertEqual(self.app.select_speech_engine("parakeet"), "")
        box.assert_not_called()
        plain.assert_called_once()

    def test_unticked_keeps_them(self):
        from localflow import theme
        cpu = self.add_cpu_model()
        with mock.patch.object(theme, "confirm_check", return_value=(True, False)):
            self.assertEqual(self.app.select_speech_engine("parakeet"), "")
        self.assertEqual(self.app.cfg.get("stt.engine"), "parakeet")
        self.assertTrue(self.turbo.is_dir() and cpu.is_dir())
        self.untouched()

    def test_ticked_removes_them_only_after_a_successful_load(self):
        a = self.app
        cpu = self.add_cpu_model()
        self.watch_load(self.turbo, cpu)
        self.assertEqual(a.select_speech_engine("parakeet", ask=False, remove_untracked=True), "")
        self.assertEqual(self.events[:2], [("download", "parakeet", "large-v3-turbo"), "load"])
        self.assertEqual(a.cfg.get("stt.engine"), "parakeet")
        self.assertFalse(self.turbo.exists())
        self.assertFalse(cpu.exists())
        self.untouched()
        self.assertEqual(sorted(p.name for p in self.hub.iterdir()),
                         ["models--Systran--faster-whisper-medium.en", "models--someone--some-llm", "version.txt"])

    def test_failed_load_keeps_them(self):
        a = self.app
        cpu = self.add_cpu_model()
        a.stt.fail = RuntimeError("CUDA out of memory")
        a.select_speech_engine("parakeet", ask=False, remove_untracked=True)
        self.assertEqual(a.cfg.get("stt.engine"), "whisper")
        self.assertTrue(self.turbo.is_dir() and cpu.is_dir())
        self.untouched()

    def test_failed_download_keeps_them(self):
        self.download_error = modeldl.DownloadError("HTTP 503 Service Unavailable")
        self.app.select_speech_engine("parakeet", ask=False, remove_untracked=True)
        self.assertTrue(self.turbo.is_dir())
        self.untouched()

    def test_cancelled_switch_keeps_them(self):
        a = self.app

        def cancel_midway(engine, model, progress=None, cancel=None):
            a.cancel_speech_switch()
            raise modeldl.DownloadCancelled("cancelled")
        self.dl.side_effect = cancel_midway
        a.select_speech_engine("parakeet", ask=False, remove_untracked=True)
        self.assertEqual(a.cfg.get("stt.engine"), "whisper")
        self.assertTrue(self.turbo.is_dir())
        self.untouched()

    def test_default_without_the_box_keeps_them(self):
        self.app.select_speech_engine("parakeet", ask=False)
        self.assertEqual(self.app.cfg.get("stt.engine"), "parakeet")
        self.assertTrue(self.turbo.is_dir())


class FakeApp:
    def __init__(self):
        self.stt = SimpleNamespace(ready=True)
        self.state = None
        self.picks = []
        self.answer = ""
        self.cancels = 0
        self._switch_result = (True, "")

    def speech_switch_state(self):
        return self.state

    def speech_switch_text(self):
        return f"Downloading {PK}: 10% (67 MB / 670 MB)"

    def select_speech_engine(self, engine, whisper_model="", parent=None, ask=True):
        self.picks.append((engine, whisper_model, parent))
        if not self.answer:
            self.state = {"engine": engine, "phase": "download", "old": "Whisper large-v3-turbo"}
        return self.answer

    def cancel_speech_switch(self):
        self.cancels += 1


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

    def test_confirm_dialog_checkbox(self):
        from PySide6.QtWidgets import QDialog
        from localflow.theme import ConfirmDialog, confirm_check
        self.assertIsNone(ConfirmDialog(None, "Speech model", "Switch?", "Switch").check_box)
        d = ConfirmDialog(None, "Speech model", "Switch?", "Switch", "info", danger=False,
                          check="Also remove Whisper large-v3-turbo (1.6 GB)")
        self.addCleanup(d.deleteLater)
        self.assertEqual(d.check_box.text(), "Also remove Whisper large-v3-turbo (1.6 GB)")
        self.assertTrue(d.check_box.isChecked())

        def untick(dlg):
            dlg.check_box.setChecked(False)
            return QDialog.Accepted
        with mock.patch.object(ConfirmDialog, "exec", return_value=QDialog.Accepted):
            self.assertEqual(confirm_check(None, "t", "q", "Switch", "i", "Also remove X (1 GB)"), (True, True))
        with mock.patch.object(ConfirmDialog, "exec", untick):
            self.assertEqual(confirm_check(None, "t", "q", "Switch", "i", "Also remove X (1 GB)"), (True, False))
        with mock.patch.object(ConfirmDialog, "exec", return_value=QDialog.Rejected):
            self.assertFalse(confirm_check(None, "t", "q", "Switch", "i", "Also remove X (1 GB)")[0])

    def test_speech_model_row_text(self):
        from PySide6.QtWidgets import QLabel
        cfg, w = self.make()
        texts = [x.text() for x in w.findChildren(QLabel)]
        self.assertIn("Parakeet covers 25 European languages and detects the language itself. Whisper covers about 100 "
                      "and uses your dictionary words as hints. LocalFlow keeps only one on disk.", texts)

    def test_whisper_install_keeps_whisper_settings(self):
        cfg, w = self.make(stt__engine="whisper")
        self.assertEqual(w.engine_combo.currentData(), "whisper")
        self.assertTrue(w.model_combo.isEnabled())
        self.assertTrue(w.speech_note.isHidden())
        self.assertTrue(w.speech_cancel_btn.isHidden())

    def test_unsupported_language_explains_why(self):
        cfg, w = self.make(stt__engine="whisper", stt__language="ja")
        self.assertEqual(w.engine_combo.itemText(0), f"{PK}  (no Japanese)")
        self.assertEqual(w.speech_note.text(), "Parakeet doesn't cover Japanese (it knows 25 European languages), so "
                                               "keep Whisper to dictate in Japanese.")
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
        self.assertEqual(w.speech_note.text(), f"Downloading {PK}: 10% (67 MB / 670 MB)\n"
                                               "Dictation keeps using Whisper large-v3-turbo until it's ready.")
        self.assertFalse(w.engine_combo.isEnabled())
        self.assertTrue(w._speech_timer.isActive())
        self.assertFalse(w.speech_cancel_btn.isHidden())                   # Cancel only while a switch runs
        self.assertEqual(w.speech_cancel_btn.text(), "Cancel")
        self.assertEqual(w.speech_cancel_btn.property("role"), "ghost")
        w.speech_cancel_btn.click()
        self.assertEqual(w.app.cancels, 1)
        w._refresh_speech()                                                 # still winding down: stays disabled
        self.assertFalse(w.speech_cancel_btn.isEnabled())
        cfg.set("stt.engine", "parakeet", save=False)          # the switch finished
        w.app.state = None
        w.app._switch_result = (True, f"Speech model: {PK}")
        w._refresh_speech()
        self.assertTrue(w.engine_combo.isEnabled())
        self.assertEqual(w.engine_combo.currentData(), "parakeet")
        self.assertEqual(w.saved_label.text(), f"Speech model: {PK}")
        self.assertFalse(w._speech_timer.isActive())
        self.assertTrue(w.speech_cancel_btn.isHidden())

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
