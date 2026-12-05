"""Voz and Whisper switching with temporary config and model directories."""
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import engines, stt, voz  # noqa: E402
from localflow.config import Config, VOZ_LANGUAGES, voz_supports  # noqa: E402
from test_unit_voz import FakeClient  # noqa: E402


MARKERS_17 = ("email_style_v1", "casual_format_v1", "casual_format_v2", "model_defaults_v1",
              "grammar_v1", "compute_auto_v1")
VOZ_MARKER = "voz_default_v1"
TURBO = "models--h2oai--faster-whisper-large-v3-turbo"
SMALL = "models--Systran--faster-whisper-small.en"
LARGE = "models--Systran--faster-whisper-large-v3"
OTHER = "models--someone--other"
VOZ_BUNDLE = Path("desert-ant-models", "desert-ant-labs", "voz")
ENCODER = Path("v0.5.0", "web", "encoder.onnx.data")


class TempConfigTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.path = self.root / "config.json"
        self.patch(voz, "CACHE_ROOT", self.root / "voz-cache")

    def patch(self, obj, name, *args, **kwargs):
        patcher = mock.patch.object(obj, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def config(self, **speech):
        cfg = Config(path=self.path)
        if speech:
            cfg.update({"stt": speech})
        return cfg

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def assert_engines(self, cfg, engine, pending=""):
        self.assertEqual((cfg.get("stt.engine"), cfg.get("stt.pending_engine")), (engine, pending))


class MigrationTest(TempConfigTest):
    def old_config(self, **sections):
        self.write({"migrations": list(MARKERS_17), **sections})
        return self.config()

    def test_fresh_config_records_voz_default(self):
        self.assertFalse(self.path.exists())
        self.assert_engines(self.config(), "voz")
        self.assertIn(VOZ_MARKER, json.loads(self.path.read_text(encoding="utf-8"))["migrations"])

    def test_reset_uses_voz(self):
        cfg = self.old_config(stt={"language": "en"})
        self.assert_engines(cfg, "whisper", "voz")
        self.assertEqual(cfg.reset_to_defaults(), "saved")
        self.assert_engines(cfg, "voz")
        self.assert_engines(self.config(), "voz")

    def test_cpu_install_stubs_use_voz(self):
        for stub in ({"cleanup": {"enabled": False}, "stt": {"engine": "voz"}},
                     {"cleanup": {"enabled": False}}):
            with self.subTest(stub=stub):
                self.write(stub)
                self.assert_engines(self.config(), "voz")

    def test_english_migration_persists_once(self):
        self.assert_engines(self.old_config(stt={"language": "en"}), "whisper", "voz")
        saved = self.path.read_bytes()
        data = json.loads(saved)
        self.assertEqual(data["stt"]["engine"], "whisper")
        self.assertEqual(data["stt"]["pending_engine"], "voz")
        self.assertEqual(data["migrations"].count(VOZ_MARKER), 1)
        self.assert_engines(self.config(), "whisper", "voz")
        self.assertEqual(self.path.read_bytes(), saved)

    def test_legacy_language_controls_pending_switch(self):
        for language, pending in (("ja", ""), ("auto", ""), ("de", "voz")):
            with self.subTest(language=language):
                self.assert_engines(self.old_config(stt={"language": language}), "whisper", pending)

    def test_legacy_config_without_stt(self):
        self.assert_engines(self.old_config(), "whisper", "voz")

    def test_explicit_engine_is_kept(self):
        for engine, pending in (("voz", ""), ("whisper", ""), ("whisper", "voz")):
            with self.subTest(engine=engine, pending=pending):
                cfg = self.old_config(stt={"engine": engine, "pending_engine": pending})
                self.assert_engines(cfg, engine, pending)

    def test_live_reload_migrates_legacy_config_and_notifies(self):
        cfg = self.config()
        self.assert_engines(cfg, "voz")
        listener = mock.Mock()
        cfg.on_change(listener)
        self.write({"migrations": list(MARKERS_17), "stt": {"language": "en"}})
        self.assertTrue(cfg.reload_if_changed())
        self.assert_engines(cfg, "whisper", "voz")
        listener.assert_called_once()
        before, after = listener.call_args.args
        self.assertEqual((before["stt"]["engine"], after["stt"]["engine"]), ("voz", "whisper"))

    def test_live_reload_keeps_default_when_marked_config_loses_engine(self):
        cfg = self.config(engine="whisper")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertIn(VOZ_MARKER, data["migrations"])
        del data["stt"]["engine"]
        self.write(data)
        self.assertTrue(cfg.reload_if_changed())
        self.assert_engines(cfg, "voz")

    def test_voz_languages(self):
        supported = "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()
        self.assertEqual(VOZ_LANGUAGES, set(supported))
        for code in supported:
            with self.subTest(code=code):
                self.assertTrue(voz_supports(code))
                self.assertTrue(voz_supports(code.upper()))
        for code in ("ja", "auto", "", None):
            with self.subTest(code=code):
                self.assertFalse(voz_supports(code))


class EngineSwitcherTest(TempConfigTest):
    def setUp(self):
        super().setUp()
        self.cfg = self.config(engine="whisper")
        self.events = []
        self.notifications = []
        self.commits = []

    def switcher(self, *, prefetch=None, background=False):
        return engines.EngineSwitcher(
            self.cfg, background=background,
            prefetch_voz=prefetch or (lambda *_: self.events.append("prefetch")),
            download_whisper=lambda *_: self.events.append("download_whisper"),
            delete_whisper=lambda _: self.events.append("delete_whisper"),
            delete_voz=lambda _: self.events.append("delete_voz"),
            notify=lambda state, text: self.notifications.append((state, text)),
        )

    def watch_commits(self):
        def on_change(old, new):
            if old["stt"]["engine"] != new["stt"]["engine"]:
                self.commits.append((self.cfg.get("stt.engine"), self.cfg.get("stt.pending_engine")))
                self.events.append("commit")
        self.cfg.on_change(on_change)

    def test_voz_deletes_whisper_only_after_successful_reload(self):
        self.cfg.set("stt.pending_engine", "voz")
        self.watch_commits()
        switcher = self.switcher()
        self.assertTrue(switcher.start_pending())
        self.assertEqual(self.events, ["prefetch", "commit"])
        self.assertEqual(self.commits, [("voz", "")])
        self.assertEqual(switcher.committed_to(), "voz")

        switcher.reload_done("voz", True)
        switcher.reload_done("voz", True)
        self.assertEqual(self.events, ["prefetch", "commit", "delete_whisper"])
        self.assertFalse(switcher.busy())
        self.assertEqual(switcher.committed_to(), "")

    def test_prefetch_failure_explains_when_update_will_retry(self):
        def fail(*_):
            self.events.append("prefetch")
            raise voz.VozUnavailable("fetch failed")

        for update in (True, False):
            with self.subTest(update=update):
                pending = "voz" if update else ""
                self.cfg.set("stt.pending_engine", pending)
                self.events.clear()
                self.notifications.clear()
                switcher = self.switcher(prefetch=fail)
                if update:
                    self.assertTrue(switcher.start_pending())
                else:
                    self.assertEqual(switcher.switch_to("voz"), "")
                self.assert_engines(self.cfg, "whisper", pending)
                self.assertEqual(self.events, ["prefetch"])
                self.assertEqual(switcher.committed_to(), "")
                self.assertFalse(switcher.busy())
                status = switcher.status_text()
                self.assertTrue(status.startswith("Couldn't download Voz"), status)
                self.assertIn("Still using Whisper", status)
                self.assertEqual("next start" in status, update)
                self.assertEqual([n for n in self.notifications if n[0] == "error"], [("error", status)])

    def test_failed_reload_restores_engine_and_update_pending(self):
        for update in (True, False):
            with self.subTest(update=update):
                pending = "voz" if update else ""
                self.cfg.set("stt.pending_engine", pending)
                self.events.clear()
                switcher = self.switcher()
                if update:
                    self.assertTrue(switcher.start_pending())
                else:
                    self.assertEqual(switcher.switch_to("voz"), "")
                self.assert_engines(self.cfg, "voz")
                switcher.reload_done("whisper", False, "boom")
                self.assert_engines(self.cfg, "whisper", pending)
                self.assertEqual(self.events, ["prefetch"])
                self.assertFalse(switcher.busy())
                self.assertEqual(switcher.committed_to(), "")

    def test_unsaved_config_keeps_old_model(self):
        switcher = self.switcher()
        self.assertEqual(switcher.switch_to("voz"), "")
        self.assertEqual(switcher.committed_to(), "voz")
        self.cfg.save_error = "disk full"
        switcher.reload_done("voz", True)
        self.assertEqual(self.events, ["prefetch"])
        self.assertFalse(switcher.busy())

    def test_only_one_background_switch_runs(self):
        entered = threading.Event()
        release = threading.Event()

        def prefetch(*_):
            self.events.append("prefetch")
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test did not release prefetch")

        switcher = self.switcher(prefetch=prefetch, background=True)
        threads = []

        def capture_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            threads.append(thread)
            return thread

        real_thread = threading.Thread
        with mock.patch.object(engines.threading, "Thread", side_effect=capture_thread):
            try:
                self.assertEqual(switcher.switch_to("voz"), "")
                self.assertTrue(entered.wait(5))
                self.assertTrue(switcher.switch_to("whisper").startswith("Already switching"))
            finally:
                release.set()
                for thread in threads:
                    thread.join(5)
                    self.assertFalse(thread.is_alive())
            self.assertEqual(switcher.committed_to(), "voz")
            switcher.reload_done("voz", True)
            threads[-1].join(5)
            self.assertFalse(threads[-1].is_alive())
        self.assertFalse(switcher.busy())
        self.assertEqual(self.events, ["prefetch", "delete_whisper"])

    def test_selecting_current_engine_does_nothing(self):
        switcher = self.switcher()
        self.assertEqual(switcher.switch_to("whisper"), "")
        self.assertFalse(switcher.busy())
        self.assertEqual(self.events, [])
        self.assertEqual(self.notifications, [])

    def test_unsupported_language_blocks_voz_and_clears_pending(self):
        self.cfg.update({"stt": {"language": "ja", "pending_engine": "voz"}})
        switcher = self.switcher()
        self.assertTrue(switcher.switch_to("voz"))
        self.assert_engines(self.cfg, "whisper", "voz")
        self.assertFalse(switcher.start_pending())
        self.assert_engines(self.cfg, "whisper")
        self.assertEqual(self.events, [])
        self.assertEqual(self.notifications, [])

    def test_pending_waits_for_game_and_only_tries_once(self):
        def fail(*_):
            self.events.append("prefetch")
            raise voz.VozUnavailable("fetch failed")

        self.cfg.set("stt.pending_engine", "voz")
        switcher = self.switcher(prefetch=fail)
        self.assertFalse(switcher.start_pending(is_game=True))
        self.assertEqual(self.events, [])
        self.assert_engines(self.cfg, "whisper", "voz")
        self.assertTrue(switcher.start_pending(is_game=False))
        self.assert_engines(self.cfg, "whisper", "voz")
        self.assertFalse(switcher.start_pending())
        self.assertEqual(self.events, ["prefetch"])

    def test_commit_settles_when_config_already_names_target(self):
        def prefetch(*_):
            self.cfg.set("stt.engine", "voz")          # a reset or hand edit while it downloaded
        switcher = self.switcher(prefetch=prefetch)
        switcher._in_use = lambda engine: engine == "voz"
        self.assertEqual(switcher.switch_to("voz"), "")
        self.assertFalse(switcher.busy())               # never stuck waiting for a reload that does not come
        self.assertEqual(switcher.committed_to(), "")
        self.assertEqual(self.events, ["delete_whisper"])

    def test_commit_settles_without_delete_when_target_not_loaded(self):
        def prefetch(*_):
            self.cfg.set("stt.engine", "voz")
        switcher = self.switcher(prefetch=prefetch)
        switcher._in_use = lambda engine: False
        self.assertEqual(switcher.switch_to("voz"), "")
        self.assertFalse(switcher.busy())
        self.assertEqual(switcher.committed_to(), "")
        self.assertEqual(self.events, [])

    def test_unusual_engine_value_counts_as_already_there(self):
        def prefetch(*_):
            self.cfg.set("stt.engine", "Voz ")          # the app reads this as voz: no reload will come
        switcher = self.switcher(prefetch=prefetch)
        switcher._in_use = lambda engine: False
        self.assertEqual(switcher.switch_to("voz"), "")
        self.assertFalse(switcher.busy())

    def test_commit_overridden_by_hand_edit_is_dropped(self):
        switcher = self.switcher()
        self.assertEqual(switcher.switch_to("voz"), "")
        self.assertEqual(switcher.committed_to(), "voz")
        switcher.settle()                               # config still says voz: keep waiting for its reload
        self.assertTrue(switcher.busy())
        self.cfg.set("stt.engine", "whisper")           # hand edit before the reload reported
        switcher.settle()
        self.assertFalse(switcher.busy())
        self.assertEqual(switcher.committed_to(), "")
        self.assertNotIn("delete_whisper", self.events)
        self.assert_engines(self.cfg, "whisper")

    def test_language_changed_during_download_blocks_commit(self):
        def prefetch(*_):
            self.cfg.set("stt.language", "ja")
        switcher = self.switcher(prefetch=prefetch)
        self.assertEqual(switcher.switch_to("voz"), "")
        self.assert_engines(self.cfg, "whisper")
        self.assertFalse(switcher.busy())
        self.assertEqual(switcher.committed_to(), "")
        self.assertTrue(switcher.status_text().startswith("Couldn't switch to Voz"), switcher.status_text())
        self.assertNotIn("delete_whisper", self.events)

    def test_whisper_deletes_voz_only_after_successful_reload(self):
        self.cfg.set("stt.engine", "voz")
        self.watch_commits()
        switcher = self.switcher()
        self.assertEqual(switcher.switch_to("whisper"), "")
        self.assertEqual(self.events, ["download_whisper", "commit"])
        self.assertEqual(self.commits, [("whisper", "")])
        self.assertEqual(switcher.committed_to(), "whisper")
        switcher.reload_done("whisper", True)
        self.assertEqual(self.events, ["download_whisper", "commit", "delete_voz"])
        self.assertFalse(switcher.busy())
        self.assertEqual(switcher.committed_to(), "")


class DeletionTest(TempConfigTest):
    def setUp(self):
        super().setUp()
        self.cache = self.root / "hub"
        self.cache.mkdir()

    def put_file(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep me")
        return path

    def cached_model(self, name):
        return self.put_file(self.cache / name / "nested" / "weights")

    def test_deletes_only_localflows_whisper_repos(self):
        for name in (TURBO, SMALL, LARGE, OTHER):
            self.cached_model(name)
        version = self.put_file(self.cache / "version.txt")
        cfg = self.config(model="large-v3-turbo")
        allowed = [self.cache / TURBO, self.cache / SMALL]
        self.assertCountEqual(engines.whisper_dirs_to_delete(cfg, cache=self.cache), allowed)
        self.assertCountEqual(engines.delete_whisper_models(cfg, cache=self.cache), allowed)
        self.assertCountEqual(list(self.cache.iterdir()), [self.cache / LARGE, self.cache / OTHER, version])
        for path in (self.cache / LARGE / "nested" / "weights", self.cache / OTHER / "nested" / "weights", version):
            self.assertEqual(path.read_bytes(), b"keep me")
        self.assertEqual(list(self.cache.glob("*.lf-delete-*")), [])

    def test_nondefault_models_keep_cache(self):
        turbo, small = self.cached_model(TURBO), self.cached_model(SMALL)
        local = self.root / "local-model"
        local.mkdir()
        for model in ("large-v3", str(local), r"C:\models\x"):
            with self.subTest(model=model):
                self.assertEqual(engines.delete_whisper_models(self.config(model=model), cache=self.cache), [])
                self.assertTrue(turbo.is_file())
                self.assertTrue(small.is_file())
                self.assertTrue(local.is_dir())

    def test_remove_dir_rejects_outside_disallowed_and_missing_paths(self):
        outside = self.cached_model("nested/" + TURBO).parent.parent
        disallowed = self.cached_model(OTHER).parent.parent
        missing = self.cache / TURBO
        for path in (outside, disallowed, missing):
            with self.subTest(path=path):
                self.assertFalse(engines._remove_dir(path, self.cache, (TURBO,)))
        self.assertTrue(outside.is_dir())
        self.assertTrue(disallowed.is_dir())
        self.assertFalse(missing.exists())

    def test_remove_dir_rejects_symlink(self):
        target = self.root / "target"
        weights = self.put_file(target / "weights")
        link = self.cache / TURBO
        try:
            os.symlink(target, link, target_is_directory=True)
        except OSError as e:
            self.skipTest(f"Cannot create a directory symlink: {e}")
        self.assertFalse(engines._remove_dir(link, self.cache, (TURBO,)))
        self.assertTrue(link.is_symlink())
        self.assertEqual(weights.read_bytes(), b"keep me")

    def test_sweeps_only_allowed_leftovers(self):
        allowed = self.cached_model(TURBO + ".lf-delete-123-456")
        disallowed = self.cached_model(OTHER + ".lf-delete-123-456")
        self.assertEqual(engines.delete_whisper_models(self.config(), cache=self.cache), [])
        self.assertFalse(allowed.parent.parent.exists())
        self.assertEqual(disallowed.read_bytes(), b"keep me")

    def test_deletes_only_voz_bundle(self):
        bundle = self.root / VOZ_BUNDLE
        self.put_file(bundle / ENCODER)
        sibling = self.put_file(bundle.parent / "other" / "weights")
        keep = self.put_file(self.root / "keep.txt")
        self.assertTrue(engines.delete_voz_bundle(self.root))
        self.assertFalse(bundle.exists())
        self.assertEqual(sibling.read_bytes(), b"keep me")
        self.assertEqual(keep.read_bytes(), b"keep me")

    def test_hub_cache_uses_huggingface_constant(self):
        from huggingface_hub import constants

        with mock.patch.object(constants, "HF_HUB_CACHE", str(self.cache)):
            self.assertEqual(engines.hf_hub_cache(), self.cache)


class TranscriberTest(TempConfigTest):
    def setUp(self):
        super().setUp()
        import faster_whisper
        import huggingface_hub

        FakeClient.instances.clear()
        FakeClient.fail = None
        self.addCleanup(FakeClient.instances.clear)
        self.addCleanup(setattr, FakeClient, "fail", None)
        self.patch(voz, "VozClient", FakeClient)
        self.patch(stt, "add_cuda_dll_dirs")
        self.patch(stt, "_cuda_device_count", return_value=1)
        self.patch(stt.Transcriber, "_patch_dynamic_padding")
        self.patch(stt.Transcriber, "_warmup")
        self.whisper = self.patch(faster_whisper, "WhisperModel")
        self.snapshot = self.patch(huggingface_hub, "snapshot_download", side_effect=self.missing_snapshot)
        self.transcriber = stt.Transcriber(self.config(engine="voz", device="cuda", compute_type="float16"))
        self.addCleanup(self.transcriber.unload)

    def missing_snapshot(self, *args, **kwargs):
        if kwargs.get("local_files_only") is True:
            raise FileNotFoundError("model is not cached")
        raise AssertionError("unexpected network lookup")

    def assert_local_lookups_only(self):
        self.assertTrue(self.snapshot.call_args_list)
        for call in self.snapshot.call_args_list:
            self.assertIs(call.kwargs.get("local_files_only"), True, call)

    def test_voz_start_failure_with_no_whisper_keeps_voz_ready(self):
        FakeClient.fail = voz.VozUnavailable("no node")
        t = self.transcriber
        t.load()
        self.assert_local_lookups_only()
        self.whisper.assert_not_called()
        self.assertEqual(t.engine, "voz")
        self.assertTrue(t.ready)
        self.assertTrue(t.error.startswith("Voz:"), t.error)

    def test_voz_start_failure_loads_cached_whisper(self):
        model = self.root / "snapshot"
        model.mkdir()

        def cached_snapshot(*args, **kwargs):
            if kwargs.get("local_files_only") is True:
                return str(model)
            raise AssertionError("unexpected network lookup")

        self.snapshot.side_effect = cached_snapshot
        FakeClient.fail = voz.VozUnavailable("no node")
        t = self.transcriber
        t.load()
        self.assert_local_lookups_only()
        self.whisper.assert_called_once_with(str(model), device="cuda", compute_type="float16")
        self.assertEqual(t.engine, "whisper")
        self.assertTrue(t.ready)

    def test_mid_session_voz_failure_never_downloads(self):
        t = self.transcriber
        t.load()
        client = t.model

        def die(_audio):
            client.stopped = True
            raise voz.VozUnavailable("gone")

        client.transcribe = die
        with self.assertRaisesRegex(stt.SpeechUnavailable, "gone"):
            t.transcribe(np.zeros(16000, dtype=np.float32))
        self.assert_local_lookups_only()
        self.whisper.assert_not_called()
        self.assertEqual(t.engine, "voz")
        self.assertTrue(t.ready)

    def test_whisper_gpu_failure_may_download_cpu_fallback(self):
        def build(_path, *, device, **kwargs):
            if device == "cuda":
                raise RuntimeError("GPU load failed")
            return mock.Mock()

        self.whisper.side_effect = build
        t = self.transcriber
        t.cfg.set("stt.engine", "whisper")
        t.load()
        self.assertEqual(self.whisper.call_count, 2)
        self.assertEqual(self.whisper.call_args_list[0].kwargs["device"], "cuda")
        self.whisper.assert_called_with("Systran/faster-whisper-small.en", device="cpu",
                                        compute_type="int8", cpu_threads=8)
        self.assertEqual(t.engine, "whisper")
        self.assertTrue(t.ready)

    def test_cpu_voz_failure_stays_on_the_cpu(self):
        t = self.transcriber
        t.load(strict=True, engine="voz", voz_ep="cpu")        # game mode's CPU variant
        client = t.model

        def boom(audio):
            client.stopped = True
            raise voz.VozUnavailable("gone")
        client.transcribe = boom

        def no_whisper(**kw):
            t.unload()                                          # got as far as ending the Voz client
            raise FileNotFoundError("not downloaded")
        with mock.patch.object(t, "_load_whisper", side_effect=no_whisper) as lw:
            with self.assertRaises(stt.SpeechUnavailable):
                t.transcribe(np.zeros(16000, dtype=np.float32))
        kw = lw.call_args.kwargs
        self.assertEqual((kw["device"], kw["compute"], kw["name"], kw["local_only"]), ("cpu", "int8", "small.en", True))
        self.assertEqual((t.engine, t.model.ep_wanted), ("voz", "cpu"))     # the retry stays on the CPU too
        self.assertTrue(t.ready)

    def test_cpu_provider_is_replaced_by_configured_auto_provider(self):
        t = self.transcriber
        t.load(strict=True, engine="voz", voz_ep="cpu")
        cpu = t.model
        self.assertEqual(cpu.ep_wanted, "cpu")
        self.assertFalse(cpu.stopped)
        t.load(strict=True)
        self.assertIsNot(t.model, cpu)
        self.assertEqual(t.model.ep_wanted, "auto")
        self.assertTrue(cpu.stopped)
        self.assertEqual(FakeClient.instances, [cpu, t.model])


class AppSpeechTest(TempConfigTest):
    def new_app(self):
        from localflow.app import LocalFlowApp

        app = LocalFlowApp.__new__(LocalFlowApp)
        app.cfg = self.config(engine="voz")
        return app

    def test_game_mode_loads_engine_specific_cpu_model(self):
        app = self.new_app()
        app.cfg.set("game_mode.while_active", "cpu")
        app.stt = mock.Mock()
        app._load_game_cpu_model()
        app.stt.load.assert_called_once_with(strict=True, engine="voz", voz_ep="cpu")
        app.stt.load.reset_mock()
        app.cfg.set("stt.engine", "whisper")
        app._load_game_cpu_model()
        app.stt.load.assert_called_once_with(strict=True, device="cpu", compute="int8", name="small.en",
                                             cpu_threads=4)

    def reload_app(self, *, loaded="whisper", fail=False, committed="voz"):
        app = self.new_app()
        speech = app.stt = SimpleNamespace(ready=True, engine=loaded, model=object(), error=None)
        calls = mock.Mock()

        def unload():
            speech.ready, speech.model, speech.engine = False, None, "whisper"

        def load(**kwargs):
            engine = kwargs.get("engine", app.cfg.get("stt.engine"))
            if fail and engine == "voz":
                speech.error = "boom"
                return
            speech.engine, speech.model, speech.ready, speech.error = engine, object(), True, None

        speech.unload = calls.unload
        speech.unload.side_effect = unload
        speech.load = calls.load
        speech.load.side_effect = load
        app.engines = SimpleNamespace(committed_to=lambda: committed, reload_done=calls.reload_done,
                                      settle=lambda: None)
        app._show_loading = mock.Mock()
        app._set_status = mock.Mock()
        app._ready_status = mock.Mock(return_value=("Ready", "ready"))
        app._end_loading = mock.Mock()
        app._cpu_fallback = mock.Mock(return_value=False)
        app._voz_down = mock.Mock(return_value=False)
        app._fail_status = ""

        def changed(*path):
            return path == ("stt", "engine")

        changed.engine_changed = True
        app._reload_stt(changed)
        return app, calls.mock_calls

    def test_reload_unloads_first_and_loads_locally(self):
        app, calls = self.reload_app()
        self.assertEqual(calls, [mock.call.unload(), mock.call.load(local_only=True),
                                 mock.call.reload_done("voz", True, "")])
        self.assertTrue(app.stt.ready)
        self.assertEqual(app.stt.engine, "voz")

    def test_reload_failure_brings_back_whisper_locally(self):
        app, calls = self.reload_app(fail=True)
        self.assertEqual(calls, [mock.call.unload(), mock.call.load(local_only=True),
                                 mock.call.reload_done("whisper", False, "boom"),
                                 mock.call.load(engine="whisper", local_only=True)])
        self.assertTrue(app.stt.ready)
        self.assertEqual(app.stt.engine, "whisper")

    def test_reload_for_another_engine_does_not_report(self):
        app, calls = self.reload_app(committed="whisper")      # config says voz: not the switch's reload
        self.assertEqual(calls, [mock.call.unload(), mock.call.load(local_only=False)])

    def test_game_exit_reports_only_a_load_of_the_switch_engine(self):
        app = self.new_app()
        app.engines = mock.Mock()
        app.engines.committed_to.return_value = "voz"
        app.stt = SimpleNamespace(ready=True, engine="whisper", model=object(), error=None)
        app._report_switch("whisper")       # the commit landed while game exit loaded the old engine
        app.engines.reload_done.assert_not_called()
        app._report_switch("voz")
        app.engines.reload_done.assert_called_once_with("whisper", False, "it did not load")

    def test_reload_skips_engine_already_in_use(self):
        app, calls = self.reload_app(loaded="voz")
        self.assertEqual(calls, [mock.call.reload_done("voz", True)])
        self.assertTrue(app.stt.ready)


class VozHelpersTest(TempConfigTest):
    def test_find_node_prefers_bundled_executable(self):
        node = self.root / "bundled" / "node.exe"
        node.parent.mkdir()
        node.touch()
        fallback = str(self.root / "path-node.exe")
        with mock.patch.object(voz, "NODE_EXE", node), mock.patch.object(voz.shutil, "which",
                                                                        return_value=fallback) as which:
            self.assertEqual(voz.find_node(), str(node))
            which.assert_not_called()
            node.unlink()
            self.assertEqual(voz.find_node(), fallback)
            which.assert_called_once_with("node")

    def test_sidecar_uses_own_cache_and_license_state_argument(self):
        self.assertEqual(voz.sidecar_args("node", "cpu", prefetch=True),
                         ["node", str(voz.SERVER_SCRIPT), "--ep", "cpu", "--state", str(voz.LICENSE_STATE),
                          "--prefetch"])
        self.assertEqual(voz.sidecar_env()["DAL_CACHE_ROOT"], str(voz.CACHE_ROOT))

    def test_bundle_cached_checks_encoder(self):
        self.assertFalse(voz.bundle_cached(self.root))
        encoder = self.root / VOZ_BUNDLE / ENCODER
        encoder.parent.mkdir(parents=True)
        encoder.touch()
        self.assertTrue(voz.bundle_cached(self.root))

    def fake_prefetch(self, lines, code):
        proc = mock.Mock(stdout=iter(lines))
        proc.wait.return_value = proc.poll.return_value = code
        return mock.Mock(return_value=proc)

    def test_prefetch_reports_progress_and_provider(self):
        popen = self.fake_prefetch([b'{"ev":"download","fraction":0.5}\n', b'{"ev":"ready","ep":"cpu"}\n'], 0)
        on_download = mock.Mock()
        with mock.patch.object(voz, "check_installed", return_value="node"), \
                mock.patch.object(voz.VozClient, "_assign_job", return_value=None):
            self.assertEqual(voz.prefetch(ep="dml", on_download=on_download, timeout=5, popen=popen,
                                          log_path=self.root / "prefetch.log"), "cpu")
        on_download.assert_called_once_with(0.5)
        self.assertIn("--prefetch", popen.call_args.args[0])
        self.assertEqual(popen.call_args.kwargs["env"]["DAL_CACHE_ROOT"], str(voz.CACHE_ROOT))

    def test_prefetch_reports_sidecar_failure(self):
        popen = self.fake_prefetch([b'{"ev":"error","message":"fetch failed"}\n'], 1)
        with mock.patch.object(voz, "check_installed", return_value="node"), \
                mock.patch.object(voz.VozClient, "_assign_job", return_value=None):
            with self.assertRaisesRegex(voz.VozUnavailable, "fetch failed"):
                voz.prefetch(timeout=5, popen=popen, log_path=self.root / "prefetch.log")

    def test_client_restart_cooldown(self):
        client = voz.VozClient(log_path=self.root / "voz.log")
        audio = np.zeros(16000, dtype=np.float32)
        with mock.patch.object(client, "_start", side_effect=voz.VozUnavailable("down")) as start:
            with self.assertRaisesRegex(voz.VozUnavailable, "down"):
                client.transcribe(audio)
            start.assert_called_once()
            with self.assertRaisesRegex(voz.VozUnavailable, "down"):
                client.transcribe(audio)
            start.assert_called_once()
            client._failed_at -= voz.RETRY_AFTER_S + 1
            with self.assertRaisesRegex(voz.VozUnavailable, "down"):
                client.transcribe(audio)
            self.assertEqual(start.call_count, 2)


class SettingsEngineTest(TempConfigTest):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.qapp = QApplication.instance() or QApplication([])

    def make_window(self, **speech):
        from localflow.settings_ui import SettingsWindow
        from test_unit_window_open import wait_devices

        cfg = self.config(**speech)
        switcher = mock.Mock(busy=mock.Mock(return_value=False), status_text=mock.Mock(return_value=""))
        app = SimpleNamespace(engines=switcher, switch_engine=mock.Mock(return_value=""))
        devices = {"inputs": ["Mic"], "outputs": ["Phones"], "default_input": "Mic", "default_output": "Phones"}
        window = SettingsWindow(cfg, lambda: ["Mic"], lambda: False, lambda _: None,
                                get_default_mic=lambda: "", app=app, get_devices=lambda: devices)
        self.addCleanup(window.deleteLater)
        wait_devices(window)
        return window

    def pick(self, window, engine):
        combo = window.engine_combo
        index = combo.findData(engine)
        self.assertGreaterEqual(index, 0)
        combo.setCurrentIndex(index)
        combo.activated.emit(index)

    def test_engine_choices_are_in_order_and_excluded_from_save(self):
        window = self.make_window()
        combo = window.engine_combo
        self.assertEqual([combo.itemData(i) for i in range(combo.count())], ["voz", "whisper"])
        self.assertEqual([combo.itemText(i) for i in range(combo.count())], ["Voz", "Whisper"])
        self.assertNotIn("engine", window._collect()["stt"])

    def test_picker_requests_switch_and_shows_configured_engine(self):
        window = self.make_window(engine="voz")
        self.pick(window, "whisper")
        window.app.switch_engine.assert_called_once_with("whisper")
        self.assertEqual(window.engine_combo.currentData(), "voz")

    def test_picker_blocks_voz_for_japanese(self):
        window = self.make_window(engine="whisper", language="ja")
        self.pick(window, "voz")
        window.app.switch_engine.assert_not_called()
        self.assertEqual(window.engine_combo.currentData(), "whisper")

    def test_picker_is_disabled_during_switch(self):
        window = self.make_window()
        self.assertTrue(window.engine_combo.isEnabled())
        window.app.engines.busy.return_value = True
        window._sync_engine_picker()
        self.assertFalse(window.engine_combo.isEnabled())

    def test_whisper_model_row_tracks_configured_engine(self):
        window = self.make_window(engine="voz")
        self.assertTrue(window.model_row.isHidden())
        window.config.set("stt.engine", "whisper")
        window._sync_engine_picker()
        self.assertFalse(window.model_row.isHidden())

    def test_about_credits_include_voz_model_and_license_links(self):
        label = self.make_window().credits_label
        for text in ("https://desertant.com", "nvidia/parakeet-tdt-0.6b-v3", "CC BY 4.0",
                     "creativecommons.org/licenses/by/4.0"):
            with self.subTest(text=text):
                self.assertIn(text, label.text())
        self.assertTrue(label.openExternalLinks())


if __name__ == "__main__":
    unittest.main()
