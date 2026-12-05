"""Offline tests for the low-memory defaults: Whisper's compute type chosen from the card's memory (stt.compute_type
"auto" + the compute_auto_v1 migration), the Q6_K cleanup model pins, and switching an existing install to it from
the model pickers (download first, switch only to a verified file, then offer to delete the old one)."""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from localflow import cleanup, config as config_mod, modeldl, stt  # noqa: E402
from localflow.config import Config, DEFAULTS  # noqa: E402

Q6 = "LFM3-1.7B-LocalFlow-r1e3-Q6_K.gguf"
Q8 = "LFM3-1.7B-LocalFlow-r1e3-Q8_0.gguf"


class ComputeType(unittest.TestCase):
    def r(self, value, mib, device="cuda"):
        return stt.resolve_compute_type(value, device, total_mib=lambda: mib)[0]

    def test_auto_by_card_size(self):
        self.assertEqual(stt.SMALL_GPU_MIB, 10240)
        self.assertEqual(self.r("auto", 8192), "int8_float16")       # 8 GB card
        self.assertEqual(self.r("auto", 6144), "int8_float16")       # 6 GB card
        self.assertEqual(self.r("auto", 10239), "int8_float16")      # just under the threshold
        self.assertEqual(self.r("auto", 10240), "float16")           # 10 GB card: at the threshold keeps float16
        self.assertEqual(self.r("auto", 12288), "float16")
        self.assertEqual(self.r("auto", 16311), "float16")           # RTX 5060 Ti 16 GB
        self.assertEqual(self.r("AUTO", 8192), "int8_float16")

    def test_auto_keeps_float16_when_unknown_or_cpu(self):
        self.assertEqual(self.r("auto", None), "float16")            # no NVIDIA driver / nvidia-smi failed
        self.assertEqual(self.r("auto", 0), "float16")

        def boom():
            raise OSError("nvidia-smi broke")
        self.assertEqual(stt.resolve_compute_type("auto", "cuda", total_mib=boom)[0], "float16")
        self.assertEqual(self.r("auto", 8192, device="cpu"), "float16")     # what CPU configs always got

    def test_explicit_values_are_used_as_they_are(self):
        self.assertEqual(stt.resolve_compute_type("float16", "cuda", total_mib=lambda: 8192), ("float16", ""))
        self.assertEqual(self.r("int8", 16311), "int8")
        self.assertEqual(self.r("int8_float16", 16311), "int8_float16")
        self.assertEqual(self.r("", 8192), "float16")

    def test_gpu_total_mib_reads_nvidia_smi_once(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout="8188\n16311\n")    # two cards: the first one counts
        with mock.patch.dict(os.environ, {stt.GPU_MIB_ENV: ""}), mock.patch.object(stt, "_gpu_mib_cache", []), \
                mock.patch.object(stt, "_nvidia_smi", return_value="nvidia-smi"), \
                mock.patch.object(subprocess, "run", run):
            self.assertEqual(stt.gpu_total_mib(), 8188)
            self.assertEqual(stt.gpu_total_mib(), 8188)
        self.assertEqual(len(calls), 1)
        self.assertIn("--query-gpu=memory.total", calls[0])

    def test_gpu_total_mib_failures_give_none(self):
        cases = [SimpleNamespace(returncode=9, stdout="8188\n"), SimpleNamespace(returncode=0, stdout=""),
                 subprocess.TimeoutExpired("nvidia-smi", 10)]
        for c in cases:
            def run(cmd, c=c, **kw):
                if isinstance(c, Exception):
                    raise c
                return c
            with mock.patch.dict(os.environ, {stt.GPU_MIB_ENV: ""}), mock.patch.object(stt, "_gpu_mib_cache", []), \
                    mock.patch.object(stt, "_nvidia_smi", return_value="nvidia-smi"), \
                    mock.patch.object(subprocess, "run", run):
                self.assertIsNone(stt.gpu_total_mib())
        with mock.patch.dict(os.environ, {stt.GPU_MIB_ENV: ""}), mock.patch.object(stt, "_gpu_mib_cache", []), \
                mock.patch.object(stt, "_nvidia_smi", return_value=None):
            self.assertIsNone(stt.gpu_total_mib())       # no NVIDIA driver installed

    def test_test_override(self):
        with mock.patch.dict(os.environ, {stt.GPU_MIB_ENV: "8192"}), mock.patch.object(stt, "_gpu_mib_cache", [16311]):
            self.assertEqual(stt.gpu_total_mib(), 8192)
            self.assertEqual(stt.resolve_compute_type("auto", "cuda")[0], "int8_float16")

    def _load(self, mib, cfg_value="auto", cuda_devices=1, fail_gpu=False):
        """Transcriber.load with a fake WhisperModel: returns [(device, compute_type)] of each model built."""
        import faster_whisper
        built = []

        class FakeWhisper:
            def __init__(self, path, device, compute_type, **kw):
                if fail_gpu and device == "cuda":
                    raise RuntimeError("CUDA out of memory")
                built.append((device, compute_type))
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        cfg.set("stt.compute_type", cfg_value, save=False)
        cfg.set("stt.engine", "whisper", save=False)       # Voz is the default engine
        t = stt.Transcriber(cfg)
        with mock.patch.object(faster_whisper, "WhisperModel", FakeWhisper), \
                mock.patch.object(stt, "add_cuda_dll_dirs", lambda: None), \
                mock.patch.object(stt.Transcriber, "_patch_dynamic_padding", staticmethod(lambda *a: None)), \
                mock.patch.object(stt.Transcriber, "_resolve_staged", lambda self, n, local_only=False: n), \
                mock.patch.object(stt.Transcriber, "_warmup", lambda self, m: None), \
                mock.patch.object(stt, "_cuda_device_count", lambda: cuda_devices), \
                mock.patch.object(stt, "gpu_total_mib", lambda: mib):
            t.load()
        return t, built

    def test_load_uses_the_resolved_type(self):
        t, built = self._load(8192)
        self.assertEqual(built, [("cuda", "int8_float16")])
        self.assertEqual((t.device, t.compute), ("cuda", "int8_float16"))
        t, built = self._load(16311)
        self.assertEqual(built, [("cuda", "float16")])
        t, built = self._load(8192, cfg_value="float16")         # a deliberate float16 sticks on a small card
        self.assertEqual(built, [("cuda", "float16")])

    def test_cpu_fallback_unchanged(self):
        t, built = self._load(None, cuda_devices=0)              # no CUDA device: straight to the CPU model
        self.assertEqual(built, [("cpu", "int8")])
        self.assertEqual((t.device, t.model_name), ("cpu", "small.en"))
        t, built = self._load(8192, fail_gpu=True)               # GPU load fails: CPU int8 fallback as before
        self.assertEqual(built, [("cpu", "int8")])
        # game mode's CPU model passes its compute type explicitly: "auto" never touches it
        self.assertEqual(stt.resolve_compute_type("int8", "cpu", total_mib=lambda: 8192)[0], "int8")


class ComputeMigration(unittest.TestCase):
    def write(self, data):
        d = Path(tempfile.mkdtemp())
        (d / "config.json").write_text(json.dumps(data), encoding="utf-8")
        return d / "config.json"

    def test_default_is_auto(self):
        self.assertEqual(DEFAULTS["stt"]["compute_type"], "auto")
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")   # fresh install
        self.assertEqual(cfg.get("stt.compute_type"), "auto")
        self.assertIn("compute_auto_v1", cfg.get("migrations"))

    def test_old_float16_becomes_auto_once(self):
        p = self.write({"stt": {"model": "large-v3-turbo", "compute_type": "float16"},
                        "migrations": ["email_style_v1", "casual_format_v1", "casual_format_v2", "model_defaults_v1",
                                       "grammar_v1"]})
        cfg = Config(path=p)
        self.assertEqual(cfg.get("stt.compute_type"), "auto")
        disk = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(disk["stt"]["compute_type"], "auto")
        self.assertIn("compute_auto_v1", disk["migrations"])
        # the user sets float16 again afterwards: it sticks
        cfg.set("stt.compute_type", "float16")
        self.assertEqual(Config(path=p).get("stt.compute_type"), "float16")
        self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["stt"]["compute_type"], "float16")

    def test_other_values_untouched(self):
        for v in ("int8", "int8_float16", "float32", "auto"):
            self.assertEqual(Config(path=self.write({"stt": {"compute_type": v}})).get("stt.compute_type"), v)
        data = {"stt": "broken"}
        self.assertFalse(config_mod._migrate_compute_auto(data))


class ModelPins(unittest.TestCase):
    def test_default_is_q6k(self):
        self.assertEqual(modeldl.DEFAULT_MODEL, Q6)
        self.assertEqual(modeldl.PREVIOUS_DEFAULT, Q8)
        self.assertEqual(DEFAULTS["cleanup"]["model_path"], f"models/{Q6}")
        info = modeldl.REGISTRY[Q6]
        self.assertEqual(info.size, 1427637536)
        self.assertEqual(info.sha256, "556e26342e0fea2ee3ca7e123c366cab7a7d829b1f997271125568cd644da8d7")
        self.assertEqual(info.url, f"https://github.com/AverWasTaken/localflow/releases/download/v1.2.0/{Q6}")
        self.assertTrue(info.listed)
        self.assertEqual(modeldl.gb(info.size), "1.3")

    def test_q8_still_known_but_not_offered(self):
        info = modeldl.REGISTRY[Q8]
        self.assertEqual((info.size, info.sha256), (1846237728,
                         "d7581422f333d2aef23118966a14c6f9363f2e6c6316d39b79c8535efc070e16"))
        self.assertEqual(info.url, f"https://github.com/AverWasTaken/localflow/releases/download/v1.2.0/{Q8}")
        self.assertFalse(info.listed)
        d = Path(tempfile.mkdtemp())
        names = [n for n, _ in cleanup.list_model_choices(d)]
        self.assertEqual(names, [Q6])          # empty models/: only the default is offered for download
        (d / Q8).write_bytes(b"x")             # an existing install: its Q8_0 file plus the Q6_K download
        self.assertEqual(cleanup.list_model_choices(d), [
            (Q6, "LFM3-1.7B-LocalFlow-r1e3-Q6_K (download, 1.3 GB, less GPU memory)"),
            (Q8, "LFM3-1.7B-LocalFlow-r1e3-Q8_0")])

    def test_q6k_gets_the_fine_tune_prompt(self):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        model = Path("models") / Q6
        self.assertEqual(cleanup._per_model_family(cfg, "model_prompt", model), "compact")
        self.assertEqual(cleanup._per_model_family(cfg, "model_request", model), {"stop": ["<think>", "</think>"]})

    def test_installer_pins_match(self):
        text = (ROOT / "install.ps1").read_text(encoding="utf-8")

        def var(name):
            m = re.search(rf"^\${name}\s*=\s*'([^']*)'", text, re.M)
            self.assertIsNotNone(m, name)
            return m.group(1)
        self.assertEqual(var("ModelFile"), modeldl.DEFAULT_MODEL)
        self.assertEqual(var("ModelSha256"), modeldl.REGISTRY[modeldl.DEFAULT_MODEL].sha256)
        self.assertEqual(var("ModelTag"), modeldl.MODEL_RELEASE_TAG)
        self.assertEqual(var("OldModelFile"), modeldl.PREVIOUS_DEFAULT)


class _Emitter:
    def __init__(self):
        self.sent = []

    def emit(self, *a):
        self.sent.append(a)


class SwitchFlow(unittest.TestCase):
    """LocalFlowApp.select_cleanup_model / _on_download_done / _finish_switch / _ask_delete_old_model on a bare
    instance: an existing install with the Q8_0 file switches to Q6_K."""

    def make(self, files=(Q8,), current=Q8, enabled=True, start_ok=True):
        from localflow import app as app_mod
        self.models = Path(tempfile.mkdtemp())
        for f in files:
            (self.models / f).write_bytes(b"model")
        a = app_mod.LocalFlowApp.__new__(app_mod.LocalFlowApp)
        a.cfg = Config(path=Path(tempfile.mkdtemp()) / "config.json")
        a.cfg.set("cleanup.model_path", str(self.models / current), save=False)
        a.cfg.set("cleanup.enabled", enabled, save=False)
        a.downloads = SimpleNamespace(started=[], active=lambda n: False,
                                      start=lambda n, p, d: a.downloads.started.append(n) or start_ok)
        a.toasts = []
        a.bridge = SimpleNamespace(toast=SimpleNamespace(emit=lambda s, t: a.toasts.append((s, t))),
                                   model_ready=_Emitter(), offer_delete=_Emitter())
        a.statuses = []
        a._set_status = lambda t, i: a.statuses.append((t, i))
        a._refresh_ready_status = lambda: a.statuses.append(("ready", "ready"))
        a.cleaner = SimpleNamespace(server=SimpleNamespace(ready=True))
        a.settings_win = None
        a._dl_pct = -1
        a._switch_to = a._switch_from = a._offer_delete = ""
        a._shutdown = threading.Event()
        self.app_mod = app_mod
        return a

    def pick(self, a, name=Q6):
        # select_cleanup_model builds "models/<name>": point the project's models/ at the temp folder
        with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a.select_cleanup_model(name)

    def resolve(self, p):
        p = Path(str(p))
        return p if p.is_absolute() else self.models / p.name

    def same(self, a, b):
        return bool(a) and bool(b) and os.path.normcase(str(self.resolve(a))) == os.path.normcase(str(self.resolve(b)))

    def done(self, a, name, ok, err=""):
        with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a._on_download_done(name, ok, err)

    def test_pick_downloads_first_and_keeps_the_current_model(self):
        a = self.make()
        self.pick(a)
        self.assertEqual(a.downloads.started, [Q6])
        self.assertTrue(a.cfg.get("cleanup.model_path").endswith(Q8))        # config not changed yet
        self.assertEqual(a._switch_to, Q6)
        self.assertIn("still using", a.toasts[-1][1])

    def test_download_failed_or_hash_mismatch_keeps_old_model(self):
        for err in ("HTTP 404 Not Found", "checksum mismatch for x (expected a, got b) - download discarded"):
            a = self.make()
            self.pick(a)
            self.done(a, Q6, False, err)
            self.assertTrue(a.cfg.get("cleanup.model_path").endswith(Q8))
            self.assertEqual(a._switch_to, "")
            self.assertEqual(a.toasts[-1][0], "error")
            self.assertIn("still using", a.toasts[-1][1])
            self.assertEqual(a.bridge.model_ready.sent, [])
            self.assertTrue((self.models / Q8).is_file())

    def test_cancel_on_quit_changes_nothing(self):
        a = self.make()
        self.pick(a)
        a._shutdown.set()
        self.done(a, Q6, False, "cancelled")
        self.assertTrue(a.cfg.get("cleanup.model_path").endswith(Q8))
        self.assertEqual(a.bridge.model_ready.sent, [])
        # next start: the config still names Q8_0, whose file is there - it is used, nothing downloads
        self.assertIsNone(self.app_mod.LocalFlowApp._missing_download(a, a.cfg.get("cleanup.model_path")))

    def wire_load(self, a, restart_ok=True, game=False):
        """The real _on_config_change (it starts a cfg-apply thread); that thread runs only _apply_cleanup_model,
        whose restart waits until _finish_switch has returned, like a real llama-server load that takes seconds."""
        a._gpu_lock = threading.RLock()
        a.game_active = game
        a._ensure_cleanup_model = lambda: False
        a._ov = lambda *x: None
        a.switch_returned = threading.Event()
        a.applied = threading.Event()

        def restart():
            self.assertTrue(a.switch_returned.wait(5))
            return restart_ok
        a.cleaner = SimpleNamespace(restart=restart, server=SimpleNamespace(ready=restart_ok, failed="boom"))

        def apply(ch):
            try:
                if ch("cleanup", "model_path"):
                    a._apply_cleanup_model()
            finally:
                a.applied.set()
        a._apply_config = apply
        a.cfg.on_change(a._on_config_change)

    def finish(self, a, old):
        with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a._finish_switch(Q6, old)
            a.switch_returned.set()
            self.assertTrue(a.applied.wait(5))

    def test_verified_download_switches_and_offers_delete(self):
        a = self.make()
        self.pick(a)
        old = a.cfg.get("cleanup.model_path")
        (self.models / Q6).write_bytes(b"new model")        # what a verified download leaves in models/
        self.done(a, Q6, True)
        self.assertEqual(a.bridge.model_ready.sent, [(Q6, old)])
        self.wire_load(a)
        self.finish(a, old)
        self.assertEqual(Path(a.cfg.get("cleanup.model_path")).name, Q6)
        self.assertEqual(a.bridge.offer_delete.sent, [(old,)])          # asked only after the load worked
        self.assertEqual(a._offer_delete, "")

    def test_failed_load_or_game_mode_asks_nothing(self):
        for restart_ok, game in ((False, False), (True, True)):
            a = self.make(files=(Q8, Q6))
            old = a.cfg.get("cleanup.model_path")
            self.wire_load(a, restart_ok, game)
            if game:
                a.switch_returned.set()         # game mode returns before restarting anything
            self.finish(a, old)
            self.assertEqual(a.bridge.offer_delete.sent, [])
            self.assertEqual(a._offer_delete, "")
            self.assertTrue((self.models / Q8).is_file())

    def test_user_picked_another_model_meanwhile(self):
        a = self.make(files=(Q8, "Qwen3.5-4B-Q8_0.gguf"))
        self.pick(a)
        self.pick(a, "Qwen3.5-4B-Q8_0.gguf")                 # switches right away, ends the pending switch
        self.assertTrue(a.cfg.get("cleanup.model_path").endswith("Qwen3.5-4B-Q8_0.gguf"))
        a._apply_cleanup_model = lambda background=False: None
        self.done(a, Q6, True)
        self.assertEqual(a.bridge.model_ready.sent, [])
        self.assertIn("pick it", a.toasts[-1][1])
        self.assertTrue(a.cfg.get("cleanup.model_path").endswith("Qwen3.5-4B-Q8_0.gguf"))

    def test_missing_current_file_or_cleanup_off_switches_right_away(self):
        a = self.make(files=())                              # nothing usable to keep: old behaviour
        self.pick(a)
        self.assertEqual(Path(a.cfg.get("cleanup.model_path")).name, Q6)
        self.assertEqual(a.downloads.started, [])            # _on_config_change / _ensure_cleanup_model fetch it
        a = self.make(enabled=False)
        self.pick(a)
        self.assertEqual(Path(a.cfg.get("cleanup.model_path")).name, Q6)

    def test_delete_offer(self):
        from localflow import theme
        for answer in (False, True):
            a = self.make(files=(Q8, Q6), current=Q6)
            old = str(self.models / Q8)
            with mock.patch.object(theme, "confirm", lambda *args, **kw: answer), \
                    mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                    mock.patch.object(self.app_mod, "same_model", self.same):
                a._ask_delete_old_model(old)
            self.assertEqual((self.models / Q8).is_file(), not answer)
            self.assertTrue((self.models / Q6).is_file())
        a = self.make(files=(Q8,), current=Q8)               # never the model in use
        with mock.patch.object(theme, "confirm", lambda *args, **kw: True), \
                mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a._ask_delete_old_model(str(self.models / Q8))
        self.assertTrue((self.models / Q8).is_file())

    def test_missing_q8_config_uses_the_default(self):
        a = self.make(files=(), current=Q8)
        with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a._retire_missing_previous_default()
        self.assertEqual(a.cfg.get("cleanup.model_path"), f"models/{Q6}")
        a = self.make(files=(Q8,), current=Q8)               # a Q8_0 file that is there stays in use
        with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a._retire_missing_previous_default()
        self.assertTrue(a.cfg.get("cleanup.model_path").endswith(Q8))

    def test_fresh_config_on_an_old_install_keeps_q8(self):
        a = self.make(files=(Q8,), current=Q6)               # config.json deleted, models/ kept: no Q6_K download
        with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                mock.patch.object(self.app_mod, "same_model", self.same):
            a._retire_missing_previous_default()
        self.assertEqual(a.cfg.get("cleanup.model_path"), f"models/{Q8}")
        for files in ((Q6,), (Q6, Q8), ()):                  # Q6_K there, or nothing to fall back to: unchanged
            a = self.make(files=files, current=Q6)
            with mock.patch.object(self.app_mod, "resolve_path", self.resolve), \
                    mock.patch.object(self.app_mod, "same_model", self.same):
                a._retire_missing_previous_default()
            self.assertTrue(a.cfg.get("cleanup.model_path").endswith(Q6))


class SpeechStatusLine(unittest.TestCase):
    def test_text(self):
        from localflow.settings_ui import speech_status_text
        s = lambda **k: SimpleNamespace(ready=True, model_name="large-v3-turbo", device="cuda", compute="float16", **k)
        self.assertEqual(speech_status_text(None), "")
        self.assertEqual(speech_status_text(SimpleNamespace(ready=False)), "")
        self.assertIn("int8_float16", speech_status_text(SimpleNamespace(ready=True, model_name="large-v3-turbo",
                                                                         device="cuda", compute="int8_float16")))
        self.assertIn("float16", speech_status_text(s()))
        self.assertIn("CPU", speech_status_text(SimpleNamespace(ready=True, model_name="small.en", device="cpu",
                                                                compute="int8")))


if __name__ == "__main__":
    unittest.main()
