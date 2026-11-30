"""Speech model files and engine choice: the manifest of what LocalFlow downloaded, removal (never a model that was
already in the shared Hugging Face cache), the downloads (fakes, no network), and the stt.engine migration."""
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localflow import config as config_mod, modeldl, parakeet, sttmodels  # noqa: E402
from localflow.config import DEFAULTS, Config, apply_migrations, deep_merge, initial_engine  # noqa: E402

TURBO = "h2oai/faster-whisper-large-v3-turbo"
SMALL = "Systran/faster-whisper-small.en"


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp())


class Manifest(unittest.TestCase):
    def setUp(self):
        self.man = tmpdir() / "speech-models.json"

    def test_record_entries_forget(self):
        self.assertEqual(sttmodels.entries(manifest=self.man), [])
        sttmodels.record("whisper", "large-v3-turbo", Path("/hub/models--h2oai--x"), "hf", TURBO, self.man)
        sttmodels.record("parakeet", parakeet.PARAKEET_MODEL, Path("/m/parakeet-a"), "local", parakeet.REPO, self.man)
        sttmodels.record("whisper", "large-v3-turbo", Path("/hub/models--h2oai--x"), "hf", TURBO, self.man)   # again
        self.assertEqual([e["name"] for e in sttmodels.entries("whisper", self.man)], ["large-v3-turbo"])
        self.assertEqual(len(sttmodels.entries(manifest=self.man)), 2)
        data = json.loads(self.man.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["models"][0]["repo"], TURBO)

    def test_unreadable_manifest_starts_fresh(self):
        for content in ("{not json", "[1, 2]", '{"models": "x"}'):
            with self.subTest(content=content):
                self.man.write_text(content, encoding="utf-8")
                self.assertEqual(sttmodels.load_manifest(self.man), {"version": 1, "models": []})
                sttmodels.record("whisper", "small.en", Path("/hub/models--Systran--y"), "hf", SMALL, self.man)
                self.assertEqual(len(sttmodels.entries(manifest=self.man)), 1)


class Removal(unittest.TestCase):
    def setUp(self):
        root = tmpdir()
        self.hub, self.models, self.man = root / "hub", root / "models", root / "speech-models.json"
        self.turbo = self._model(self.hub / "models--h2oai--faster-whisper-large-v3-turbo")
        self.small = self._model(self.hub / "models--Systran--faster-whisper-small.en")
        self.shared = self._model(self.hub / "models--Systran--faster-whisper-medium.en")    # not ours
        self.pk = self._model(self.models / parakeet.MODEL_DIR_NAME)

    @staticmethod
    def _model(d: Path) -> Path:
        (d / "snapshots" / "abc").mkdir(parents=True)
        (d / "snapshots" / "abc" / "model.bin").write_bytes(b"x" * 10)
        return d

    def record(self, engine, name, path, kind, repo):
        sttmodels.record(engine, name, path, kind, repo, self.man)

    def test_moving_to_parakeet_removes_listed_whisper_models_and_the_small_fallback(self):
        self.record("whisper", "large-v3-turbo", self.turbo, "hf", TURBO)
        self.record("whisper", "small.en", self.small, "hf", SMALL)
        removed = sttmodels.remove_downloaded("whisper", self.man, self.models)
        self.assertEqual(sorted(removed), sorted([str(self.turbo), str(self.small)]))
        self.assertFalse(self.turbo.exists() or self.small.exists())
        self.assertTrue(self.shared.exists())                   # was in the shared cache already: never touched
        self.assertTrue(self.pk.exists())
        self.assertEqual(sttmodels.entries(manifest=self.man), [])

    def test_shared_cache_model_is_never_removed(self):
        removed = sttmodels.remove_downloaded("whisper", self.man, self.models)    # nothing listed
        self.assertEqual(removed, [])
        self.assertTrue(self.turbo.exists() and self.small.exists() and self.shared.exists())

    def test_moving_to_whisper_removes_the_parakeet_folder(self):
        self.record("parakeet", parakeet.PARAKEET_MODEL, self.pk, "local", parakeet.REPO)
        self.record("whisper", "large-v3-turbo", self.turbo, "hf", TURBO)
        self.assertEqual(sttmodels.remove_downloaded("parakeet", self.man, self.models), [str(self.pk)])
        self.assertFalse(self.pk.exists())
        self.assertTrue(self.turbo.exists())
        self.assertEqual([e["engine"] for e in sttmodels.entries(manifest=self.man)], ["whisper"])

    def test_entries_outside_model_folders_are_dropped_not_deleted(self):
        elsewhere = self._model(tmpdir() / "parakeet-tdt-0.6b-v3-int8")      # a parakeet-* folder, wrong place
        odd = self._model(self.hub / "some-other-folder")
        self.record("parakeet", parakeet.PARAKEET_MODEL, elsewhere, "local", parakeet.REPO)
        self.record("whisper", "large-v3-turbo", odd, "hf", TURBO)          # name does not match the repo
        self.record("whisper", "x", self.shared, "weird", "a/b")
        self.assertEqual(sttmodels.remove_downloaded("parakeet", self.man, self.models), [])
        self.assertEqual(sttmodels.remove_downloaded("whisper", self.man, self.models), [])
        self.assertTrue(elsewhere.exists() and odd.exists() and self.shared.exists())
        self.assertEqual(sttmodels.entries(manifest=self.man), [])

    def test_folder_in_use_stays_listed_for_next_time(self):
        self.record("whisper", "large-v3-turbo", self.turbo, "hf", TURBO)
        with mock.patch.object(sttmodels.shutil, "rmtree", side_effect=OSError("in use")):
            self.assertEqual(sttmodels.remove_downloaded("whisper", self.man, self.models), [])
        self.assertEqual(len(sttmodels.entries("whisper", self.man)), 1)

    def test_keep(self):
        self.record("whisper", "large-v3-turbo", self.turbo, "hf", TURBO)
        self.record("whisper", "small.en", self.small, "hf", SMALL)
        self.assertEqual(sttmodels.remove_downloaded("whisper", self.man, self.models, keep=(str(self.small),)),
                         [str(self.turbo)])
        self.assertTrue(self.small.exists())


def fake_files():
    return (modeldl.ModelInfo("enc.onnx", "http://x/enc", 6, "0" * 64),
            modeldl.ModelInfo("dec.onnx", "http://x/dec", 4, "0" * 64),
            modeldl.ModelInfo("vocab.txt", "http://x/v", 2, "0" * 64))


class ParakeetDownload(unittest.TestCase):
    def setUp(self):
        root = tmpdir()
        self.d, self.man = root / "models" / parakeet.MODEL_DIR_NAME, root / "speech-models.json"

    def test_records_first_then_downloads_only_missing_files_with_total_progress(self):
        self.d.mkdir(parents=True)
        (self.d / "dec.onnx").write_bytes(b"1234")             # complete from an earlier run
        calls, prog = [], []

        def download(info, dest, progress=None, cancel=None):
            self.assertEqual(len(sttmodels.entries("parakeet", self.man)), 1)     # listed before any byte arrives
            calls.append(info.name)
            progress(info.size // 2, info.size)
            (Path(dest) / info.name).write_bytes(b"x" * info.size)
            progress(info.size, info.size)
        sttmodels.download_parakeet(lambda done, total: prog.append((done, total)), directory=self.d,
                                    manifest=self.man, files=fake_files(), download=download)
        self.assertEqual(calls, ["enc.onnx", "vocab.txt"])
        self.assertEqual(prog, [(3, 8), (6, 8), (7, 8), (8, 8), (8, 8)])
        self.assertTrue(parakeet.files_present(self.d, fake_files()))
        e = sttmodels.entries("parakeet", self.man)[0]
        self.assertEqual((e["kind"], e["path"]), ("local", str(self.d)))

    def test_present_files_download_and_record_nothing(self):
        self.d.mkdir(parents=True)
        for f in fake_files():
            (self.d / f.name).write_bytes(b"x" * f.size)
        download = mock.Mock()
        sttmodels.download_parakeet(directory=self.d, manifest=self.man, files=fake_files(), download=download)
        download.assert_not_called()
        self.assertEqual(sttmodels.entries(manifest=self.man), [])

    def test_failed_or_cancelled_download_raises(self):
        for exc in (modeldl.DownloadError("HTTP 503"), modeldl.DownloadCancelled("cancelled")):
            with self.subTest(exc=type(exc).__name__):
                with self.assertRaises(type(exc)):
                    sttmodels.download_parakeet(directory=self.d, manifest=self.man, files=fake_files(),
                                                download=mock.Mock(side_effect=exc))
                self.assertFalse(parakeet.files_present(self.d, fake_files()))


class FakeProc:
    def __init__(self, polls, code=0, err=b"", stderr=None):
        self.polls, self.returncode, self.killed = list(polls), None, False
        self._code = code
        if stderr is not None and err:
            stderr.write(err)

    def poll(self):
        if self.killed:
            return self.returncode
        if self.polls:
            return self.polls.pop(0)
        self.returncode = self._code
        return self._code

    def kill(self):
        self.killed, self.returncode = True, -9

    def wait(self):
        return self.returncode


class WhisperDownload(unittest.TestCase):
    def setUp(self):
        root = tmpdir()
        self.hub, self.man = root / "hub", root / "speech-models.json"

    def run_dl(self, popen, cancel=None, cached=(False, True)):
        with mock.patch.object(sttmodels, "whisper_cached", side_effect=list(cached)):
            sttmodels.download_whisper("large-v3-turbo", progress=(lambda d, t: self.prog.append((d, t))) if hasattr(self, "prog") else None,
                                       cancel=cancel, manifest=self.man, hub=self.hub, popen=popen, poll_s=0.01)

    def test_already_cached_starts_nothing_and_records_nothing(self):
        popen = mock.Mock()
        self.run_dl(popen, cached=(True,))
        popen.assert_not_called()
        self.assertEqual(sttmodels.entries(manifest=self.man), [])

    def test_downloads_in_a_child_process_and_records_the_repo_folder(self):
        self.prog = []
        seen = {}

        def popen(args, **kw):
            seen["args"] = args
            self.assertEqual(kw["env"]["HF_HUB_DISABLE_PROGRESS_BARS"], "1")
            return FakeProc([None, None])
        self.run_dl(popen)
        self.assertIn(TURBO, seen["args"])
        self.assertIn("model.bin", seen["args"])
        e = sttmodels.entries("whisper", self.man)[0]
        self.assertEqual((e["kind"], e["repo"], e["path"]),
                         ("hf", TURBO, str(self.hub / "models--h2oai--faster-whisper-large-v3-turbo")))
        self.assertEqual(self.prog[-1], (sttmodels.WHISPER_SIZES["large-v3-turbo"],) * 2)

    def test_cancel_kills_the_child(self):
        cancel = threading.Event()
        procs = []

        def popen(args, **kw):
            cancel.set()
            procs.append(FakeProc([None] * 100))
            return procs[0]
        with self.assertRaises(modeldl.DownloadCancelled):
            self.run_dl(popen, cancel=cancel)
        self.assertTrue(procs[0].killed)

    def test_failure_reports_the_error(self):
        def popen(args, stderr=None, **kw):
            return FakeProc([None], code=1, err=b"Traceback\nOSError: HTTP 404 for model.bin\n", stderr=stderr)
        with self.assertRaises(modeldl.DownloadError) as cm:
            self.run_dl(popen)
        self.assertIn("HTTP 404", str(cm.exception))

    def test_unknown_model_name(self):
        with mock.patch.object(sttmodels, "whisper_cached", return_value=False), \
                self.assertRaises(modeldl.DownloadError):
            sttmodels.download_whisper("not-a-model", manifest=self.man, hub=self.hub, popen=mock.Mock())

    def test_faster_whisper_download_on_load_is_recorded(self):
        from localflow.stt import Transcriber
        t = Transcriber({"stt": {"engine": "whisper"}})
        with mock.patch.object(sttmodels, "MANIFEST_PATH", self.man), \
                mock.patch.object(sttmodels, "hub_cache", return_value=self.hub), \
                mock.patch.object(t, "_resolve", return_value=(SMALL, False)):
            t._resolve_staged("small.en")
        self.assertEqual([e["repo"] for e in sttmodels.entries(manifest=self.man)], [SMALL])
        with mock.patch.object(sttmodels, "MANIFEST_PATH", self.man), \
                mock.patch.object(t, "_resolve", return_value=("/some/path", True)):
            t._resolve_staged("large-v3-turbo")                 # already cached: not ours, not listed
        self.assertEqual(len(sttmodels.entries(manifest=self.man)), 1)


class UntrackedWhisper(unittest.TestCase):
    """Whisper models in the Hugging Face cache from before the manifest (LocalFlow 1.6 and older): found by name,
    measured on disk, removed only as models--<org>--<name> folders of known Whisper repos inside the cache."""

    def setUp(self):
        self.hub = tmpdir()
        self.man = tmpdir() / "speech-models.json"

    def repo(self, repo, size=1000, with_model=True) -> Path:
        d = sttmodels.repo_dir(repo, self.hub)
        snap = d / "snapshots" / "abc"
        snap.mkdir(parents=True)
        if with_model:
            (snap / "model.bin").write_bytes(b"x" * size)
        return d

    def test_found_by_name_and_measured(self):
        turbo, small = self.repo(TURBO, 3000), self.repo(SMALL, 500)
        self.repo("Systran/faster-whisper-medium.en")
        found = sttmodels.untracked_whisper(["large-v3-turbo", "small.en", "turbo", "", None, "not-a-model"],
                                            self.man, self.hub)
        self.assertEqual([(e["name"], e["repo"], e["path"], e["size"]) for e in found],
                         [("large-v3-turbo", TURBO, str(turbo), 3000), ("small.en", SMALL, str(small), 500)])

    def test_listed_or_incomplete_models_are_not_untracked(self):
        turbo = self.repo(TURBO)
        self.repo(SMALL, with_model=False)
        sttmodels.record("whisper", "large-v3-turbo", turbo, "hf", TURBO, self.man)
        self.assertEqual(sttmodels.untracked_whisper(["large-v3-turbo", "small.en"], self.man, self.hub), [])

    def test_remove_only_whisper_repo_folders_inside_the_cache(self):
        turbo = self.repo(TURBO)
        llm = self.repo("someone/some-llm")
        outside = tmpdir() / ("models--" + SMALL.replace("/", "--"))
        (outside / "snapshots").mkdir(parents=True)
        found = sttmodels.untracked_whisper(["large-v3-turbo"], self.man, self.hub)
        forged = [{"name": "x", "repo": "someone/some-llm", "path": str(llm)},             # not a Whisper repo
                  {"name": "small.en", "repo": SMALL, "path": str(outside)},               # not in the cache
                  {"name": "small.en", "repo": SMALL, "path": str(turbo)},                 # name doesn't match
                  {"name": "small.en", "repo": SMALL, "path": str(self.hub)}]
        self.assertEqual(sttmodels.remove_untracked_whisper(forged, self.hub), [])
        self.assertTrue(llm.is_dir() and outside.is_dir() and turbo.is_dir())
        self.assertEqual(sttmodels.remove_untracked_whisper(found, self.hub), [str(turbo)])
        self.assertFalse(turbo.exists())
        self.assertTrue(llm.is_dir() and self.hub.is_dir())


class Sizes(unittest.TestCase):
    def test_labels_and_sizes(self):
        self.assertEqual(sttmodels.label("parakeet"), "Parakeet TDT 0.6B v3")
        self.assertEqual(sttmodels.label("whisper", "small.en"), "Whisper small.en")
        self.assertEqual(sttmodels.fmt_size(670_480_039), "670 MB")
        self.assertEqual(sttmodels.fmt_size(1_620_000_000), "1.6 GB")
        self.assertEqual(sttmodels.fmt_size(0), "0 MB")
        with mock.patch.object(parakeet, "missing_bytes", return_value=0):
            self.assertEqual(sttmodels.download_size("parakeet"), 0)
        with mock.patch.object(sttmodels, "whisper_cached", return_value=False):
            self.assertEqual(sttmodels.download_size("whisper", "large-v3-turbo"), 1_620_000_000)
        with mock.patch.object(sttmodels, "whisper_cached", return_value=True):
            self.assertEqual(sttmodels.download_size("whisper", "large-v3-turbo"), 0)


class EngineMigration(unittest.TestCase):
    def write(self, data) -> Path:
        p = tmpdir() / "config.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    def test_fresh_config_is_parakeet(self):
        p = tmpdir() / "config.json"
        cfg = Config(path=p)
        self.assertEqual(cfg.get("stt.engine"), "parakeet")
        on_disk = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["stt"]["engine"], "parakeet")
        self.assertIn("stt_engine_v1", on_disk["migrations"])

    def test_existing_config_without_engine_keeps_whisper(self):
        p = self.write({"stt": {"model": "medium.en", "language": "de"}, "dictionary": {"words": ["Kubernetes"]},
                        "migrations": ["email_style_v1", "casual_format_v1", "casual_format_v2", "model_defaults_v1",
                                       "grammar_v1"]})
        cfg = Config(path=p)
        self.assertEqual(cfg.get("stt.engine"), "whisper")
        self.assertEqual((cfg.get("stt.model"), cfg.get("stt.language")), ("medium.en", "de"))
        on_disk = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["stt"]["engine"], "whisper")
        self.assertEqual(Config(path=p).get("stt.engine"), "whisper")       # stays after the next start

    def test_minimal_old_config_keeps_whisper(self):
        p = self.write({"cleanup": {"enabled": False}})                     # written by setup 1.6 or older without a GPU
        self.assertEqual(Config(path=p).get("stt.engine"), "whisper")

    def test_new_installer_config_is_parakeet(self):
        p = self.write({"cleanup": {"enabled": False}, "stt": {"engine": "parakeet"}})
        cfg = Config(path=p)
        self.assertEqual(cfg.get("stt.engine"), "parakeet")
        self.assertFalse(cfg.get("cleanup.enabled"))

    def test_explicit_choice_is_kept(self):
        for engine, lang in (("parakeet", "ja"), ("whisper", "en")):
            with self.subTest(engine=engine):
                p = self.write({"stt": {"engine": engine, "language": lang}})
                self.assertEqual(Config(path=p).get("stt.engine"), engine)

    def test_unsupported_language_keeps_whisper_as_default(self):
        for lang, want in (("ja", "whisper"), ("zh", "whisper"), ("de", "parakeet"), ("auto", "parakeet"),
                           ("en", "parakeet")):
            with self.subTest(lang=lang):
                data = deep_merge(DEFAULTS, {"stt": {"language": lang}})
                data.pop("migrations", None)
                apply_migrations(data)
                self.assertEqual(data["stt"]["engine"], want)

    def test_initial_engine_rule(self):
        self.assertEqual(initial_engine(None), "parakeet")
        self.assertEqual(initial_engine({}), "whisper")
        self.assertEqual(initial_engine({"stt": {"language": "en"}}), "whisper")
        self.assertEqual(initial_engine({"stt": {"engine": "parakeet"}}), "parakeet")
        self.assertEqual(initial_engine({"migrations": ["stt_engine_v1"]}), "parakeet")
        self.assertEqual(initial_engine({"stt": {"engine": "bogus"}}), "whisper")
        self.assertEqual(initial_engine([1, 2]), "whisper")

    def test_installer_reads_the_engine_without_creating_config(self):
        p = tmpdir() / "config.json"
        self.assertEqual(sttmodels.configured(p)[0], "parakeet")
        self.assertFalse(p.exists())
        p.write_text(json.dumps({"stt": {"model": "small.en"}}), encoding="utf-8")
        engine, st = sttmodels.configured(p)
        self.assertEqual((engine, st["model"]), ("whisper", "small.en"))

    def test_marker_registered(self):
        self.assertIn("stt_engine_v1", config_mod.MIGRATIONS)


class InstallerFetch(unittest.TestCase):
    def test_parakeet_install_downloads_parakeet_only(self):
        with mock.patch.object(sttmodels, "configured", return_value=("parakeet", dict(DEFAULTS["stt"]))), \
                mock.patch.object(parakeet, "files_present", return_value=False), \
                mock.patch.object(sttmodels, "download_parakeet") as dl, \
                mock.patch.object(sttmodels, "whisper_cached") as wc, redirect_stdout(io.StringIO()):
            self.assertEqual(sttmodels.main(["fetch"]), 0)
        dl.assert_called_once()
        wc.assert_not_called()

    def test_whisper_install_without_gpu_wants_small_en(self):
        st = dict(DEFAULTS["stt"], engine="whisper")
        with mock.patch.object(sttmodels, "configured", return_value=("whisper", st)), \
                mock.patch.object(sttmodels, "whisper_cached", return_value=True) as wc, \
                mock.patch.object(sttmodels, "download_parakeet") as dl, redirect_stdout(io.StringIO()):
            self.assertEqual(sttmodels.main(["fetch", "--cpu"]), 0)
        wc.assert_called_once_with("small.en")
        dl.assert_not_called()

    def test_failure_is_exit_code_1(self):
        with mock.patch.object(sttmodels, "configured", return_value=("parakeet", {})), \
                mock.patch.object(parakeet, "files_present", return_value=False), \
                mock.patch.object(sttmodels, "download_parakeet", side_effect=modeldl.DownloadError("offline")), \
                redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(sttmodels.main(["fetch"]), 1)


if __name__ == "__main__":
    unittest.main()
