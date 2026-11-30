"""Parakeet engine (ONNX Runtime through onnx-asr) inside Transcriber, with fake sessions: no model files, no GPU,
no network. Speech windows, joined text, timestamped segments, CPU fallback, game-mode unload / reload, streaming."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localflow import modeldl, parakeet, stt  # noqa: E402
from localflow.stt import ModelUnloaded, Transcriber  # noqa: E402

SR = parakeet.SAMPLE_RATE


class FakeAsr:
    """Stands in for onnx-asr's model: recognize() / with_timestamps().recognize() on 16 kHz float32."""

    def __init__(self, providers, texts=None, running=None):
        self.providers = providers
        self.calls = []
        self.texts = list(texts or [])
        self.timestamped = []
        self.asr = SimpleNamespace(_encoder=SimpleNamespace(get_providers=lambda: running or [
            p[0] if isinstance(p, tuple) else p for p in providers]))

    def recognize(self, audio, sample_rate=16000):
        assert audio.dtype == np.float32 and sample_rate == SR
        self.calls.append(len(audio))
        return self.texts.pop(0) if self.texts else f"piece {len(self.calls)}"

    def with_timestamps(self):
        outer = self

        class TS:
            def recognize(self, audio, sample_rate=16000):
                outer.calls.append(len(audio))
                return outer.timestamped.pop(0)
        return TS()


class Loader:
    """Fake parakeet loader: records every call; ``fail_on`` = providers that raise."""

    def __init__(self, fail_on=(), texts=None, running=None):
        self.calls = []
        self.models = []
        self.fail_on = set(fail_on)
        self.texts = texts
        self.running = running

    def __call__(self, directory, providers, sess_options, quantization):
        first = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        self.calls.append((Path(directory), first, quantization))
        if first in self.fail_on:
            raise RuntimeError(f"{first} failed")
        m = FakeAsr(providers, self.texts, self.running)
        self.models.append(m)
        return m


def parakeet_cfg(**stt_over):
    st = {"engine": "parakeet", "device": "cuda", "language": "en", "model": "large-v3-turbo"}
    st.update(stt_over)
    return {"stt": st, "dictionary": {"words": [], "replacements": {}}}


class Base(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(parakeet, "files_present", return_value=True))
        self.enterContext(mock.patch.object(stt, "_cuda_device_count", return_value=1))
        self.whisper = self.enterContext(mock.patch("faster_whisper.WhisperModel"))
        self.loader = Loader()

    def make(self, cfg=None, loader=None):
        t = Transcriber(cfg or parakeet_cfg())
        t.parakeet_loader = loader or self.loader
        return t


class Windows(unittest.TestCase):
    def test_windows_join_regions_and_cut_between_them(self):
        regions = [(0, 11 * SR), (12 * SR, 23 * SR), (28 * SR, 37 * SR)]
        self.assertEqual(list(parakeet.speech_windows(regions)), [(0, 23 * SR), (28 * SR, 37 * SR)])
        self.assertEqual(list(parakeet.speech_windows([])), [])
        one = [(5, 7 * SR)]
        self.assertEqual(list(parakeet.speech_windows(one)), one)

    def test_every_window_fits_the_model(self):
        regions = [(i * 6 * SR, i * 6 * SR + 5 * SR) for i in range(20)]       # 2 minutes of 5 s phrases
        wins = list(parakeet.speech_windows(regions))
        self.assertTrue(all(b - a <= parakeet.MAX_SAMPLES for a, b in wins))
        self.assertEqual(wins[0][0], 0)
        self.assertEqual(wins[-1][1], regions[-1][1])

    def test_short_audio_has_no_regions(self):
        self.assertEqual(parakeet.speech_regions(np.zeros(800, np.float32)), [])

    def test_sentence_segments_from_token_times(self):
        tokens = [" Hello", " there", ".", " How", " are", " you", "?"]
        times = [0.08, 0.4, 0.72, 1.6, 1.84, 2.0, 2.24]
        self.assertEqual(parakeet.sentence_segments(tokens, times, 3.0),
                         [(0.08, 1.6, "Hello there."), (1.6, 3.0, "How are you?")])
        self.assertEqual(parakeet.sentence_segments([], [], 1.0), [])
        self.assertEqual(parakeet.sentence_segments([" a"], [], 1.0), [])        # no timestamps: caller falls back

    def test_languages(self):
        self.assertEqual(len(parakeet.LANGUAGES), 25)
        for code in ("en", "de", "fr", "uk", "auto", "", "pt-BR", "EN"):
            self.assertTrue(parakeet.supports_language(code), code)
        for code in ("ja", "zh", "ko", "hi", "ar", "tr"):
            self.assertFalse(parakeet.supports_language(code), code)

    def test_pinned_files(self):
        names = [f.name for f in parakeet.FILES]
        self.assertEqual(names, ["encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt", "config.json"])
        for f in parakeet.FILES + parakeet.FILES_FP32:
            self.assertIn(f"/resolve/{parakeet.REVISION}/", f.url)
            self.assertRegex(f.sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(parakeet.DOWNLOAD_SIZE, 652183999 + 18202004 + 93939 + 97)

    def test_files_present_checks_sizes(self):
        d = Path(tempfile.mkdtemp())
        files = (modeldl.ModelInfo("a.bin", "http://x/a", 3, "0" * 64), modeldl.ModelInfo("b.txt", "http://x/b", 2, "0" * 64))
        self.assertFalse(parakeet.files_present(d, files))
        (d / "a.bin").write_bytes(b"abc")
        (d / "b.txt").write_bytes(b"x")
        self.assertFalse(parakeet.files_present(d, files))
        self.assertEqual(parakeet.missing_bytes(d, files), 2)
        (d / "b.txt").write_bytes(b"xy")
        self.assertTrue(parakeet.files_present(d, files))
        self.assertEqual(parakeet.missing_bytes(d, files), 0)


class Loading(Base):
    def test_loads_on_cuda_with_int8_files(self):
        t = self.make()
        t.load(strict=True)
        self.assertEqual((t.engine, t.model_name, t.device, t.compute), ("parakeet", parakeet.PARAKEET_MODEL, "cuda", "int8"))
        self.assertEqual(t.display_name, parakeet.PARAKEET_LABEL)
        self.assertTrue(t.ready)
        self.assertEqual(self.loader.calls, [(parakeet.model_dir(), "CUDAExecutionProvider", "int8")])
        self.assertEqual(self.loader.models[0].calls, [SR])                  # 1 s warm-up
        self.whisper.assert_not_called()

    def test_gpu_failure_falls_back_to_cpu_never_to_whisper(self):
        loader = Loader(fail_on={"CUDAExecutionProvider"})
        t = self.make(loader=loader)
        with mock.patch("localflow.sttmodels.download_whisper") as dl:
            t.load()
        self.assertEqual((t.engine, t.device), ("parakeet", "cpu"))
        self.assertIn("CUDAExecutionProvider failed", t.error)
        self.assertEqual([c[1] for c in loader.calls], ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.whisper.assert_not_called()
        dl.assert_not_called()

    def test_strict_raises_on_gpu_failure(self):
        t = self.make(loader=Loader(fail_on={"CUDAExecutionProvider"}))
        with self.assertRaises(RuntimeError):
            t.load(strict=True)
        self.assertFalse(t.ready)
        self.whisper.assert_not_called()

    def test_cpu_failure_too_raises_and_starts_nothing_else(self):
        t = self.make(loader=Loader(fail_on={"CUDAExecutionProvider", "CPUExecutionProvider"}))
        with mock.patch("localflow.sttmodels.download_whisper") as dl, self.assertRaises(RuntimeError):
            t.load()
        self.assertFalse(t.ready)
        self.assertIsNone(t.model)
        self.whisper.assert_not_called()
        dl.assert_not_called()

    def test_no_cuda_device_goes_straight_to_cpu(self):
        with mock.patch.object(stt, "_cuda_device_count", return_value=0):
            t = self.make()
            t.load()
            self.assertEqual(t.device, "cpu")
            self.assertEqual([c[1] for c in self.loader.calls], ["CPUExecutionProvider"])
            with self.assertRaises(RuntimeError):
                self.make().load(strict=True)

    def test_device_cpu_in_config_or_override(self):
        t = self.make(parakeet_cfg(device="cpu"))
        t.load()
        self.assertEqual(t.device, "cpu")
        t2 = self.make()
        t2.load(strict=True, device="cpu", cpu_threads=4, engine="parakeet")
        self.assertEqual(t2.device, "cpu")

    def test_onnxruntime_silently_on_cpu_is_reported_as_cpu(self):
        t = self.make(loader=Loader(running=["CPUExecutionProvider"]))
        t.load(strict=True)
        self.assertEqual(t.device, "cpu")

    def test_engine_override_beats_config(self):
        t = Transcriber({"stt": {"engine": "whisper", "language": "en"}})
        t.parakeet_loader = self.loader
        t.load(engine="parakeet")
        self.assertEqual(t.engine, "parakeet")
        self.assertEqual(stt.configured_engine({"stt": {}}), "whisper")
        self.assertEqual(stt.configured_engine({"stt": {"engine": "nonsense"}}), "whisper")
        self.assertEqual(stt.configured_engine({"stt": {"engine": "Parakeet"}}), "parakeet")


class FirstStartDownload(Base):
    def setUp(self):
        super().setUp()
        parakeet.files_present.return_value = False

    def test_missing_files_are_downloaded_with_progress(self):
        stages = []
        t = self.make()
        t.on_stage = stages.append

        def fake(progress, cancel):
            self.assertIs(cancel, t.cancel)
            progress(0, 670_000_000)
            progress(335_000_000, 670_000_000)
            progress(670_000_000, 670_000_000)
        with mock.patch("localflow.sttmodels.download_parakeet", side_effect=fake) as dl:
            t.load()
        dl.assert_called_once()
        self.assertEqual(stages[0], "Downloading speech model (first start only)...")
        self.assertIn("Downloading speech model (first start only)... 50% (335 MB / 670 MB)", stages)
        self.assertEqual(stages[-1], "Loading speech model...")
        self.assertTrue(t.ready)

    def test_failed_download_raises_and_never_falls_back_to_whisper(self):
        t = self.make()
        with mock.patch("localflow.sttmodels.download_parakeet", side_effect=modeldl.DownloadError("HTTP 503")), \
                mock.patch("localflow.sttmodels.download_whisper") as dl, self.assertRaises(modeldl.DownloadError):
            t.load()
        self.assertFalse(t.ready)
        self.whisper.assert_not_called()
        dl.assert_not_called()
        self.assertEqual(self.loader.calls, [])


class Decoding(Base):
    def setUp(self):
        super().setUp()
        self.t = self.make()
        self.t.load(strict=True)
        self.model = self.loader.models[0]
        self.model.calls.clear()

    def test_silence_sends_nothing_to_the_model(self):
        with mock.patch.object(parakeet, "speech_regions", return_value=[]):
            r = self.t.transcribe(np.zeros(SR, np.float32), hotwords=["LocalFlow"], initial_prompt="hint")
        self.assertEqual((r.text, r.dropped, r.speech_s), ("", "no speech (VAD)", 0))
        self.assertEqual(self.model.calls, [])

    def test_long_audio_is_split_into_windows_and_joined(self):
        self.model.texts = ["One.", "Two."]
        regions = [(0, 11 * SR), (12 * SR, 23 * SR), (28 * SR, 37 * SR)]
        with mock.patch.object(parakeet, "speech_regions", return_value=regions):
            r = self.t.transcribe(np.ones(37 * SR, np.float32), ["ignored"], "ignored")
        self.assertEqual((r.text, r.duration_s, r.speech_s), ("One. Two.", 37, 31))
        self.assertEqual(self.model.calls, [23 * SR, 9 * SR])
        self.assertEqual(r.dropped, "")

    def test_empty_model_output_is_dropped(self):
        self.model.texts = [""]
        with mock.patch.object(parakeet, "speech_regions", return_value=[(0, SR)]):
            r = self.t.transcribe(np.ones(SR, np.float32))
        self.assertEqual((r.text, r.dropped), ("", "empty"))

    def test_whisper_guards_do_not_apply(self):
        self.model.texts = ["Thank you."]                # a Whisper "hallucination" phrase is real speech here
        with mock.patch.object(parakeet, "speech_regions", return_value=[(0, SR)]):
            r = self.t.transcribe(np.ones(SR, np.float32))
        self.assertEqual(r.text, "Thank you.")

    def test_segments_use_token_times_plus_window_and_chunk_offsets(self):
        self.model.timestamped = [
            SimpleNamespace(text="Bonjour. Hello.", tokens=[" Bonjour", ".", " Hello", "."], timestamps=[0.0, 0.4, 0.5, 0.9]),
            SimpleNamespace(text="Yes.", tokens=[], timestamps=[]),
        ]
        with mock.patch.object(parakeet, "speech_regions", return_value=[(SR, 2 * SR), (30 * SR, 31 * SR)]):
            segs = self.t.transcribe_segments(np.ones(31 * SR, np.float32), offset_s=10, language="de")
        self.assertEqual(segs, [(11.0, 11.5, "Bonjour."), (11.5, 12.0, "Hello."), (40.0, 41.0, "Yes.")])

    def test_segments_of_tiny_chunks_are_empty(self):
        self.assertEqual(self.t.transcribe_segments(np.ones(800, np.float32)), [])


class GameModeAndSwap(Base):
    def test_unload_frees_sessions_and_reload_works(self):
        t = self.make()
        t.load(strict=True)
        eng = t.model
        t.unload()
        self.assertIsNone(eng.model)                    # both ONNX sessions dropped
        self.assertEqual((t.engine, t.ready, t.device), ("", False, "unloaded"))
        with self.assertRaises(ModelUnloaded):
            t.transcribe(np.zeros(SR, np.float32))
        with self.assertRaises(ModelUnloaded):
            t.transcribe_segments(np.zeros(SR, np.float32))
        t.load(strict=True, device="cpu", cpu_threads=4, engine="parakeet")      # game mode "dictation on CPU"
        self.assertEqual((t.engine, t.device), ("parakeet", "cpu"))
        t.unload()
        t.load(strict=True)                                                    # game closed: back on the GPU
        self.assertEqual((t.engine, t.device), ("parakeet", "cuda"))

    def test_whisper_keeps_serving_until_parakeet_loaded_and_is_then_released(self):
        t = self.make()
        old = SimpleNamespace(model=mock.Mock())
        t._install(old, "cuda", "float16", "large-v3-turbo", "whisper")
        t.ready = True
        seen = []

        def slow_loader(*a):
            seen.append((t.model is old, t.ready))         # the old model still answers while the new one loads
            return self.loader(*a)
        t.parakeet_loader = slow_loader
        t.load(engine="parakeet")
        self.assertEqual(seen, [(True, True)])
        self.assertEqual(t.engine, "parakeet")
        old.model.unload_model.assert_called_once()

    def test_failed_parakeet_load_keeps_the_whisper_model(self):
        t = self.make()
        old = SimpleNamespace(model=mock.Mock())
        t._install(old, "cuda", "float16", "large-v3-turbo", "whisper")
        t.ready = True
        t.parakeet_loader = Loader(fail_on={"CUDAExecutionProvider", "CPUExecutionProvider"})
        with self.assertRaises(RuntimeError):
            t.load(engine="parakeet")
        self.assertIs(t.model, old)
        self.assertEqual((t.engine, t.ready, t.model_name), ("whisper", True, "large-v3-turbo"))
        old.model.unload_model.assert_not_called()

    def test_loaded_matches(self):
        t = self.make()
        self.assertFalse(t.loaded_matches(parakeet_cfg()))
        t.load(strict=True)
        self.assertTrue(t.loaded_matches(parakeet_cfg()))
        self.assertTrue(t.loaded_matches(parakeet_cfg(model="small.en")))         # Parakeet has no Whisper model
        self.assertFalse(t.loaded_matches({"stt": {"engine": "whisper", "model": "large-v3-turbo"}}))


class StreamingOnParakeet(Base):
    def test_stream_pieces_use_parakeet_and_the_sounds_like_step(self):
        from localflow import styles
        from localflow.config import Config
        from localflow.streaming import StreamSession
        cfg = Config(path=Path(tempfile.mkdtemp()) / "cfg.json")
        cfg.set("dictionary", {"words": ["Jacob"], "replacements": {"kubernetes": "Kubernetes"}}, save=False)
        t = Transcriber(cfg)
        t.parakeet_loader = Loader(texts=["warm", "I asked jay cub about kubernetes.", "Second part."])
        t.load()
        self.assertEqual(t.engine, "parakeet")
        cleaner = SimpleNamespace(calls=[], clean=lambda raw, *a, **k: (cleaner.calls.append(raw) or raw,
                                                                          {"llm": False, "ms": 0, "reason": ""}))
        sess = StreamSession(cfg, t, cleaner, styles.StyleContext(style="neutral"), SR)
        audio = (np.random.default_rng(3).standard_normal(SR * 3) * 0.1).astype(np.float32)
        with mock.patch.object(parakeet, "speech_regions", return_value=[(0, len(audio))]):
            sess._transcribe_piece("seg", 0, len(audio), audio=audio)
            sess._transcribe_piece("tail", 0, len(audio), audio=audio)
        self.assertEqual(sess._texts, ["I asked Jacob about Kubernetes.", "Second part."])
        model = t.parakeet_loader.models[0]
        self.assertEqual(model.calls[1:], [len(audio), len(audio)])     # no prompt / hotwords reach the model
        sess.cancel()

    def test_pipeline_runs_the_step_only_on_parakeet(self):
        from localflow.config import Config
        from localflow.pipeline import Pipeline
        cfg = Config(path=Path(tempfile.mkdtemp()) / "cfg.json")
        cfg.set("dictionary", {"words": ["Jacob"], "replacements": {}}, save=False)
        cfg.set("cleanup.min_words", 0, save=False)
        audio = (np.random.default_rng(5).standard_normal(SR * 2) * 0.05).astype(np.float32)
        for engine, want in (("parakeet", "please ask Jacob today"), ("whisper", "please ask jay cub today")):
            with self.subTest(engine=engine):
                fake = SimpleNamespace(engine=engine, transcribe=lambda a, hotwords=None, initial_prompt=None:
                                       SimpleNamespace(text="please ask jay cub today", ms=5, dropped=""))
                seen = []
                cleaner = SimpleNamespace(clean=lambda raw, style, words, **k: (seen.append(raw) or raw,
                                                                                 {"llm": False, "ms": 0, "reason": ""}))
                r = Pipeline(cfg, fake, cleaner, None, lambda *a, **k: {}).process(audio, insert=False)
                self.assertEqual(seen, [want])
                self.assertEqual(r["raw"], "please ask jay cub today")    # history keeps what was heard


class EngineObject(unittest.TestCase):
    def test_close_and_unloaded_errors(self):
        loader = Loader(texts=["hi"])
        eng = parakeet.ParakeetEngine(Path("x"), device="cpu", cpu_threads=2, loader=loader).load()
        self.assertEqual(loader.calls, [(Path("x"), "CPUExecutionProvider", "int8")])
        self.assertEqual(eng.transcribe(np.zeros(10, np.float64)), "hi")         # converted to float32
        eng.close()
        with self.assertRaises(RuntimeError):
            eng.transcribe(np.zeros(10, np.float32))
        with self.assertRaises(RuntimeError):
            eng.transcribe_timestamped(np.zeros(10, np.float32))

    def test_cuda_providers_come_first_with_cpu_behind(self):
        seen = []

        def loader(d, providers, so, q):
            seen.append(providers)
            return FakeAsr(providers)
        parakeet.ParakeetEngine(device="cuda", loader=loader).load()
        self.assertEqual(seen[0][0][0], "CUDAExecutionProvider")
        self.assertEqual(seen[0][-1], "CPUExecutionProvider")


class LockedWhileTranscribing(Base):
    def test_unload_waits_for_a_running_transcription(self):
        t = self.make()
        t.load(strict=True)
        started, release = threading.Event(), threading.Event()
        model = t.model.model
        orig = model.recognize

        def slow(audio, sample_rate=16000):
            started.set()
            release.wait(5)
            return orig(audio, sample_rate)
        model.recognize = slow
        out = {}
        with mock.patch.object(parakeet, "speech_regions", return_value=[(0, SR)]):
            th = threading.Thread(target=lambda: out.setdefault("r", t.transcribe(np.ones(SR, np.float32))))
            th.start()
            started.wait(5)
            un = threading.Thread(target=t.unload)
            un.start()
            un.join(0.2)
            self.assertTrue(un.is_alive())             # waits for the running transcription
            release.set()
            th.join(5)
            un.join(5)
        self.assertTrue(out["r"].text)
        self.assertIsNone(t.model)


if __name__ == "__main__":
    unittest.main()
