"""Voz engine dispatch in Transcriber (no Node, no model: the client is faked)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from localflow import stt, voz  # noqa: E402


class FakeClient:
    instances = []
    fail = None

    def __init__(self, ep="auto", on_download=None, **kw):
        self.ep_wanted, self.ep, self.stopped, self.calls = ep, "?", False, []
        FakeClient.instances.append(self)

    def start(self):
        if FakeClient.fail:
            raise FakeClient.fail
        self.ep = "dml"

    def alive(self):
        return not self.stopped

    def stop(self, graceful=True):
        self.stopped = True

    def transcribe(self, audio):
        self.calls.append(len(audio))
        return {"text": " hello   world. ", "ms": 5, "duration": len(audio) / 16000, "ep": self.ep,
                "words": [["hello", 0.1, 0.4], ["world.", 0.5, 0.9], ["again", 2.0, 2.4]]}


def cfg(**st):
    return {"stt": dict({"engine": "voz", "model": "large-v3-turbo", "device": "cuda"}, **st)}


class VozDispatchTest(unittest.TestCase):
    def setUp(self):
        FakeClient.instances.clear()
        FakeClient.fail = None
        p = mock.patch.object(voz, "VozClient", FakeClient)
        p.start()
        self.addCleanup(p.stop)

    def test_engine_of(self):
        self.assertEqual(stt.engine_of({}), "voz")                  # Voz is the default since 1.8
        self.assertEqual(stt.engine_of({"stt": {"engine": "VOZ"}}), "voz")
        self.assertEqual(stt.engine_of({"stt": {"engine": "Whisper"}}), "whisper")
        self.assertEqual(stt.engine_of({"stt": {"engine": "bogus"}}), "voz")

    def test_load_transcribe_unload(self):
        t = stt.Transcriber(cfg())
        t.load()
        self.assertTrue(t.ready)
        self.assertEqual((t.engine, t.device, t.compute), ("voz", "voz-dml", "dml"))
        self.assertIsNotNone(t.model)
        r = t.transcribe(np.zeros(16000, dtype=np.float32), hotwords=["x"], initial_prompt="y")
        self.assertEqual(r.text, "hello world.")
        self.assertEqual(r.dropped, "")
        segs = t.transcribe_segments(np.zeros(48000, dtype=np.float32), offset_s=10.0)
        self.assertEqual(segs, [(10.1, 10.9, "hello world."), (12.0, 12.4, "again")])
        client = t.model
        t.unload()
        self.assertTrue(client.stopped)
        self.assertIsNone(t.model)
        self.assertEqual(t.engine, "whisper")
        with self.assertRaises(stt.ModelUnloaded):
            t.transcribe(np.zeros(16000, dtype=np.float32))

    def test_voz_result_is_stamped_for_the_dictionary_pass(self):
        t = stt.Transcriber(cfg())
        t.load()
        self.assertEqual(t.transcribe(np.zeros(16000, dtype=np.float32)).engine, "voz")

    def test_one_failed_request_shows_the_voz_reason(self):
        # the server is alive, only this request failed: the user sees why, not a generic "Transcription failed"
        t = stt.Transcriber(cfg())
        t.load()
        with mock.patch.object(t.model, "transcribe",
                               side_effect=RuntimeError("Voz transcription failed: bad audio")):
            with self.assertRaises(stt.SpeechUnavailable) as cm:
                t.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertIn("bad audio", str(cm.exception))
        self.assertFalse(t.model.stopped)           # the running server is kept for the next dictation

    def test_reload_keeps_running_client_unless_ep_changes(self):
        c = cfg()
        t = stt.Transcriber(c)
        t.load()
        first = t.model
        t.load()
        self.assertIs(t.model, first)
        c["stt"]["voz_ep"] = "cpu"
        t.load()
        self.assertIsNot(t.model, first)
        self.assertTrue(first.stopped)
        self.assertEqual(t.model.ep_wanted, "cpu")

    def test_strict_failure_raises(self):
        FakeClient.fail = voz.VozUnavailable("no node")
        t = stt.Transcriber(cfg())
        with self.assertRaises(voz.VozUnavailable):
            t.load(strict=True)
        self.assertFalse(t.ready)

    def test_failure_falls_back_to_whisper_on_disk(self):
        FakeClient.fail = voz.VozUnavailable("no node")
        t = stt.Transcriber(cfg())

        def whisper(**kw):
            t.engine, t.model, t.ready = "whisper", mock.Mock(), True
        with mock.patch.object(t, "_load_whisper", side_effect=whisper) as lw:
            t.load()
        self.assertEqual(lw.call_args.kwargs, {"local_only": True, "voz_fallback": True})   # never a download
        self.assertEqual(t.engine, "whisper")
        self.assertIn("no node", t.error)

    def test_failure_without_whisper_stays_on_a_stopped_voz(self):
        FakeClient.fail = voz.VozUnavailable("no node")
        t = stt.Transcriber(cfg())
        with mock.patch.object(t, "_load_whisper", side_effect=FileNotFoundError("not downloaded")):
            t.load()                        # does not raise: boot goes on, dictation reports the Voz error
        self.assertTrue(t.ready)
        self.assertEqual(t.engine, "voz")
        self.assertEqual(t.model.ep, "?")              # never started: the next dictation starts it
        self.assertTrue(t.error.startswith("Voz:"))
        self.assertIn("no node", t.error)

    def test_overrides_stay_whisper(self):
        t = stt.Transcriber(cfg())
        with mock.patch.object(stt, "add_cuda_dll_dirs", side_effect=RuntimeError("whisper path reached")):
            with self.assertRaises(RuntimeError):
                t.load(strict=True, device="cpu", compute="int8", name="small.en")
        self.assertEqual(FakeClient.instances, [])

    def test_empty_text_is_dropped(self):
        t = stt.Transcriber(cfg())
        t.load()
        t.model.transcribe = lambda a: {"text": "  ", "words": []}
        r = t.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertEqual(r.text, "")
        self.assertTrue(r.dropped)


class VozMidSessionFailureTest(unittest.TestCase):
    def setUp(self):
        FakeClient.instances.clear()
        FakeClient.fail = None
        p = mock.patch.object(voz, "VozClient", FakeClient)
        p.start()
        self.addCleanup(p.stop)

    def test_dead_server_switches_to_whisper(self):
        t = stt.Transcriber(cfg())
        t.load()
        client = t.model

        def boom(audio):
            client.stopped = True           # the server died and the restart failed
            raise voz.VozUnavailable("gone")
        client.transcribe = boom
        calls = []

        def fake_load(*a, **kw):
            calls.append(kw)
            t.engine, t.model, t.ready = "whisper", mock.Mock(), True
        with mock.patch.object(t, "_load_whisper", side_effect=fake_load):
            with self.assertRaises(Exception):
                t.transcribe(np.zeros(16000, dtype=np.float32))   # reaches the (fake) Whisper decode
        self.assertEqual(calls, [{"local_only": True, "voz_fallback": True}])
        self.assertIn("gone", t.error)
        self.assertTrue(t.model.transcribe.called)          # the same audio went to Whisper

    def test_whisper_fallback_fails_too_stays_ready(self):
        t = stt.Transcriber(cfg())
        t.load()
        client = t.model

        def boom(audio):
            client.stopped = True
            raise voz.VozUnavailable("gone")
        client.transcribe = boom
        with mock.patch.object(t, "_load_whisper", side_effect=FileNotFoundError("no whisper")):
            with self.assertRaises(stt.SpeechUnavailable) as cm:
                t.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertIn("gone", str(cm.exception))
        self.assertTrue(t.ready)            # the next dictation retries (Voz restart) instead of "not ready"
        self.assertEqual(t.engine, "voz")
        self.assertIn("gone", t.error)

    def test_one_failed_request_keeps_voz(self):
        t = stt.Transcriber(cfg())
        t.load()
        t.model.transcribe = mock.Mock(side_effect=RuntimeError("bad clip"))
        with self.assertRaises(RuntimeError):
            t.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertEqual(t.engine, "voz")


class AppConfigChangeTest(unittest.TestCase):
    """stt.engine changes reach _apply_config and reload the model (no NameError swallowed by its except)."""

    def _run(self, old, new):
        from localflow import app as app_mod
        fake = mock.MagicMock()
        fake.game_active = False
        fake.cfg.get.side_effect = lambda k, d=None: d
        fake._cpu_fallback.return_value = False
        fake._ready_status.return_value = ("Ready", "ready")
        captured = []
        fake._apply_config.side_effect = captured.append

        class SyncThread:
            def __init__(self, target, args=(), **kw):
                self.target, self.args = target, args

            def start(self):
                self.target(*self.args)
        with mock.patch.object(app_mod.threading, "Thread", SyncThread):
            app_mod.LocalFlowApp._on_config_change(fake, old, new)
        ch = captured[0]
        with mock.patch.object(app_mod, "log") as lg:
            app_mod.LocalFlowApp._apply_config(fake, ch)
        self.assertFalse(lg.exception.called, lg.exception.call_args)
        return fake

    def test_engine_change_reloads(self):
        fake = self._run({"stt": {"engine": "whisper"}}, {"stt": {"engine": "voz"}})
        self.assertTrue(fake._reload_stt.called)
        self.assertTrue(fake._reload_stt.call_args.args[0].engine_changed)

    def test_missing_engine_equals_voz(self):
        fake = self._run({"stt": {}}, {"stt": {"engine": "voz"}})
        self.assertFalse(fake._reload_stt.called)

    def test_unrelated_change_no_error(self):
        fake = self._run({"ui": {"sound_volume": 0.2}}, {"ui": {"sound_volume": 0.3}})
        self.assertFalse(fake._reload_stt.called)


class WordsToSegmentsTest(unittest.TestCase):
    def test_split_on_gap_and_length(self):
        w = [["a", 0.0, 0.2], ["b", 0.3, 0.5], ["c", 2.0, 2.2]]
        self.assertEqual(voz.words_to_segments(w), [(0.0, 0.5, "a b"), (2.0, 2.2, "c")])
        long = [[f"w{i}", i * 0.5, i * 0.5 + 0.4] for i in range(40)]
        segs = voz.words_to_segments(long, max_s=15.0)
        self.assertGreater(len(segs), 1)
        self.assertTrue(all(e - s <= 15.0 for s, e, _ in segs))

    def test_bad_entries_skipped(self):
        self.assertEqual(voz.words_to_segments([["", 0, 1], ["x"], None, ["ok", 1, 2]]), [(1.0, 2.0, "ok")])


if __name__ == "__main__":
    unittest.main()
