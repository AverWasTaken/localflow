"""Offline wiring test for LocalFlowApp: the style/window is captured when recording STARTS, shown on the overlay,
and handed to the pipeline job. Everything hardware-ish is faked (no microphone, no hook, no real window, no GPU).
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from localflow import app as app_mod  # noqa: E402
from localflow.config import Config  # noqa: E402
from localflow.history import History  # noqa: E402

SR = 16000


class FakeOverlay:
    def __init__(self):
        self.calls = []

    def set_state(self, state, text=""):
        self.calls.append((state, text))

    def show_answer(self, question, answer, duration_ms, label="Answer"):
        self.calls.append(("answer", answer))
        self.answers = getattr(self, "answers", []) + [(question, answer, duration_ms)]
        self.labels = getattr(self, "labels", []) + [label]     # the pill's text above the card

    def push_level(self, lvl):
        pass


class FakeAudio:
    sample_rate = SR
    device_name = "fake"
    max_samples_hit = False

    def __init__(self, cfg, on_level=None):
        self.rec = None

    def begin(self):
        self.rec = [np.zeros(1600, np.float32)]

    def pull_chunks(self, since):
        return (None, since) if self.rec is None else (self.rec[since:], len(self.rec))

    def end(self):
        self.rec = None
        return (np.random.default_rng(1).standard_normal(SR * 2) * 0.05).astype(np.float32)

    def cancel(self):
        self.rec = None

    def start(self):
        return True

    def stop(self):
        pass


class FakeSTT:
    ready = True
    device = "cuda"

    def __init__(self, cfg):
        pass


class FakeCleaner:
    def __init__(self, cfg):
        pass

    def _request_overrides(self):
        return {}


class FakeHotkey:
    def __init__(self, *a, **k):
        self.idled = 0
        self.kw = k                 # the callbacks the app wired (on_start, on_stop, ...)

    def set_enabled(self, *a):
        pass

    def force_idle(self):
        self.idled += 1


class FakeService:
    """Stands in for jobs.TranscriptService (no database, no recorder, no job thread)."""
    instances = []

    def __init__(self, cfg, stt, cleaner, gate, is_paused=None, **kw):
        self.cfg, self.stt, self.gate, self.is_paused, self.kw = cfg, stt, gate, is_paused, kw
        self.recorder = SimpleNamespace(recording=False)
        self.rows = {}
        self.shut = False
        FakeService.instances.append(self)

    def get(self, tid):
        return self.rows.get(tid)

    def shutdown(self):
        self.shut = True


class FakeMuter:
    """Stands in for outmute.OutputMuter: never touches real speakers."""

    def __init__(self, backend=None, **kw):
        self.backend, self.kw, self.calls = backend, kw, []

    def arm(self, rid):
        self.calls.append(("arm", rid))

    def engage(self, rid, delay=0.0):
        self.calls.append(("engage", rid, delay))

    def release(self, wait=0.15):
        self.calls.append(("release",))
        return True

    def recover(self):
        self.calls.append(("recover",))

    def shutdown(self, wait=1.0):
        self.calls.append(("shutdown",))


class AppWiring(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self._saved = {k: getattr(app_mod, k) for k in ("Config", "History", "Overlay", "AudioInput", "Transcriber",
                                                         "Cleaner", "HotkeyManager", "sounds", "TranscriptService",
                                                         "OutputMuter")}
        app_mod.TranscriptService = FakeService
        app_mod.OutputMuter = FakeMuter                 # never mute real speakers from a test
        app_mod.sounds = SimpleNamespace(play=lambda *a, **k: None, ensure_sounds=lambda *a, **k: None)   # silence!
        app_mod.Config = lambda: Config(path=d / "cfg.json")
        app_mod.History = lambda max_entries=5000, **kw: History(path=d / "h.db", max_entries=max_entries, **kw)
        app_mod.Overlay = FakeOverlay
        app_mod.AudioInput = FakeAudio
        app_mod.Transcriber = FakeSTT
        app_mod.Cleaner = FakeCleaner
        app_mod.HotkeyManager = FakeHotkey
        self._fg = app_mod.winutil.foreground_info
        self._warm = app_mod.fieldprobe.warm
        self.warm_calls = []
        app_mod.fieldprobe.warm = lambda: self.warm_calls.append(1)     # no real UIA thread from tests
        self.app = app_mod.LocalFlowApp(None)
        # the configured cleanup model counts as present: with an empty models/ folder (fresh clone, CI) the real
        # check would start the 1.8 GB download from a unit test (tests/test_unit_modeldl.py covers that path)
        self.app._ensure_cleanup_model = lambda: False

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(app_mod, k, v)
        app_mod.winutil.foreground_info = self._fg
        app_mod.fieldprobe.warm = self._warm
        if self.app._session is not None:
            self.app._session.cancel()

    def test_context_captured_at_start_not_release(self):
        fg = {"w": ("discord.exe", "#general - Discord")}
        app_mod.winutil.foreground_info = lambda: fg["w"]
        self.app._do_start()
        self.assertEqual(self.app._style.style, "casual")
        self.assertIsNotNone(self.app._session)                       # streaming session started
        time.sleep(0.3)
        self.assertIn(("recording", "casual · Discord"), self.app.overlay.calls)
        fg["w"] = ("outlook.exe", "Inbox - Outlook")                  # user alt-tabs while talking
        time.sleep(0.2)
        self.app._do_stop()
        kind, rid, audio, ctx, sty, session, t_rel = self.app._jobs.get_nowait()
        self.assertEqual(kind, "dictate")
        self.assertEqual(ctx, ("discord.exe", "#general - Discord"))   # still the window dictated INTO
        self.assertEqual(sty.style, "casual")
        self.assertIsNotNone(session)
        session.cancel()
        self.assertEqual(self.app._session, None)

    def test_auto_style_off_hides_label_and_is_neutral(self):
        self.app.cfg.set("auto_style", False, save=False)
        app_mod.winutil.foreground_info = lambda: ("discord.exe", "x")
        self.app._do_start()
        self.assertEqual(self.app._style.style, "neutral")
        time.sleep(0.3)
        self.assertIn(("recording", ""), self.app.overlay.calls)
        self.app._do_cancel("esc")

    def test_cancel_and_short_press_drop_the_session(self):
        app_mod.winutil.foreground_info = lambda: ("code.exe", "x.py - Visual Studio Code")
        self.app._do_start()
        sess = self.app._session
        self.assertEqual(self.app._style.style, "code")
        self.app._do_cancel("shortcut")
        self.assertIsNone(self.app._session)
        self.assertTrue(sess._closed.is_set())
        self.app._do_start()                                           # released after < 0.3 s
        sess = self.app._session
        self.app._do_stop()
        self.assertIsNone(self.app._session)
        self.assertTrue(sess._closed.is_set())
        self.assertTrue(self.app._jobs.empty())

    def test_streaming_disabled_in_config(self):
        self.app.cfg.set("streaming.enabled", False, save=False)
        app_mod.winutil.foreground_info = lambda: ("notepad.exe", "x")
        self.app._do_start()
        self.assertIsNone(self.app._session)
        self.app._do_cancel("esc")

    def test_last_ctx_for_settings_window(self):
        app_mod.winutil.foreground_info = lambda: ("cursor.exe", "main.py")
        self.app._do_start()
        self.assertEqual(self.app._ctx, ("cursor.exe", "main.py"))
        self.app._do_cancel("esc")


class UpdateInstallGuard(unittest.TestCase):
    """installing_update (set by update_ui just before setup starts) vs. a dictation / meeting starting."""
    setUp = AppWiring.setUp
    tearDown = AppWiring.tearDown

    def test_flag_stops_new_dictation_and_frees_gate(self):
        app_mod.winutil.foreground_info = lambda: ("notepad.exe", "x")
        self.app.installing_update = True
        self.app._do_start()
        self.assertFalse(self.app._recording)
        self.assertIsNone(self.app._session)
        self.assertFalse(self.app.gate.busy())          # _fg_begin undone
        self.assertEqual(self.app.hotkey.idled, 1)
        self.assertEqual(self.app.update_blocker(), "")
        self.app.installing_update = False              # setup failed to start: dictation works again
        self.app._do_start()
        self.assertTrue(self.app._recording)
        self.assertEqual(self.app.update_blocker(), "the current dictation")
        self.app._do_cancel("esc")

    def test_dictation_counts_as_busy_before_the_flag_check(self):
        # the update side sets the flag and then calls update_blocker(); a dictation that got past the flag
        # check must already be visible there (gate busy from _fg_begin)
        seen = []
        real = self.app._game_blocks

        def probe():
            seen.append(self.app.update_blocker())
            return real()
        self.app._game_blocks = probe                   # runs right after the flag check
        app_mod.winutil.foreground_info = lambda: ("notepad.exe", "x")
        self.app._do_start()
        self.assertEqual(seen, ["the current dictation"])
        self.app._do_cancel("esc")

    def test_meeting_start_in_flight_blocks_install_and_flag_blocks_meeting(self):
        import threading
        svc = self.app.transcripts
        entered, release = threading.Event(), threading.Event()

        def start():
            entered.set()
            release.wait(5)
            svc.recorder.recording = True
            return {"dir": "x"}
        svc.start_meeting = start
        t = threading.Thread(target=self.app.start_meeting)
        t.start()
        self.assertTrue(entered.wait(5))
        self.assertEqual(self.app.update_blocker(), "the meeting recording")    # streams still opening
        release.set()
        t.join(5)
        self.assertEqual(self.app._meeting_starting, 0)
        self.assertEqual(self.app.update_blocker(), "the meeting recording")    # now recording
        svc.recorder.recording = False
        self.assertEqual(self.app.update_blocker(), "")
        self.app.installing_update = True
        svc.start_meeting = lambda: self.fail("meeting started while installing")
        self.assertFalse(self.app.start_meeting())
        self.assertEqual(self.app._meeting_starting, 0)

    def test_blocker_sees_meeting_that_finishes_starting_mid_check(self):
        # the meeting thread sets recording=True and then drops the counter between update_blocker()'s two reads
        app = self.app

        class Rec:
            reads = 0

            @property
            def recording(self):
                Rec.reads += 1
                if Rec.reads == 1:                      # first read: streams still opening...
                    app._meeting_starting = 0           # ...then the start finishes (counter after recording)
                    return False
                return True
        self.app.transcripts.recorder = Rec()
        self.app._meeting_starting = 1
        self.assertEqual(self.app.update_blocker(), "the meeting recording")


class TranscriptsWiring(unittest.TestCase):
    setUp = AppWiring.setUp
    tearDown = AppWiring.tearDown

    def test_service_built_with_gate_and_signals(self):
        svc = self.app.transcripts
        self.assertIsInstance(svc, FakeService)
        self.assertIs(svc.gate, self.app.gate)
        for k in ("on_progress", "on_done", "on_meeting", "on_levels", "request_extra_fn"):
            self.assertIn(k, svc.kw)

    def test_is_paused_game_not_ready_cpu_fallback(self):
        paused = self.app.transcripts.is_paused
        stt = self.app.stt
        stt.ready, stt.device = True, "cuda"
        self.assertFalse(paused())
        self.app.game_active = True
        self.assertTrue(paused())
        self.app.game_active = False
        stt.ready = False
        self.assertTrue(paused())
        stt.ready, stt.device = True, "cpu"                               # CPU fallback of a cuda config
        self.assertTrue(paused())
        stt.device = "unloaded"
        self.assertTrue(paused())
        self.app.cfg.set("stt.device", "cpu", save=False)                 # CPU chosen on purpose: allowed
        stt.device = "cpu"
        self.assertFalse(paused())

    def test_done_and_failed_toasts(self):
        self.app.transcripts.rows[7] = {"title": "Standup", "error": ""}
        self.app._on_tr_done(7, "done")
        self.assertEqual(self.app.overlay.calls[-1], ("info", "Transcript ready: Standup"))
        self.app.transcripts.rows[8] = {"title": "Talk", "error": "AI cleanup unavailable for part of this transcript"}
        self.app._on_tr_done(8, "done")
        self.assertEqual(self.app.overlay.calls[-1], ("info", "Transcript ready: Talk (basic cleanup)"))
        self.app._on_tr_done(7, "failed")
        self.assertEqual(self.app.overlay.calls[-1], ("error", "Transcript failed: Standup"))
        n = len(self.app.overlay.calls)
        self.app._on_tr_done(7, "cancelled")                              # no toast for cancel / interrupt
        self.assertEqual(len(self.app.overlay.calls), n)

    def test_toast_waits_for_dictation_and_skips_game(self):
        timers = []
        saved = app_mod.QTimer
        app_mod.QTimer = SimpleNamespace(singleShot=lambda ms, fn: timers.append(fn))
        try:
            self.app.gate.begin()
            self.app._notify("info", "Transcript ready: A")
            self.app._notify("info", "Transcript ready: B")
            self.assertNotIn("Transcript ready", " ".join(t for _, t in self.app.overlay.calls))
            self.assertEqual(len(timers), 1)                              # one retry timer, not one per toast
            self.app.gate.end()
            timers.pop()()
            self.assertEqual(self.app.overlay.calls[-1], ("info", "Transcript ready: B (+1 more)"))
            self.app.gate.begin()                                         # an error is not hidden by a later success
            self.app._notify("error", "Recording stopped: low disk space")
            self.app._notify("info", "Transcript ready: C")
            self.app.gate.end()
            timers.pop()()
            self.assertEqual(self.app.overlay.calls[-1], ("error", "Recording stopped: low disk space (+1 more)"))
            self.app._game_ui = True
            self.app._notify("error", "Recording stopped: low disk space")
            self.assertNotEqual(self.app.overlay.calls[-1][1], "Recording stopped: low disk space")
        finally:
            app_mod.QTimer = saved

    def test_meeting_auto_stop_toast_and_tray_state(self):
        self.app._on_meeting_state({"recording": True, "stop_reason": ""})
        self.assertTrue(self.app._meeting_on)
        self.app._on_meeting_state({"recording": False, "stop_reason": "maximum recording length reached"})
        self.assertFalse(self.app._meeting_on)
        self.assertEqual(self.app.overlay.calls[-1], ("info", "Recording stopped: maximum recording length reached"))
        n = len(self.app.overlay.calls)
        self.app._on_meeting_state({"recording": True, "stop_reason": ""})
        self.app._on_meeting_state({"recording": False, "stop_reason": ""})   # stopped by the user: no toast
        self.assertEqual(len(self.app.overlay.calls), n)

    def test_styles_list_raw_first(self):
        names = self.app.transcript_styles()
        self.assertEqual(names[0], "raw")
        self.assertIn("neutral", names)



class StartupStatus(unittest.TestCase):
    """The startup / reload state is shown on the overlay pill, not only in the tray tooltip."""
    setUp = AppWiring.setUp
    tearDown = AppWiring.tearDown

    def _stt_loading(self):
        stt = self.app.stt
        stt.ready, stt.model_name, stt.compute = False, "?", "?"
        stages = []

        def load(**kw):
            stt.on_stage("Downloading speech model (first start only)...")
            stages.append(self.app.overlay.calls[-1])
            stt.ready, stt.device, stt.model_name = True, "cuda", "large-v3-turbo"
        stt.load = load
        self.app.cleaner.start = lambda: None
        self.app._ensure_cleanup_model = lambda: False
        self.app.tts = SimpleNamespace(start=lambda: None)
        return stages

    def test_boot_shows_loading_then_ready_with_hotkey(self):
        stages = self._stt_loading()
        self.app._boot()
        calls = self.app.overlay.calls
        self.assertEqual(calls[0], ("loading", "Loading speech model…"))
        self.assertEqual(stages, [("loading", "Downloading speech model (first start only)…")])
        self.assertEqual(calls[-1], ("info", "Ready - hold Ctrl+Alt to dictate"))
        self.assertTrue(self.app._status.startswith("Ready - large-v3-turbo on GPU"))
        self.assertEqual(self.app._loading_msg, "")

    def test_boot_keeps_the_recording_pill(self):
        self._stt_loading()
        self.app._recording = True                  # the user started talking before the model was there
        self.app._boot()
        self.assertEqual([c for c in self.app.overlay.calls if c[0] in ("loading", "info")], [])

    def test_boot_failure_is_shown_not_only_in_the_tray(self):
        toasts = []
        self.app.bridge.toast.connect(lambda st, t: toasts.append((st, t)))
        self.app.stt.ready = False

        def boom(**kw):
            raise RuntimeError("no model")
        self.app.stt.load = boom
        self.app._boot()
        # a speech model that fails to load says so (Parakeet: after its CPU fallback; never a Whisper download)
        self.assertEqual(toasts, [("error", "Speech model failed to load - see log")])
        self.app._refresh_ready_status()            # a mic change later must not claim "Loading" / "Ready"
        self.assertEqual(self.app._status, "Speech model failed to load - see log")

    def test_boot_failure_outside_the_speech_model_is_still_a_startup_failure(self):
        toasts = []
        self.app.bridge.toast.connect(lambda st, t: toasts.append((st, t)))

        def boom():
            raise RuntimeError("no audio")
        self.app.audio.start = boom
        self.app._boot()
        self.assertEqual(toasts, [("error", "LocalFlow failed to start - see log")])
        self.assertEqual(self.app._status, "Startup failed - see log")

    def test_mic_change_mid_boot_does_not_claim_ready(self):
        self.app.stt.ready = False
        self.app._show_loading("Loading speech model...")
        self.app.audio.on_device_change("USB mic")
        self.assertEqual(self.app._status, "Loading speech model...")

    def test_recording_while_loading_says_so(self):
        self.app.stt.ready = False
        self.assertEqual(self.app._rec_label(), "Model loading…")
        self.app.stt.ready = True
        self.assertNotEqual(self.app._rec_label(), "Model loading…")

    def test_cpu_chosen_on_purpose_is_not_a_fallback(self):
        stt = self.app.stt
        stt.ready, stt.device, stt.model_name = True, "cpu", "small.en"
        self.assertEqual(self.app._ready_status()[1], "error")             # GPU configured, CPU running
        self.app.cfg.set("stt.device", "cpu", save=False)
        text, icon = self.app._ready_status()
        self.assertEqual(icon, "ready")
        self.assertIn("on CPU -", text)

    def test_speech_reload_failure_is_reported(self):
        toasts = []
        self.app.bridge.toast.connect(lambda st, t: toasts.append((st, t)))
        self.app.stt.ready = True

        def boom(**kw):
            raise RuntimeError("bad model")
        self.app.stt.load = boom
        self.app.cfg.set("stt.model", "nope", save=False)
        self.app._apply_config(lambda *path: path == ("stt", "model"))
        self.assertEqual(self.app._status, "Speech model failed to load - see log")
        self.assertEqual(toasts, [("error", "Speech model failed to load - see log")])
        self.app.audio.on_device_change("USB mic")          # stays an error, not "Loading..."
        self.assertEqual(self.app._status, "Speech model failed to load - see log")


NOTICE = "Update 9.9.9 available - click to view"


class FakeUpdates:
    """Stands in for update_ui.UpdateController: what the app asks it about the pill notice and the tray entry."""

    def __init__(self, text=NOTICE):
        self.text, self.shown, self.menu = text, 0, 0

    def notice_text(self):
        return self.text

    def notice_shown(self):
        self.shown += 1
        self.text = ""          # throttled (update_ui: at most once every 4 h)

    def menu_action(self):
        self.menu += 1


class UpdateNotice(unittest.TestCase):
    """After a dictation / command: "Update 9.9.9 available - click to view" on the pill, only when it is free."""
    setUp = AppWiring.setUp
    tearDown = AppWiring.tearDown

    def _updates(self, text=NOTICE):
        self.app.updates = FakeUpdates(text)
        return self.app.updates

    def _notices(self):
        return [c for c in self.app.overlay.calls if c[0] == "update"]

    def test_shown_on_free_pill_then_throttled(self):
        upd = self._updates()
        self.app._notify("update", "")
        self.assertEqual(self.app.overlay.calls[-1], ("update", NOTICE))
        self.assertEqual(upd.shown, 1)
        self.app._notify("update", "")              # next dictation: not due any more
        self.assertEqual(len(self._notices()), 1)
        self.assertEqual(self.app._toasts, [])     # never queued as an ordinary toast

    def test_nothing_due_or_no_controller(self):
        self.app._notify("update", "")
        self._updates("")
        self.app._notify("update", "")
        self.assertEqual(self._notices(), [])

    def test_busy_pill_skips_without_using_up_the_notice(self):
        app = self.app
        upd = self._updates()

        def overlay_state(s):
            app.overlay.current_state = lambda: s

        cases = {
            "newer recording": (lambda: setattr(app, "_recording", True), lambda: setattr(app, "_recording", False)),
            "job running": (app.gate.begin, app.gate.end),
            "game mode": (lambda: setattr(app, "_game_ui", True), lambda: setattr(app, "_game_ui", False)),
            "overlay off": (lambda: app.cfg.set("ui.overlay", False, save=False),
                            lambda: app.cfg.set("ui.overlay", True, save=False)),
            "answer card": (lambda: setattr(app, "_answer_until", time.monotonic() + 5),
                            lambda: setattr(app, "_answer_until", 0.0)),
            "toast queued": (lambda: app._toasts.append(("error", "Recording stopped")), app._toasts.clear),
            "error pill": (lambda: overlay_state("error"), lambda: overlay_state("hidden")),
            "loading pill": (lambda: overlay_state("loading"), lambda: overlay_state("hidden")),
        }
        for name, (on, off) in cases.items():
            with self.subTest(name):
                on()
                try:
                    self.app._update_notice()
                finally:
                    off()
                self.assertEqual(self._notices(), [])
                self.assertEqual(upd.shown, 0)
        self.app._update_notice()                  # pill free again: shown now
        self.assertEqual(self._notices(), [("update", NOTICE)])

    def test_waits_out_a_short_info_pill(self):
        timers = []
        saved = app_mod.QTimer
        app_mod.QTimer = SimpleNamespace(singleShot=lambda ms, fn: timers.append(fn))
        try:
            upd = self._updates()
            shown = {"s": "info"}                  # "Copied to clipboard" from the same dictation
            self.app.overlay.current_state = lambda: shown["s"]
            self.app._notify("update", "")
            self.assertEqual(self._notices(), [])
            self.assertEqual(len(timers), 1)
            timers.pop()()                         # still showing: wait a bit more
            self.assertEqual(len(timers), 1)
            shown["s"] = "hidden"
            timers.pop()()
            self.assertEqual(self._notices(), [("update", NOTICE)])
            self.assertEqual(upd.shown, 1)
            upd.text, shown["s"] = NOTICE, "info"
            self.app._update_notice(until=time.monotonic() - 0.1)     # waited long enough: give up for now
            self.assertEqual(timers, [])
            self.assertEqual(len(self._notices()), 1)
        finally:
            app_mod.QTimer = saved

    def test_worker_signals_finished_dictations_and_commands(self):
        import threading
        seen = []
        self.app.bridge = SimpleNamespace(toast=SimpleNamespace(emit=lambda *a: seen.append(a)))
        ran = []
        self.app._run_dictation = lambda *a: ran.append("dictate")
        self.app._run_command = lambda *a: ran.append("command")
        self.app._run_paste = lambda *a: ran.append("paste")
        for job in (("dictate", 1, None, None, None, None, 0.0), ("command", 2, None, None, 0.0), ("paste", 0)):
            self.app._jobs.put(job)
        t = threading.Thread(target=self.app._worker, daemon=True)
        t.start()
        end = time.monotonic() + 5
        while len(ran) < 3 and time.monotonic() < end:
            time.sleep(0.01)
        self.app._shutdown.set()
        t.join(3)
        self.assertEqual(ran, ["dictate", "command", "paste"])
        self.assertEqual(seen, [("update", ""), ("update", "")])  # not after "paste last"

    def test_tray_entry_goes_to_update_controller(self):
        upd = self._updates()
        self.app._update_menu()
        self.assertEqual(upd.menu, 1)
        self.app.updates = None
        self.app._update_menu()                    # update checks unavailable: no error


if __name__ == "__main__":
    unittest.main()
