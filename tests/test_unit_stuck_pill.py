"""Recording pill that stays up after the keys are released: hands-free lock feedback and switch, the one log line per
recording end, the fast missed-key-up watchdog, the _show_recording race and finishing jobs vs. a newer recording's
pill (issue #5 item 2). Offline: no hook, microphone, GPU or real speakers.
"""
import logging
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from localflow import app as app_mod  # noqa: E402
from localflow import hotkey as hk  # noqa: E402
from localflow import uifmt  # noqa: E402
from localflow import winutil as w  # noqa: E402
from localflow.outmute import OutputMuter  # noqa: E402

# module imports only: their TestCases are not collected twice
import test_unit_app as tua  # noqa: E402
import test_unit_command as tuc  # noqa: E402
import test_unit_outmute as tuo  # noqa: E402

LCTRL, LALT, LSHIFT, LWIN = w.VK_LCONTROL, w.VK_LMENU, w.VK_LSHIFT, w.VK_LWIN
SPACE, TAB, ESC = w.VK_SPACE, w.VK_TAB, w.VK_ESCAPE
END_LINE = re.compile(r"^recording \d+ ended \([a-z -]+\): mode=(dictate|command) held=\d+\.\d\ds locked=(yes|no)$")


# ============================================================================ hotkey state machine
class HK:
    def __init__(self, handsfree="space", dictate="ctrl+alt"):
        self.ev = []
        self.m = hk.HotkeyManager(dictate, handsfree, on_start=lambda mode: self.ev.append(("start", mode)),
                                  on_stop=lambda: self.ev.append(("stop", self.m.stop_reason)),
                                  on_cancel=lambda why: self.ev.append(("cancel", why)),
                                  on_handsfree=lambda: self.ev.append(("handsfree",)),
                                  command_hotkey="ctrl+win")
        self.m._inject_mask = lambda: None

    def down(self, *vks):
        r = None
        for vk in vks:
            r = self.m._handle(vk, True)
        return r

    def up(self, *vks):
        r = None
        for vk in vks:
            r = self.m._handle(vk, False)
        return r


class HandsfreeKey(unittest.TestCase):
    def test_names(self):
        for spec in ("none", "off", "", None, False, " Off ", "NONE"):
            self.assertEqual(uifmt.handsfree_key_name(spec), "", spec)
        for spec, want in (("space", "space"), ("Tab", "tab"), ("enter", "enter"), ("backspace", "backspace"),
                           ("spcae", "space"), ("f5", "space")):
            self.assertEqual(uifmt.handsfree_key_name(spec), want, spec)

    def test_off_names_turn_the_lock_off(self):
        for spec in ("none", "off", "", None):
            h = HK(handsfree=spec)
            self.assertIsNone(h.m.handsfree_vk, spec)
            h.down(LCTRL, LALT)
            self.assertTrue(h.down(SPACE), spec)            # swallowed and ignored: a bumped Space costs nothing
            self.assertTrue(h.down(SPACE), spec)            # its auto-repeat too
            self.assertEqual(h.ev, [("start", "dictate")], spec)
            self.assertEqual(h.m.state, "hold")
            self.assertTrue(h.up(SPACE), spec)              # and its key-up
            self.assertEqual(h.m.state, "hold")
            h.up(LALT, LCTRL)
            self.assertEqual(h.ev, [("start", "dictate"), ("stop", "key release")], spec)
            self.assertEqual(h.m.state, "idle")

    def test_lock_off_other_keys_still_cancel_as_a_shortcut(self):
        h = HK(handsfree="none")
        h.down(LCTRL, LALT)
        self.assertFalse(h.down(0x54))                      # T: a real shortcut (Ctrl+Alt+T) goes through
        self.assertEqual(h.ev, [("start", "dictate"), ("cancel", "shortcut")])
        self.assertEqual(h.m.state, "suppressed")
        h.up(0x54, LALT, LCTRL)
        self.assertEqual(h.m.state, "idle")

    def test_lock_on_with_another_key_space_is_a_shortcut(self):
        h = HK(handsfree="tab")                             # lock on Tab: Space is not special
        h.down(LCTRL, LALT)
        self.assertFalse(h.down(SPACE))
        self.assertEqual(h.ev, [("start", "dictate"), ("cancel", "shortcut")])

    def test_known_and_unknown_keys(self):
        h = HK(handsfree="tab")
        h.down(LCTRL, LALT)
        self.assertTrue(h.down(TAB))
        self.assertEqual(h.m.state, "locked")
        with self.assertLogs("localflow.hotkey", "WARNING"):
            h2 = HK(handsfree="spcae")                      # unknown name: Space, as before (with a warning)
        self.assertEqual(h2.m.handsfree_vk, SPACE)
        self.assertEqual(HK().m.handsfree_vk, SPACE)

    def test_live_change(self):
        h = HK()
        h.m.set_handsfree_key("none")
        h.down(LCTRL, LALT)
        self.assertTrue(h.down(SPACE))                      # lock off: swallowed, the recording keeps going
        self.assertEqual(h.m.state, "hold")
        h.up(SPACE, LALT, LCTRL)
        h.m.set_handsfree_key("space")
        h.ev.clear()
        h.down(LCTRL, LALT)
        self.assertTrue(h.down(SPACE))
        self.assertEqual(h.ev, [("start", "dictate"), ("handsfree",)])


class StopReasons(unittest.TestCase):
    def test_key_release_and_lock_stop(self):
        h = HK()
        h.down(LCTRL, LALT)
        h.up(LALT)
        self.assertEqual(h.ev[-1], ("stop", "key release"))
        h.up(LCTRL)
        h.ev.clear()
        h.down(LCTRL, LALT, SPACE)
        h.up(SPACE, LALT, LCTRL)
        self.assertEqual(h.m.state, "locked")
        h.down(LCTRL, LALT)
        self.assertEqual(h.ev, [("start", "dictate"), ("handsfree",), ("stop", "lock stop")])


class FastWatchdog(unittest.TestCase):
    """While recording on hold, a missed key-up of the held combo is found within ~200 ms (was 400 ms + 0.4 s)."""

    def age(self, h, seconds, vks=None):
        t = time.monotonic() - seconds
        for vk in (vks or list(h.m._down)):
            h.m._down[vk] = t

    def tick(self, h, up=(), phys=None):
        with mock.patch.object(hk.w, "is_vk_down", side_effect=lambda vk: vk not in up), \
                mock.patch.object(hk.w, "physical_modifiers_down", return_value=set(phys or ())):
            h.m._on_timer(None, 0, 0, 0)

    def test_timing_budget(self):
        self.assertLessEqual(hk.WATCHDOG_MS + hk.HOLD_RESYNC_S * 1000, 200)
        self.assertLess(hk.HOLD_RESYNC_S, hk.RESYNC_S)

    def test_missed_release_in_hold_stops_quickly(self):
        h = HK()
        h.down(LCTRL, LALT)
        self.age(h, 0.15)
        # the OS still reports Ctrl and Alt (an AltGr layout reports a Ctrl the hook filtered out): only the keys
        # the hook tracked are checked, one by one
        with self.assertLogs("localflow.hotkey", "WARNING") as cm:
            self.tick(h, up={LALT}, phys={"ctrl", "alt"})
        self.assertIn("(hold)", "\n".join(cm.output))
        self.assertEqual(h.ev[-1], ("stop", "watchdog resync"))
        self.assertEqual(h.m.state, "suppressed")           # Ctrl still down
        self.assertNotIn(LALT, h.m._down)

    def test_keys_really_down_are_left_alone(self):
        h = HK()
        h.down(LCTRL, LALT)
        self.age(h, 5.0)
        self.tick(h)
        self.assertEqual(h.m.state, "hold")
        self.assertEqual(h.ev, [("start", "dictate")])

    def test_fresh_key_waits(self):
        h = HK()
        h.down(LCTRL, LALT)
        self.age(h, 0.02)                                   # just pressed: the OS state may lag behind the hook
        self.tick(h, up={LALT})
        self.assertEqual(h.m.state, "hold")

    def test_swallowed_keys_stay_on_the_slow_path(self):
        h = HK()
        h.down(LCTRL, LALT)
        h.m._down[SPACE] = time.monotonic()                 # a swallowed key: the OS never saw it go down
        h.m._swallow.add(SPACE)
        self.age(h, 0.15)
        self.tick(h, up={SPACE})
        self.assertIn(SPACE, h.m._swallow)
        self.assertIn(SPACE, h.m._down)
        self.assertEqual(h.m.state, "hold")

    def test_other_states_keep_the_slow_threshold(self):
        h = HK()
        h.down(LCTRL, LALT, SPACE)
        h.up(SPACE)
        self.assertEqual(h.m.state, "locked")
        self.age(h, 0.15)
        self.tick(h, up={LALT})
        self.assertIn(LALT, h.m._down)                      # locked: 0.4 s as before
        self.age(h, 0.5)
        with self.assertLogs("localflow.hotkey", "WARNING"):
            self.tick(h, up={LALT})
        self.assertNotIn(LALT, h.m._down)
        self.assertEqual(h.m.state, "locked")               # releasing keys never stops a locked recording
        self.assertNotIn("stop", [e[0] for e in h.ev])

    def test_non_combo_key_in_hold_uses_slow_threshold(self):
        h = HK()
        h.down(LCTRL, LALT)
        h.m._down[LSHIFT] = time.monotonic() - 0.15         # not part of the held combo
        self.age(h, 5.0, [LCTRL, LALT])
        self.tick(h, up={LSHIFT})
        self.assertIn(LSHIFT, h.m._down)


# ============================================================================ app wiring
class _App(unittest.TestCase):
    def setUp(self):
        tua.AppWiring.setUp(self)
        app_mod.winutil.foreground_info = lambda: ("notepad.exe", "x")
        self.app.cfg.set("streaming.enabled", False, save=False)
        self.patches = [mock.patch.object(app_mod, "foreground_hwnd", return_value=111),
                        mock.patch.object(app_mod.winutil, "window_info", return_value=("notepad.exe", "doc"))]
        for p in self.patches:
            p.start()
        self.toasts = []
        self.app.bridge.toast.connect(lambda s, t: self.toasts.append((s, t)))

    def tearDown(self):
        for p in self.patches:
            p.stop()
        tua.AppWiring.tearDown(self)

    def start(self, mode="dictate", wait=0.35):
        self.app._do_start(mode)
        time.sleep(wait)        # past the 0.12 s pill timer and the 0.3 s minimum

    def states(self):
        return [c[0] for c in self.app.overlay.calls]


class LockedPill(_App):
    def test_label_says_how_to_stop(self):
        a = self.app
        self.start()
        a._do_handsfree()
        self.assertEqual(a.overlay.calls[-1], ("handsfree", "Press Ctrl+Alt to stop"))
        a._do_stop("lock stop")
        a.cfg.set("hotkey", "ctrl+shift", save=False)
        self.start()
        a._do_handsfree()
        self.assertEqual(a.overlay.calls[-1], ("handsfree", "Press Ctrl+Shift to stop"))
        a._do_cancel("esc")
        self.start("command")
        a._do_handsfree()
        self.assertEqual(a.overlay.calls[-1], ("handsfree", "Press Ctrl+Win to stop"))
        a._do_cancel("esc")

    def test_locked_before_the_pill_timer(self):
        a = self.app
        a._do_start()
        a._do_handsfree()                                   # Space within 0.12 s of key-down
        time.sleep(0.3)
        self.assertEqual(a.overlay.calls[-1], ("handsfree", "Press Ctrl+Alt to stop"))
        a._do_cancel("esc")

    def test_handsfree_ignored_when_not_recording(self):
        n = len(self.app.overlay.calls)
        self.app._do_handsfree()
        self.assertEqual(len(self.app.overlay.calls), n)

    def test_on_stop_passes_the_hotkey_reason(self):
        on_stop = self.app.hotkey.kw["on_stop"]
        self.app.hotkey.stop_reason = "watchdog resync"
        on_stop()
        self.assertEqual(self.app._ctl.get_nowait(), ("stop", "watchdog resync"))

    def test_config_change_applies_handsfree_key(self):
        seen = []
        self.app.hotkey.set_handsfree_key = seen.append
        self.app.cfg.set("handsfree_key", "none", save=False)
        self.app._apply_config(lambda *path: path == ("handsfree_key",))
        self.assertEqual(seen, ["none"])


class EndLog(_App):
    def lines(self, cm):
        return [r.getMessage() for r in cm.records]

    def test_key_release_lock_and_too_short(self):
        a = self.app
        with self.assertLogs("localflow", "INFO") as cm:
            self.start()
            a._do_stop("key release")
            rid1 = a._rec_id
            self.start()
            a._do_handsfree()
            a._do_stop("lock stop")
            rid2 = a._rec_id
            a._do_start()
            a._do_stop("key release")                       # released right away
            rid3 = a._rec_id
        ends = [ln for ln in self.lines(cm) if " ended (" in ln]
        self.assertEqual(len(ends), 3)
        for ln in ends:
            self.assertRegex(ln, END_LINE)
        self.assertTrue(ends[0].startswith(f"recording {rid1} ended (key release): mode=dictate held="))
        self.assertTrue(ends[0].endswith("locked=no"))
        self.assertTrue(ends[1].startswith(f"recording {rid2} ended (lock stop): mode=dictate"))
        self.assertTrue(ends[1].endswith("locked=yes"))
        self.assertTrue(ends[2].startswith(f"recording {rid3} ended (too short): "))
        logs = self.lines(cm)
        self.assertIn(f"hands-free lock on (recording {rid2})", logs)
        self.assertIn(f"hands-free lock off (recording {rid2}, lock stop)", logs)
        self.assertLess(logs.index(f"hands-free lock on (recording {rid2})"), logs.index(ends[1]))

    def test_cancel_reasons(self):
        a = self.app
        for why in ("esc", "shortcut", "game mode", "paused"):
            with self.assertLogs("localflow", "INFO") as cm:
                a._do_start()
                a._do_cancel(why)
            ends = [ln for ln in self.lines(cm) if " ended (" in ln]
            self.assertEqual(len(ends), 1, why)
            self.assertIn(f"ended ({why}): mode=dictate", ends[0])
            self.assertRegex(ends[0], END_LINE)

    def test_command_mode_and_watchdog(self):
        a = self.app
        with self.assertLogs("localflow", "INFO") as cm:
            self.start("command")
            a._do_stop("watchdog resync")
        ends = [ln for ln in self.lines(cm) if " ended (" in ln]
        self.assertEqual(len(ends), 1)
        self.assertIn("ended (watchdog resync): mode=command", ends[0])
        a._jobs.get_nowait()

    def test_max_duration_reason(self):
        a = self.app
        a._do_start()
        a.audio.max_samples_hit = True
        a._on_level(0.1)
        self.assertEqual(a._ctl.get_nowait(), ("stop", "max duration"))
        a.audio.max_samples_hit = False
        a._do_cancel("esc")

    def test_controller_routes_the_reason(self):
        a = self.app
        seen = []
        a._do_stop = lambda how="key release": seen.append(how)
        a._ctl.put(("stop", "lock stop"))
        a._ctl.put(("stop",))                               # old-style event: a plain release
        t = threading.Thread(target=a._controller, daemon=True)
        t.start()
        self.assertTrue(tuo.wait_until(lambda: len(seen) == 2))
        a._shutdown.set()
        t.join(2)
        self.assertEqual(seen, ["lock stop", "key release"])

    def test_no_dictated_text_in_the_end_line(self):
        a = self.app
        a.pipeline = SimpleNamespace(process=lambda *x, **k: {"status": "ok", "text": "secret words", "reason": ""})
        with self.assertLogs("localflow", "INFO") as cm:
            self.start()
            a._do_stop("key release")
            job = a._jobs.get_nowait()
            a._run_dictation(*job[1:])
        ends = [ln for ln in self.lines(cm) if " ended (" in ln]
        self.assertEqual(len(ends), 1)
        self.assertNotIn("secret", ends[0])


class ShowRecordingRace(_App):
    """_do_stop / _do_cancel / _do_handsfree arriving while _show_recording is between its check and the pill call."""

    def race(self, other):
        a = self.app
        self.start()
        rid = a._rec_id
        a.overlay.calls.clear()
        orig = a.overlay.set_state
        threads = []

        def set_state(state, text=""):
            if state == "recording" and not threads:
                t = threading.Thread(target=other, daemon=True)
                threads.append(t)
                t.start()
                t.join(0.3)             # without the lock the other call would finish right here
            orig(state, text)
        a.overlay.set_state = set_state
        a._show_recording(rid)
        threads[0].join(3)
        self.assertFalse(threads[0].is_alive())
        return self.states()

    def test_stop_waits_for_the_pill(self):
        self.assertEqual(self.race(lambda: self.app._do_stop("key release")), ["recording", "processing"])
        self.app._jobs.get_nowait()

    def test_cancel_waits_for_the_pill(self):
        self.assertEqual(self.race(lambda: self.app._do_cancel("shortcut")), ["recording", "hidden"])

    def test_handsfree_waits_for_the_pill(self):
        self.assertEqual(self.race(self.app._do_handsfree), ["recording", "handsfree"])
        self.app._do_cancel("esc")

    def test_stale_timer_shows_nothing(self):
        a = self.app
        self.start()
        rid = a._rec_id
        a._do_stop("key release")
        a._jobs.get_nowait()
        n = len(a.overlay.calls)
        a._show_recording(rid)
        self.assertEqual(len(a.overlay.calls), n)


class JobVsNewerRecording(_App):
    """Issue #5 item 2: a finishing dictation must not hide or replace the pill of a newer recording."""

    def run_job(self, result, newer=True, recording=False):
        a = self.app
        if isinstance(result, Exception):
            a.pipeline = SimpleNamespace(process=mock.Mock(side_effect=result))
        else:
            a.pipeline = SimpleNamespace(process=lambda *x, **k: dict(result))
        rid = a._rec_id
        if newer:
            a._rec_id += 1                              # the user started another recording meanwhile
        a._recording = recording
        n = len(a.overlay.calls)
        a._run_dictation(rid, np.zeros(16000, np.float32), ("x.exe", "t"), None, None, time.perf_counter())
        a._recording = False
        return a.overlay.calls[n:]

    def test_ok_and_discard_leave_the_new_pill_alone(self):
        for r in ({"status": "ok", "text": "hi", "reason": ""}, {"status": "discard", "text": "", "reason": "silence"}):
            self.assertEqual(self.run_job(r), [], r)
            self.assertEqual(self.run_job(r, newer=False, recording=True), [], r)
        self.assertEqual(self.toasts, [])

    def test_errors_wait_in_the_toast_queue(self):
        self.assertEqual(self.run_job({"status": "insert-error", "text": "x", "reason": ""}), [])
        self.assertEqual(self.run_job(RuntimeError("boom"), newer=False, recording=True), [])
        self.assertEqual(self.toasts, [("error", "Couldn't insert text"), ("error", "Transcription failed")])

    def test_own_pill_still_updated(self):
        self.assertEqual(self.run_job({"status": "ok", "text": "hi", "reason": ""}, newer=False), [("hidden", "")])
        self.assertEqual(self.run_job({"status": "insert-error", "text": "x", "reason": ""}, newer=False),
                         [("error", "Couldn't insert text")])
        self.assertEqual(self.toasts, [])

    def test_loading_model_pill_not_over_a_new_recording(self):
        class Flip:                 # not ready at the first two looks, then ready
            n = 0
            device = "cuda"
            model = object()

            @property
            def ready(self):
                Flip.n += 1
                return Flip.n > 2
        self.app.stt = Flip()
        self.assertEqual(self.run_job({"status": "ok", "text": "hi", "reason": ""}), [])

    def test_unknown_id_job_still_hides_when_idle(self):
        a = self.app                # old-style job without a recording id (worker "dictate-legacy")
        a.pipeline = SimpleNamespace(process=lambda *x, **k: {"status": "discard", "text": "", "reason": "silence"})
        a._run_dictation(None, np.zeros(16000, np.float32), ("x.exe", "t"), None, None, time.perf_counter())
        self.assertEqual(a.overlay.calls[-1], ("hidden", ""))


class CommandVsNewerRecording(tuc.AppBase):
    def newer_during(self, method):
        a = self.app

        def side(*x, **k):
            a._rec_id += 1                                  # another recording started while the LLM worked
            a._recording = True
            return method(*x, **k)
        a.cleaner.command.side_effect = side
        self.toasts = []
        a.bridge.toast.connect(lambda s, t: self.toasts.append((s, t)))
        a._do_start("command")
        time.sleep(0.4)
        a._do_stop("key release")
        n = len(a.overlay.calls)
        self.run_jobs()
        a._recording = False
        return a.overlay.calls[n:]

    def test_success_does_not_hide_the_new_pill(self):
        self.assertEqual(self.newer_during(lambda *x, **k: ("Dear team, hello.", {"llm": True, "ms": 7, "reason": ""})),
                         [])
        self.assertEqual(len(self.inserted), 1)
        self.assertEqual(self.toasts, [])
        self.assertGateIdle()

    def test_failure_is_queued(self):
        calls = self.newer_during(lambda *x, **k: ("", {"llm": False, "ms": 0, "reason": "AI model not ready"}))
        self.assertEqual(calls, [])
        self.assertEqual(self.toasts, [("error", "Command failed: AI model not ready")])
        self.assertGateIdle()


class LockCueAudible(unittest.TestCase):
    """The lock cue plays into unmuted speakers (they are muted while dictating), and the speakers are back on
    before the cue when a locked recording ends."""
    setUp = tuo.AppOutmuteWiring.setUp
    tearDown = tuo.AppOutmuteWiring.tearDown

    def kinds(self):
        return [c[0] for c in self.app.outmute.calls]

    def test_fake_muter_calls(self):
        a = self.app
        a._do_start()
        time.sleep(0.3)
        n = len(a.outmute.calls)
        a._do_handsfree()
        self.assertEqual(self.kinds()[n:], ["release", "arm", "engage"])
        self.assertEqual(self.events[-1], ("sound", "start"))
        a._do_stop("lock stop")
        self.assertEqual(self.kinds()[-1], "release")
        self.assertEqual(self.events[-1], ("sound", "stop"))

    def test_sounds_off_keeps_the_mute(self):
        a = self.app
        a.cfg.set("ui.sounds", False, save=False)
        a._do_start()
        time.sleep(0.3)
        n = len(a.outmute.calls)
        a._do_handsfree()
        self.assertEqual(self.kinds()[n:], [])
        a._do_cancel("esc")

    def test_setting_off_does_not_mute_again(self):
        a = self.app
        a.cfg.set("audio.mute_output_while_dictating", False, save=False)
        a._do_start()
        time.sleep(0.3)
        n = len(a.outmute.calls)
        a._do_handsfree()
        self.assertEqual(self.kinds()[n:], ["release"])
        a._do_cancel("esc")

    def test_real_muter_unmutes_for_the_lock_cue(self):
        ep = tuo.FakeEndpoints()
        d = Path(tempfile.mkdtemp())
        log = self.events
        orig_set = ep.set_mute

        def set_mute(dev, m):
            log.append(("mute" if m else "unmute", dev))
            return orig_set(dev, m)
        ep.set_mute = set_mute
        a = self.app
        a.outmute = OutputMuter(ep, marker_path=d / "m.json", is_recording=lambda: a._recording)
        try:
            a._do_start()
            self.assertTrue(tuo.wait_until(lambda: ep.muted(tuo.SPK)))
            n = len(log)
            a._do_handsfree()
            names = [e[0] if e[0] != "sound" else e[1] for e in log[n:]]
            self.assertEqual(names[:2], ["unmute", "start"])            # speakers on, then the lock cue
            self.assertTrue(tuo.wait_until(lambda: ep.muted(tuo.SPK)))   # muted again after the cue
            n = len(log)
            a._do_stop("lock stop")
            self.assertFalse(ep.muted(tuo.SPK))
            names = [e[0] if e[0] != "sound" else e[1] for e in log[n:]]
            self.assertLess(names.index("unmute"), names.index("stop"))  # lock-end cue after the speakers are back
        finally:
            a.outmute.shutdown()


class HandsfreeLabelFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        from localflow import overlay
        self.O = overlay
        self.ov = overlay.Overlay()

    def tearDown(self):
        self.ov._auto.stop()
        self.ov._frame.stop()
        self.ov.hide()
        self.ov.deleteLater()
        self.qapp.processEvents()

    def test_width_and_room(self):
        ov, O = self.ov, self.O
        cap = O.WIDTHS["handsfree"] + O.LABEL_MAX_W + 12
        self.assertLessEqual(cap, O.MAX_PILL_W)
        for label in ("Press Ctrl+Alt to stop", "Press Ctrl+Shift+Alt to stop",
                      "Press Ctrl+Alt+Shift+Win to stop " * 3):
            self.assertLessEqual(ov._target_width("handsfree", label), cap, label)
        # the locked pill grows with its label, like the recording pill with a style label
        self.assertGreater(ov._target_width("handsfree", "Press Ctrl+Alt to stop"), O.WIDTHS["handsfree"])

    def test_paints(self):
        ov, O = self.ov, self.O
        ov._apply_state("handsfree", "Press Ctrl+Alt to stop")
        for a in (ov._fade, ov._wanim, ov._lanim, ov._xanim):
            if a.state() == a.State.Running:
                a.setCurrentTime(a.duration())
        img = ov.grab().toImage()
        self.assertFalse(img.isNull())
        c = img.pixelColor(int(O.CANVAS_W / 2 * img.devicePixelRatio()),
                           int((O.REST_Y + O.PILL_H / 2) * img.devicePixelRatio()))
        self.assertGreater(c.alpha(), 200)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main()
