"""LocalFlow application: wires hotkey -> audio -> pipeline -> insertion, plus tray + UI windows."""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from datetime import datetime
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPixmap, QBrush, QPen
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMenu, QSystemTrayIcon

from . import (__version__, ask, autostart, config_notice, fieldprobe, logsetup, modeldl, pycalc, sounds, styles,
               webanswer, winutil)
from .audio import AudioInput, default_input_name, input_device_names
from .audioutil import normalize, peak_window_rms
from .autocomplete import Autocomplete
from .cleanup import (Cleaner, list_model_choices, model_display_name, reasoning_budget_for, resolve_path,
                      same_model)
from .config import Config
from .gamemode import GameWatcher
from .gate import ForegroundGate
from .history import History
from .learn import EditLearner
from .hotkey import HotkeyManager
from .inserter import (capture_selection, focus_window, foreground_hwnd, insert_text, is_external_target,
                       set_clipboard_text, wait_modifiers_released)
from .outmute import OutputMuter, WinEndpoints
from .overlay import ANSWER_LABEL, Overlay
from .paths import LOG_PATH, MODELS_DIR
from .pipeline import Pipeline
from .streaming import StreamSession
from .engines import NAMES as ENGINE_NAMES, EngineSwitcher
from .stt import ModelUnloaded, SpeechUnavailable, Transcriber, engine_of
from .tts import TtsManager
from .uifmt import fmt_chord
from .websearch import WebSearch
from . import tailnet, units, vocabfix

try:    # transcripts / meeting recorder: optional, dictation keeps working if their deps are missing
    from .jobs import JobError, TranscriptService
    from .recorder import RecorderError
    _TR_IMPORT_ERROR = ""
except Exception as _e:     # pragma: no cover - logged when the service would be constructed
    TranscriptService = None
    _TR_IMPORT_ERROR = f"{type(_e).__name__}: {_e}"

    class JobError(RuntimeError):
        pass

    class RecorderError(RuntimeError):
        pass

AUDIO_EXTS = "wav mp3 m4a aac ogg opus flac wma webm mp4 mkv mov"
UPDATE_NOTICE_WAIT_S = 5.0      # the "update available" pill waits at most this long for a short info pill to go
PREBUILD_DELAY_MS = 8000        # build the LocalFlow window hidden this long after start (once nothing is busy)
PREBUILD_RETRY_MS = 10000       # busy (starting up, dictation, job, meeting, game): look again after this long

log = logging.getLogger("localflow")


class _DictCfg:
    """Read-only cfg.get() over a plain config dict (old/new snapshots in _on_config_change)."""

    def __init__(self, data):
        self.data = data

    def get(self, dotted, default=None):
        cur = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def _stt_engine(data) -> str:
    """stt.engine of a config dict ("voz" when missing or unknown, like stt.engine_of)."""
    return engine_of(_DictCfg(data if isinstance(data, dict) else {}))


def _speech_error_text(e: BaseException, n: int = 110) -> str:
    """A speech engine error for the pill: no log file path, not too long."""
    msg = " ".join(str(e).split()).split(" (see ")[0] or type(e).__name__
    return msg if len(msg) <= n else msg[: n - 3] + "..."


def _reasoning_budget_in(data) -> int:
    """Reasoning budget the configured cleanup model launches with under config ``data`` (0 = off)."""
    try:
        cfg = _DictCfg(data)
        return reasoning_budget_for(cfg, resolve_path(cfg.get("cleanup.model_path", "") or ""))
    except Exception:
        return -1


def make_icon(state: str = "ready") -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    from . import palette as pal
    col = {"ready": pal.ACCENT, "paused": pal.PAUSED, "busy": pal.WARN, "error": pal.ERROR,
           "game": pal.GAME, "recording": pal.REC}.get(state, pal.ACCENT)
    p.setBrush(QBrush(QColor(col)))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(2, 2, 60, 60, 16, 16)
    p.setBrush(QBrush(QColor("white")))
    if state == "recording":            # meeting recording: a "record" dot instead of the waveform
        p.drawEllipse(18, 18, 28, 28)
    else:
        for i, h in enumerate((14, 28, 40, 28, 18, 30, 12)):
            x = 9 + i * 7.6
            p.drawRoundedRect(int(x), int(32 - h / 2), 4, h, 2, 2)
    p.end()
    return QIcon(pm)


# labels above the card of a typed command, and how long an answer waits for a newer recording to end
CARD_TYPED = "Typed"
CARD_TYPED_CALC = "Typed · Calculated"
CARD_COPIED = "Copied to clipboard"
LATE_CARD_S = 300.0
LATE_TOAST = "Answer saved to history"
LATE_TOAST_OFF = "An answer came too late to show"
CARD_TYPED_MAX = 200         # a longer typed text is not repeated in the card


def _calc_note(info: dict, exact: bool = False) -> str:
    """History note saying how a command / answer was worked out: by a Python script, exactly without the model, or
    by the model after the calculator declined (its numbers are not computed)."""
    if info.get("python"):
        return "  [python]"
    if exact:
        return "  " + pycalc.NOTE_EXACT
    if info.get("calc") == "declined":
        return "  " + pycalc.NOTE_NOT_CALCULATED
    return ""


def _calc_label(info: dict, exact: bool = False) -> str:
    """Pill label above the answer card for a calculation: computed (script or exact), or tried and answered from
    the model's memory instead. "" for any other answer (the plain ANSWER_LABEL)."""
    if info.get("python") or exact:
        return pycalc.LABEL_CALCULATED
    if info.get("calc") == "declined":
        return pycalc.LABEL_NOT_CALCULATED
    return ""

class Bridge(QObject):
    """Cross-thread -> Qt main thread signals."""
    status = Signal(str, str)        # tooltip text, icon state
    open_settings = Signal()
    open_history = Signal()
    toast = Signal(str, str)         # overlay state ("info" | "error"), text - from any thread
    # transcripts / meetings (TranscriptService callbacks, re-emitted on the Qt main thread)
    tr_progress = Signal(int, str, float, str)      # transcript id, status, progress 0..1, message
    tr_done = Signal(int, str)                      # transcript id, final status (done|failed|cancelled|interrupted)
    meeting_state = Signal(object)                  # TranscriptService.meeting_state() dict
    meeting_levels = Signal(float, float)           # mic rms, system rms (~10 Hz while recording)
    # AI notes (LocalFlowApp.ask_ai): handle is the jobs.AskHandle returned by ask_ai
    ask_partial = Signal(object, str)               # handle, answer text so far
    ask_status = Signal(object, str)                # handle, status message ("Waiting for the AI model", ...)
    ask_done = Signal(object, object, str)          # handle, saved ai_results row (dict) or None, error ("" = ok)
    # cleanup model switch that waited for its download (select_cleanup_model)
    model_ready = Signal(str, str)                  # downloaded file name, cleanup.model_path in use before
    offer_delete = Signal(str)                      # previous model path: ask whether to delete its file
    cfg_status = Signal(object)                     # Config.status() dict when it changes (config.json trouble)
    # another LocalFlow started (instance.py): open the window, or quit so the user can switch to that copy
    instance_show = Signal()
    instance_quit = Signal()


class LocalFlowApp:
    def __init__(self, qapp: QApplication, real_output_mute: bool = False, real_tts: bool = False,
                 real_learn: bool = False):
        self.qapp = qapp
        self.cfg = Config()
        logsetup.set_include_text(bool(self.cfg.get("log.include_text", False)))
        self.history = History(max_entries=int(self.cfg.get("history.max_entries", 5000)),
                               retention_days=float(self.cfg.get("history.retention_days", 0) or 0))
        # foreground (dictation / command) beats background GPU jobs: begin() at hotkey-down, end() once per begin
        self.gate = ForegroundGate()
        self._fg_rids: set[int] = set()
        self._fg_lock = threading.Lock()
        self.bridge = Bridge()
        self.overlay = Overlay()
        self.audio = AudioInput(self.cfg, on_level=self._on_level)
        self.audio.on_device_change = lambda name: self._refresh_ready_status()
        self.stt = Transcriber(self.cfg)
        self.stt.on_stage = self._on_stt_stage      # "Downloading / Loading speech model ..." on the pill + tray
        # Voz <-> Whisper switches (Settings picker, the 1.8 update's stt.pending_engine): engines.py
        self.engines = EngineSwitcher(self.cfg, notify=lambda state, text: self.bridge.toast.emit(state, text),
                                      in_use=self._engine_in_use)
        self.cleaner = Cleaner(self.cfg)
        self.downloads = modeldl.ModelDownloader()     # the default cleanup model is fetched on first start
        self._dl_pct = -1
        # a model picked while its file is still missing is downloaded first (select_cleanup_model): the file being
        # fetched and the cleanup.model_path in use when it started; the config changes only once the file is verified
        self._switch_to = ""
        self._switch_from = ""
        self._offer_delete = ""         # previous model path, offered for deletion once the new model has loaded
        self.pipeline = Pipeline(self.cfg, self.stt, self.cleaner, self.history, self._insert_dictation)
        self.hotkey = HotkeyManager(
            os.environ.get("LOCALFLOW_TEST_HOTKEY") or self.cfg.get("hotkey", "ctrl+alt"),
            self.cfg.get("handsfree_key", "space"),
            on_start=lambda mode="dictate": self._ctl.put(("start", mode)),
            on_stop=lambda: self._ctl.put(("stop", getattr(self.hotkey, "stop_reason", "key release"))),
            on_cancel=lambda why: self._ctl.put(("cancel", why)),
            on_handsfree=lambda: self._ctl.put(("handsfree",)),
            command_hotkey=self._command_spec(), paste_hotkey=self._paste_spec(),
            on_paste=lambda: self._jobs.put(("paste", foreground_hwnd())))
        self.hotkey.set_enabled(bool(self.cfg.get("enabled", True)))
        self._ctl: queue.Queue = queue.Queue()
        self._jobs: queue.Queue = queue.Queue()
        self._rec_id = 0
        self._recording = False
        self._locked = False
        # one lock around "is recording N still on" + its pill update: the recording-pill timer, the controller
        # (stop / cancel / hands-free) and finishing jobs never interleave between the check and the pill call
        self._rec_lock = threading.RLock()
        self._ctx = ("", "")
        self._style = styles.StyleContext()
        self._session: Optional[StreamSession] = None
        self._shutdown = threading.Event()
        self._t_start = 0.0
        self._ui_shown = -1
        self.settings_win = None
        self.history_win = None
        self.updates = None            # update_ui.UpdateController, made in run() (needs the tray)
        self.installing_update = False  # set just before setup starts: no new dictation / meeting recording
        self._meeting_starting = 0      # meeting starts in flight (update_blocker counts them as recordings)
        self._meeting_start_lock = threading.Lock()
        self.tray: Optional[QSystemTrayIcon] = None
        self._cfg_status_prev: dict = {"broken": None, "save_error": None}     # last Config.status() reported
        self._balloon_kind = ""         # which tray message is up ("config" | "update"): routes a click on it
        self._status = "Starting..."
        self._ready = False
        self._fail_status = ""          # tray text of a failed speech-model load ("" = none); kept until a load works
        self._loading_msg = ""          # set while a model (re)load shows the "loading" pill; "" = none showing
        self.last_result: dict = {}
        self.last_text = ""            # last successfully inserted non-empty text (dictation or command) or answer
        self._late: list[tuple] = []   # answers that finished during a newer recording: (when, question, answer, ms, label)
        self._last_card = (0.0, "", "")  # when the last answer card was shown, its question and text
        self._answer_until = 0.0       # monotonic time the overlay answer card hides; toasts wait until then
        self._websearch: Optional[WebSearch] = None     # command_mode.web_search: kept (DuckDuckGo cooldown)
        self._websearch_sig: Optional[tuple] = None
        # command_mode.searxng_discover: a SearXNG server on the user's tailnet, looked for in the background only
        # while web search is on and no searxng_url is set (_sync_search_discovery)
        self.search_finder = tailnet.ServerFinder()
        self._mode = "dictate"         # mode of the current / last recording: dictate | command
        self._target = (0, "", "")     # command mode: (hwnd, exe, title) of the window at key-down
        self._cmd_stop_sent = False
        self._last_ext_hwnd = 0        # last foreground window of another app (tray "Paste last transcript")
        # game mode: one lock serializes every GPU model load/unload (boot, cfg reload, game enter/exit)
        self._gpu_lock = threading.RLock()
        self.game_active = False       # GPU models are (being) unloaded; guarded by _gpu_lock for writes
        self._game_ui = False          # tray shows the game state
        self.watcher = GameWatcher(self.cfg, self._game_enter, self._game_exit)
        self._meeting_on = False
        self._status_icon = "busy"      # last status icon / text (the tray shows "recording" over it)
        self._status_text = "starting"
        self._toasts: list[tuple[str, str]] = []
        self._toast_timer = False
        self._last_audio_dir = ""
        self.transcripts = self._make_transcripts()
        self.autocomplete = self._make_autocomplete()
        # speakers muted while dictating (audio.mute_output_while_dictating); inert unless the real entry point
        # asks for it, so tests never touch real audio devices
        self.outmute = OutputMuter(WinEndpoints() if real_output_mute and os.name == "nt" else None,
                                   is_recording=lambda: self._recording,
                                   max_s=lambda: float(self.cfg.get("audio.max_duration_s", 300) or 300) + 30)
        # spoken command-mode answers (separate GPU process); inert unless the real entry point asks for it
        self.tts = TtsManager(self.cfg, blocked=lambda: self.game_active or not self.cfg.get("enabled", True),
                              inert=not real_tts, wav_out=os.environ.get("LOCALFLOW_TTS_WAV_OUT", ""))
        # learning from the user's fixes after a dictation (learn.py); inert unless the real entry point asks for it,
        # so tests never read real text boxes
        self.learner = EditLearner(self.cfg, inert=not real_learn)

    # ------------------------------------------------------------------ Tab autocomplete
    def _make_autocomplete(self) -> Optional[Autocomplete]:
        """Never fatal: dictation keeps working if the ghost window / autocomplete can't be set up."""
        if QApplication.instance() is None:     # no GUI (tests): a QWidget here would abort the process
            return None
        try:
            from .ghost import GhostOverlay
            self.ghost = GhostOverlay()
            ac = Autocomplete(self.cfg, self, ghost=self.ghost)
            self.hotkey.key_listener = ac
            return ac
        except Exception:
            log.exception("Tab autocomplete unavailable")
            return None

    def ac_blocked(self) -> str:
        """Why autocomplete may not guess right now ('' = it may): paused, game mode, dictation / command running."""
        if not self.cfg.get("enabled", True):
            return "paused"
        if self.game_active:
            return "game mode"
        if self._recording:
            return "busy (recording)"
        if self._fg_rids:
            return f"busy ({len(self._fg_rids)} job(s) running)"
        return ""

    def ac_server(self) -> tuple[bool, str]:
        s = self.cleaner.server
        return bool(s.ready and not s.suspended), s.base_url

    def _ac_cancel(self, why: str) -> None:
        ac = getattr(self, "autocomplete", None)
        if ac is not None:
            ac.cancel(why)

    # ------------------------------------------------------------------ overlay/sound helpers
    def _ov(self, state: str, text: str = "") -> None:
        if self.cfg.get("ui.overlay", True) or state in ("error",):
            self.overlay.set_state(state, text)
        elif state == "hidden":
            self.overlay.set_state("hidden")

    def _newer_recording(self, rid) -> bool:
        """A recording newer than job ``rid`` is on, or was started after it (None = unknown id: only a recording
        that is on right now counts)."""
        return self._recording or (rid is not None and self._rec_id != rid)

    def _rid_toast(self, rid, state: str, text: str) -> None:
        """Toast for a finished dictation, shown even with ui.overlay off. If a newer recording started meanwhile,
        its pill wins: the toast is queued (bridge.toast waits until that recording / job is done)."""
        with self._rec_lock:
            if not self._newer_recording(rid):
                self.overlay.set_state(state, text)
                return
        self.bridge.toast.emit(state, text)

    def _job_ov(self, rid, state: str, text: str = "") -> None:
        """Pill update from a dictation / command job. If a newer recording started meanwhile, its pill wins:
        "hidden" / "processing" are dropped and "error" / "info" wait in the toast queue (bridge.toast)."""
        with self._rec_lock:
            if not self._newer_recording(rid):
                self._ov(state, text)
                return
        if state in ("error", "info"):
            self.bridge.toast.emit(state, text)

    def _insert_dictation(self, text: str, mode: str = "paste", restore: bool = True,
                          restore_delay_ms: int = 300) -> Optional[dict]:
        """Pipeline inserter: insert_text, or (no text box focused, see fieldprobe) copy to the clipboard."""
        return fieldprobe.deliver(text, cfg=self.cfg, insert=insert_text, copy=set_clipboard_text, mode=mode,
                                  restore=restore, restore_delay_ms=restore_delay_ms)

    def _snd(self, name: str) -> None:
        sounds.play(name, self.cfg)

    def _command_spec(self) -> Optional[str]:
        if not self.cfg.get("command_mode.enabled", True):
            return None
        return str(self.cfg.get("command_mode.hotkey", "ctrl+win") or "") or None

    def _paste_spec(self) -> Optional[str]:
        if not self.cfg.get("paste_last.enabled", True):
            return None
        return str(self.cfg.get("paste_last.hotkey", "alt+shift+z") or "") or None

    # foreground gate: exactly one end() per begin(), keyed by recording id (extra _fg_end calls are no-ops)
    def _fg_begin(self, rid: int) -> None:
        with self._fg_lock:
            if rid in self._fg_rids:
                return
            self._fg_rids.add(rid)
        self._ac_cancel("dictation")        # stop a running guess (frees llama slot 1) and hide the ghost
        self.gate.begin()

    def _fg_end(self, rid: Optional[int]) -> None:
        with self._fg_lock:
            if rid not in self._fg_rids:
                return
            self._fg_rids.discard(rid)
        self.gate.end()

    def _on_level(self, lvl: float) -> None:
        if self._recording:
            self.overlay.push_level(lvl)
            if self._mode == "command" and not self._cmd_stop_sent and \
                    time.perf_counter() - self._t_start > float(self.cfg.get("command_mode.max_duration_s", 60)):
                self._cmd_stop_sent = True
                log.warning("max command duration reached")
                self.hotkey.force_idle()
                self._ctl.put(("stop", "max duration"))
            if self.audio.max_samples_hit:
                self.audio.max_samples_hit = False
                log.warning("max recording duration reached")
                self.hotkey.force_idle()
                self._ctl.put(("stop", "max duration"))

    # ------------------------------------------------------------------ controller thread (hotkey events)
    def _controller(self) -> None:
        while not self._shutdown.is_set():
            try:
                ev = self._ctl.get(timeout=0.5)
            except queue.Empty:
                continue
            rid_before, was_rec = self._rec_id, self._recording
            try:
                kind = ev[0]
                if kind == "start":
                    self._do_start(ev[1] if len(ev) > 1 else "dictate")
                elif kind == "handsfree":
                    self._do_handsfree()
                elif kind == "stop":
                    self._do_stop(ev[1] if len(ev) > 1 else "key release")
                elif kind == "cancel":
                    self._do_cancel(ev[1])
            except Exception:
                log.exception("controller error on %s", ev)
                if self._recording:
                    self._log_end(self._rec_id, "error", time.perf_counter() - self._t_start, self._locked)
                self._recording = False
                self.outmute.release()
                try:        # stop capturing too, or the mic buffer keeps growing until the next dictation
                    self._drop_session()
                    self.audio.cancel()
                except Exception:
                    log.debug("cleanup after controller error failed", exc_info=True)
                if was_rec or self._rec_id != rid_before:
                    self._fg_end(self._rec_id)
                    self._ov("error", "Something went wrong, try again")    # the recording is lost: say so
                else:
                    self._ov("hidden")

    def _game_blocks(self) -> bool:
        """True while game mode keeps dictation off (no speech model on purpose)."""
        return self.game_active and (self.cfg.get("game_mode.while_active", "off") != "cpu" or self.stt.model is None)

    def _sync_hotkey(self) -> None:
        """Hotkey hook is switched off while game mode blocks dictation (no beeps / injected keys during a game)."""
        self.hotkey.set_enabled(bool(self.cfg.get("enabled", True)) and not self._game_blocks())

    def _do_start(self, mode: str = "dictate") -> None:
        if self._recording:
            return
        with self._rec_lock:            # a card can't be decided on (_show_card) while the id changes
            self._rec_id += 1
            rid = self._rec_id
        # silence a spoken answer first (and drop answers of older recordings still on their way); the mic
        # pre-roll would hold the voice if it was audible just now
        skip_preroll = self.tts.recording_started(rid)
        self.learner.cancel()           # finish watching the last dictation before anything new is pasted
        self._fg_begin(rid)             # before anything else: background jobs yield the GPU from now on
        # checked after _fg_begin (gate busy): the update sets the flag and then checks update_blocker(), so
        # either it sees this dictation and waits, or this sees the flag and stops
        if self.installing_update:      # LocalFlow is about to quit for an update
            log.info("hotkey ignored: installing an update")
            self.hotkey.force_idle()
            self._fg_end(rid)
            return
        if self._game_blocks():
            # no overlay: it could steal focus / flicker over a fullscreen game
            log.info("hotkey ignored: game mode")
            self.hotkey.force_idle()
            self._snd("error")
            self._fg_end(rid)
            return
        if self.cfg.get("audio.mute_output_while_dictating", True) and not self._meeting_on:
            self.outmute.arm(rid)       # muted in _show_recording, once the hold is confirmed
        self._mode = "command" if mode == "command" else "dictate"
        self._answer_until = 0.0        # the recording pill replaces any answer card
        self._locked = False
        self._t_start = time.perf_counter()
        if self._mode == "command":
            hwnd = foreground_hwnd()
            exe, title = winutil.window_info(hwnd) if hwnd else ("", "")
            self._target = (hwnd, exe, title)
            self._ctx = (exe, title)
            self._cmd_stop_sent = False
            self._begin_audio(skip_preroll)
            self._recording = True
            if self.cfg.get("insert.copy_when_no_field", True):
                fieldprobe.warm()       # a typed result checks for a text box first (_insert_command)
            self._session = None        # commands are short: single pass, no streaming
            log.info("command recording started: app=%s", exe or "?")
            logsetup.text("command recording window title: %r", title[:100])
        else:
            self._ctx = winutil.foreground_info()
            # style is decided from the window the user is dictating INTO, now, not at release
            self._style = styles.resolve(self._ctx[0], self._ctx[1], self.cfg)
            self._begin_audio(skip_preroll)
            self._recording = True
            self._session = self._start_session()
            if self.cfg.get("insert.copy_when_no_field", True):
                fieldprobe.warm()       # UIA thread + the focused app's provider ready before the insert-time check
            log.info("recording started: app=%s style=%s%s", self._ctx[0] or "?", self._style.style,
                     f" (rule: {self._style.rule})" if self._style.rule else "")
            logsetup.text("recording window title: %r", self._ctx[1][:100])
        threading.Timer(0.12, self._show_recording, args=(rid,)).start()

    def _begin_audio(self, skip_preroll: bool = False) -> None:
        if skip_preroll:
            drop = getattr(self.audio, "drop_preroll", None)
            if drop is not None:
                drop()
                log.info("mic pre-roll skipped (a spoken answer was playing)")
        self.audio.begin()

    def _start_session(self) -> Optional[StreamSession]:
        """Chunked transcription while recording (long dictations). Never raises."""
        try:
            if not self.cfg.get("streaming.enabled", True) or not self.stt.ready \
                    or os.environ.get("LOCALFLOW_TEST_WAV"):
                return None
            sess = StreamSession(self.cfg, self.stt, self.cleaner, self._style, self.audio.sample_rate)
            sess.start()
            sess.attach(self.audio)
            return sess
        except Exception:
            log.exception("could not start streaming session - single pass will be used")
            return None

    def _drop_session(self) -> None:
        sess, self._session = self._session, None
        if sess is not None:
            sess.cancel()

    def _style_label(self) -> str:
        return self._style.label if self.cfg.get("auto_style", True) else ""

    def _rec_label(self) -> str:
        if not self.stt.ready and not self.game_active:     # the dictation waits for the model after release
            return "Model loading…"
        return "Command" if self._mode == "command" else self._style_label()

    def _handsfree_label(self) -> str:
        """Locked pill: how to stop it ("Press Ctrl+Alt to stop"). The lock icon already says hands-free."""
        spec = self.cfg.get("command_mode.hotkey", "ctrl+win") if self._mode == "command" else \
            self.cfg.get("hotkey", "ctrl+alt")
        return f"Press {fmt_chord(spec) or 'the hotkey'} to stop"

    def _show_recording(self, rid: int) -> None:
        # only show UI if the user is still holding (not a Ctrl+Alt+<key> shortcut)
        with self._rec_lock:            # _do_stop / _do_cancel can't hide the pill between the check and the show
            if not (self._recording and self._rec_id == rid):
                return
            if self._locked:
                self._ov("handsfree", self._handsfree_label())
            else:
                self._ov("recording", self._rec_label())
            self._ui_shown = rid
        self._snd("start")
        if not self._meeting_on:    # mute only after the start cue had time to play
            self.outmute.engage(rid, delay=0.2 if self.cfg.get("ui.sounds", True) else 0.0)

    # how long the speakers get to come back before a hands-free cue plays (outmute waits at most this long)
    _CUE_UNMUTE_WAIT = 0.4

    def _do_handsfree(self) -> None:
        with self._rec_lock:
            if not self._recording:
                return
            self._locked = True
            rid = self._rec_id
            self._ov("handsfree", self._handsfree_label())
            self._ui_shown = rid
        log.info("hands-free lock on (recording %d)", rid)
        self._lock_cue(rid)

    def _lock_cue(self, rid: int) -> None:
        """The hands-free lock cue. The speakers are usually muted by now (audio.mute_output_while_dictating), so
        unmute them for the cue and mute again right after it."""
        if not self.cfg.get("ui.sounds", True):
            return
        self.outmute.release(wait=self._CUE_UNMUTE_WAIT)
        self._snd("start")
        if self.cfg.get("audio.mute_output_while_dictating", True) and not self._meeting_on \
                and self._recording and self._rec_id == rid:
            self.outmute.arm(rid)
            self.outmute.engage(rid, delay=0.25)

    def _log_end(self, rid: int, how: str, held: float, locked: bool) -> None:
        """One line per recording end (never any dictated text): what the log of a "stuck pill" report shows."""
        if locked:
            log.info("hands-free lock off (recording %d, %s)", rid, how)
        log.info("recording %d ended (%s): mode=%s held=%.2fs locked=%s", rid, how, self._mode, held,
                 "yes" if locked else "no")

    def _do_stop(self, how: str = "key release") -> None:
        """``how``: key release | watchdog resync | lock stop | max duration (logged; "too short" is decided here)."""
        with self._rec_lock:
            if not self._recording:
                return
            self._recording = False
            rid, locked = self._rec_id, self._locked
            t_release = time.perf_counter()
            held = t_release - self._t_start
            short = held < float(self.cfg.get("audio.min_duration_s", 0.3))
            if short:
                self._ov("hidden")
            else:
                self._ov("processing", "Working…" if self._mode == "command" else "")
        self._log_end(rid, "too short" if short else how, held, locked)
        # speakers back on before the stop cue and STT (a locked recording waits a little longer: its end cue
        # is the only feedback that the lock is off)
        self.outmute.release(wait=self._CUE_UNMUTE_WAIT if locked else 0.15)
        if short:
            self._drop_session()
            self.audio.cancel()
            self._fg_end(rid)
            return
        if self._mode == "command":
            audio = self.audio.end()
            self._snd("stop")
            self._jobs.put(("command", rid, audio, self._target, t_release))
            return
        session, self._session = self._session, None
        audio = self.audio.end()
        self._snd("stop")
        self._jobs.put(("dictate", rid, audio, self._ctx, self._style, session, t_release))

    def _do_cancel(self, why: str) -> None:
        """``why``: esc | shortcut | game mode | paused | hotkey-changed."""
        with self._rec_lock:
            if not self._recording:
                return
            self._recording = False
            rid, locked = self._rec_id, self._locked
            if why == "esc":
                self._ov("info", "Cancelled")
            else:
                self._ov("hidden")
        self._log_end(rid, why, time.perf_counter() - self._t_start, locked)
        self.outmute.release(wait=self._CUE_UNMUTE_WAIT if locked else 0.15)
        self._drop_session()
        self.audio.cancel()
        self._fg_end(rid)
        if why == "esc":
            self._snd("cancel")

    # ------------------------------------------------------------------ worker thread (STT -> cleanup -> insert)
    def _worker(self) -> None:
        """One job at a time: ("dictate", rid, audio, ctx, style, session, t_rel), ("command", rid, audio, target,
        t_rel) or ("paste", hwnd). Insertions are serialized here, so they never interleave."""
        while not self._shutdown.is_set():
            try:
                job = self._jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            kind = job[0] if isinstance(job[0], str) else "dictate-legacy"
            try:
                if kind == "dictate":
                    self._run_dictation(*job[1:])
                elif kind == "dictate-legacy":         # (audio, ctx, style, session, t_rel): no gate id
                    self._run_dictation(None, *job)
                elif kind == "command":
                    self._run_command(*job[1:])
                elif kind == "paste":
                    self._run_paste(*job[1:])
                else:
                    log.error("unknown job %r", kind)
                if kind in ("dictate", "dictate-legacy", "command"):
                    self.bridge.toast.emit("update", "")    # finished: maybe "Update available" (_update_notice)
            except Exception:
                log.exception("%s job failed", kind)

    def _wait_stt(self, rid=None) -> bool:
        """Wait (up to 2 min) for the speech model. False = job dropped (overlay already updated)."""
        waited = 0.0
        if not self.stt.ready and not self._game_blocks():
            self._job_ov(rid, "processing", "Loading model…")      # not just dots: say why this one takes longer
        while not self.stt.ready and waited < 120 and not self._shutdown.is_set() and not self._game_blocks() \
                and not (self._fail_status and not self._loading_msg):     # a failed load: nothing to wait for
            time.sleep(0.25)
            waited += 0.25
        if not self.stt.ready and self._game_blocks():
            log.info("dictation dropped: game mode")
            self._job_ov(rid, "hidden")
            return False
        if not self.stt.ready:
            self._job_ov(rid, "error", self._fail_status or "Speech model not ready")
            self._snd("error")
            return False
        return True

    def _run_dictation(self, rid, audio, ctx, sty, session, t_rel) -> None:
        try:
            if not self._wait_stt(rid):
                return
            r = self.pipeline.process(audio, app_exe=ctx[0], app_title=ctx[1], t_release=t_rel,
                                      style_ctx=sty, session=session)
            self.last_result = r
            if r["status"] == "ok":
                if r.get("text"):
                    self.last_text = r["text"]
                if r.get("copy_failed"):        # no text box focused and the clipboard could not be set
                    self._rid_toast(rid, "error", fieldprobe.COPY_FAILED_TOAST)
                    self._snd("error")
                elif r.get("copied"):           # no text box focused: the text is on the clipboard
                    self._rid_toast(rid, "info", fieldprobe.COPIED_TOAST)
                else:
                    self._job_ov(rid, "hidden")
                    if r.get("text"):       # pasted / typed into a text box: watch it for the user's fixes
                        self.learner.watch(r["text"], foreground_hwnd(), ctx[0], ctx[1])
            elif r["status"] == "discard":
                log.info("discarded: %s", r["reason"])
                self._job_ov(rid, "hidden")
            else:
                self._job_ov(rid, "error", "Couldn't insert text")
                self._snd("error")
        except ModelUnloaded:
            log.info("dictation dropped: speech model unloaded (game mode)")
            self._job_ov(rid, "hidden")
        except SpeechUnavailable as e:      # Voz is down and no Whisper on disk: say why; the next one retries Voz
            log.error("dictation failed: %s", e)
            self._job_ov(rid, "error", _speech_error_text(e))
            self._snd("error")
        except Exception:
            log.exception("dictation failed")
            self._job_ov(rid, "error", "Transcription failed")
            self._snd("error")
        finally:
            if session is not None:     # dropped before pipeline.finish (model not ready, error): stop its threads
                try:
                    session.cancel()
                except Exception:
                    log.debug("stream session cancel failed", exc_info=True)
            self._fg_end(rid)

    # ------------------------------------------------------------------ command mode
    def _can_capture(self, exe: str) -> bool:
        """False for apps where Ctrl+C is unsafe/ambiguous (terminals interrupt, editors copy the whole line):
        command mode is generate-only there."""
        apps = self.cfg.get("command_mode.no_capture_apps", []) or []
        return bool(exe) and exe.lower() not in {str(a).lower() for a in apps}

    def _command_failed(self, why: str, instruction: str, exe: str, title: str, dur: float,
                        output: str = "", toast: str = "", rid=None) -> None:
        log.warning("command failed (%s): app=%s instruction %d chars", why, exe or "?", len(instruction))
        logsetup.text("failed command instruction: %r", instruction[:100])
        self._job_ov(rid, "error", toast or f"Command failed: {why}")
        self._snd("error")
        if instruction and self.cfg.get("history.enabled", True):
            try:
                self.history.add(instruction, output or f"[command failed: {why}]", exe, dur, title=title,
                                 style="command")
            except Exception:
                log.exception("history write failed")

    def _run_command(self, rid, audio, target, t_rel) -> None:
        """Command mode: STT the instruction, copy the selection (if any, and if safe), ask the LLM, replace the
        selection / insert at the cursor. Inserts NOTHING on any failure; never inserts the spoken instruction."""
        hwnd, exe, title = target
        dur = len(audio) / 16000.0
        instruction = text = ""
        try:
            if not self._wait_stt(rid):
                return
            cfg = self.cfg
            if dur < float(cfg.get("audio.min_duration_s", 0.3)) or \
                    peak_window_rms(audio) < float(cfg.get("audio.silence_rms", 0.006)):
                log.info("command discarded: silence")
                self._job_ov(rid, "info", "No command heard")
                return
            words = [x for x in (cfg.get("dictionary", {}) or {}).get("words", []) if str(x).strip()]
            res = self.stt.transcribe(normalize(audio), hotwords=words)
            instruction = (res.text or "").strip()
            if instruction and getattr(res, "engine", "") == "voz":
                instruction = vocabfix.fix_vocabulary(instruction, words)
            if not instruction:
                log.info("command discarded: %s", res.dropped or "empty transcript")
                self._job_ov(rid, "info", "No command heard")
                return
            log.info("command: %d chars (app=%s, %.1fs audio, stt %d ms)", len(instruction), exe or "?", dur, res.ms)
            logsetup.text("command instruction: %r", instruction[:150])
            # a calculation asked without a leading question word ("if I split 147 dollars four ways how much does
            # each person pay") is a question too: the card shows the computed result instead of a typed guess; so is
            # a currency conversion ("15 USD to IDR"), which needs a web search for today's rate, and a conversion with
            # no verb ("9'3\" in inches"): the speech model drops the "what is" of a question said fast
            conv = units.convert(instruction)
            if cfg.get("command_mode.answer_questions", True) and \
                    (ask.is_question(instruction) or self._web_question(instruction) or
                     pycalc.calc_question(instruction) or pycalc.currency_question(instruction) or
                     (conv is not None and not conv.typed) or pycalc.bare_conversion(instruction) or
                     units.talk(instruction) == units.WHOLE):
                return self._answer_question(rid, instruction, target, dur, res.ms, t_rel)
            if conv is None and cfg.get("command_mode.answer_questions", True) and units.talk(instruction) == units.HALF:
                # "9 foot 3 inches": half of a conversion. The model would make something up and type it
                return self._command_failed("not sure what was asked", instruction, exe, title, dur, rid=rid,
                                            toast=f"Heard “{instruction.rstrip('.')}”, say it again")
            selection = ""
            if self._can_capture(exe):
                if not wait_modifiers_released(2.0):
                    return self._command_failed("keys still held", instruction, exe, title, dur, rid=rid)
                if foreground_hwnd() != hwnd:
                    return self._command_failed("window changed", instruction, exe, title, dur, rid=rid)
                cst, sel = capture_selection(int(cfg.get("command_mode.capture_timeout_ms", 600)), target_hwnd=hwnd)
                if cst == "window":
                    return self._command_failed("window changed", instruction, exe, title, dur, rid=rid)
                if cst == "busy":
                    return self._command_failed("clipboard busy", instruction, exe, title, dur, rid=rid)
                if cst == "uncertain":
                    return self._command_failed("couldn't read the selection", instruction, exe, title, dur, rid=rid)
                selection = sel if cst == "text" else ""
                log.info("command: selection %s", f"{len(selection)} chars" if selection else "none")
            else:
                log.info("command: %s is generate-only (no selection capture)", exe or "unknown app")
            if conv is not None and not selection:      # worked out exactly, no model needed
                text, info = conv.answer, {"llm": False, "ms": 0, "reason": "", "exact": True}
            else:
                text, info = self.cleaner.command(instruction, selection, exe, on_status=self._status_cb(rid))
            if not text:
                why = info.get("reason") or "no answer"
                return self._command_failed(why, instruction, exe, title, dur, rid=rid,
                                            toast="Select some text first" if why == "nothing selected" else "")
            if foreground_hwnd() != hwnd:
                return self._command_failed("window changed", instruction, exe, title, dur, output=text,
                                            toast="Window changed - result saved to history", rid=rid)
            ins, field = self._insert_command(text, hwnd)
            if not ins.get("ok", True):
                why = {"modifiers held": "keys still held"}.get(ins.get("reason"), ins.get("reason") or "insert failed")
                toast = {"keys still held": "Keys held", "window changed": "Window changed"}.get(why, "Couldn't insert")
                return self._command_failed(why, instruction, exe, title, dur, output=text,
                                            toast=f"{toast} - result saved to history", rid=rid)
            self.last_text = text
            total_ms = int((time.perf_counter() - t_rel) * 1000)
            note = f"  [on selection: {len(selection)} chars]" if selection else ""
            note += _calc_note(info, exact=bool(info.get("exact")))
            try:
                self.history.record_stats(kind="command")
            except Exception:
                log.exception("stats write failed")
            if cfg.get("history.enabled", True):
                try:
                    self.history.add(instruction + note, text, exe, dur, res.ms, info.get("ms", 0), total_ms,
                                     title=title, style="command")
                except Exception:
                    log.exception("history write failed")
            log.info("command done: stt %d ms | llm %d ms | total %d ms | %s -> %d chars", res.ms, info.get("ms", 0),
                     total_ms, exe or "?", len(text))
            logsetup.text("command output: %r", text[:120])
            self._command_done_ui(rid, instruction, text, info, ins, field, bool(selection))
        except ModelUnloaded:
            log.info("command dropped: speech model unloaded (game mode)")
            self._job_ov(rid, "hidden")
        except SpeechUnavailable as e:
            log.error("command failed: %s", e)
            self._command_failed("error: speech engine unavailable", instruction, exe, title, dur, output=text,
                                 toast=_speech_error_text(e), rid=rid)
        except Exception as e:
            log.exception("command failed")
            self._command_failed(f"error: {type(e).__name__}", instruction, exe, title, dur, output=text,
                                 toast="Command failed", rid=rid)
        finally:
            self._fg_end(rid)

    def _insert_command(self, text: str, hwnd: int) -> tuple[dict, str]:
        """Type a command's result like a dictation (no text box focused: copied to the clipboard), but strictly:
        only into ``hwnd`` and never with keys held. Returns (insert info, what the field probe said)."""
        cfg = self.cfg
        seen = []

        def probe(c):
            seen.append(fieldprobe.probe(c))
            return seen[-1]

        def insert(t, **kw):
            return insert_text(t, require_release=True, target_hwnd=hwnd, **kw)
        info = fieldprobe.deliver(text, cfg=cfg, insert=insert, copy=set_clipboard_text, probe_fn=probe,
                                  mode=cfg.get("insert.mode", "paste"),
                                  restore=bool(cfg.get("insert.restore_clipboard", True)),
                                  restore_delay_ms=int(cfg.get("insert.restore_delay_ms", 300))) or {}
        return info, seen[0].kind if seen else fieldprobe.UNKNOWN

    def _command_done_ui(self, rid, instruction: str, text: str, info: dict, ins: dict, field: str,
                         on_selection: bool) -> None:
        """How a finished command ends on screen. It always ends with something: a paste into a window with no text
        box looks exactly like a lost answer, so the pill never just fades out."""
        declined = info.get("calc") == "declined"       # typed from the model's memory: say so
        if ins.get("copied"):
            return self._show_card(rid, instruction, text, CARD_COPIED)
        if info.get("python") or info.get("exact"):     # a short computed result: worth reading twice
            return self._show_card(rid, instruction, text, CARD_TYPED_CALC)
        if field != fieldprobe.FIELD and not on_selection and len(text) <= CARD_TYPED_MAX:      # maybe typed into nothing
            return self._show_card(rid, instruction, text, pycalc.TYPED_NOT_CALCULATED if declined else CARD_TYPED)
        if declined:
            return self._job_ov(rid, "info", pycalc.TYPED_NOT_CALCULATED)
        with self._rec_lock:            # "Typed" is only worth saying right now, not after the next recording
            if not self._newer_recording(rid):
                self._ov("info", CARD_TYPED)

    def _show_card(self, rid, question: str, ans: str, label: str = ANSWER_LABEL, duration_ms: int = 0) -> None:
        """The answer card. When a newer recording has the pill, the card waits and is shown after it
        (_flush_toasts) instead of being dropped."""
        ms = duration_ms or min(15000, 4000 + 50 * len(ans))
        with self._rec_lock:
            if not self._newer_recording(rid):
                self._card_now(question, ans, ms, label)
                return
            self._late.append((time.monotonic(), question, ans, ms, label))
        log.info("answer waits: a new recording is in progress")
        self.bridge.toast.emit("answer", "")

    def _card_now(self, question: str, ans: str, ms: int, label: str) -> None:
        self._answer_until = time.monotonic() + ms / 1000.0     # before the gate is released (finally)
        self._last_card = (time.monotonic(), question, ans)
        if label and label != ANSWER_LABEL:
            self.overlay.show_answer(question, ans, ms, label)
        else:
            self.overlay.show_answer(question, ans, ms)     # shown even with ui.overlay off, like errors

    def _question_selection(self, hwnd: int, exe: str) -> str:
        """Selected text for a question about it ("what does this mean"); "" whenever it can't be read safely.
        Unlike a command, a question is still answered without it."""
        if not self._can_capture(exe):
            return ""
        if not wait_modifiers_released(2.0) or foreground_hwnd() != hwnd:
            return ""
        cst, sel = capture_selection(int(self.cfg.get("command_mode.capture_timeout_ms", 600)), target_hwnd=hwnd)
        return sel if cst == "text" else ""

    def _web_on(self) -> bool:
        return bool(self.cfg.get("command_mode.web_search", False))

    def _web_question(self, instruction: str) -> bool:
        """With web search on, "search ..." / "look up ..." (not about selected text) and "no web <question>" go to
        the answer card too, though is_question() alone would treat them as commands."""
        if not self._web_on():
            return False
        rest, force = webanswer.split_prefix(ask.question_text(instruction))
        if force is True:
            return not ask.references_text(rest)
        return force is False and ask.is_question(rest)

    def _web_searcher(self) -> WebSearch:
        """The app's WebSearch, rebuilt when its settings change (it keeps the DuckDuckGo cooldown between
        questions). No connection is made until a question searches."""
        cfg = self.cfg

        def num(key, default):
            try:
                return float(cfg.get("command_mode." + key, default))
            except (TypeError, ValueError):
                return float(default)
        timeout = max(1.0, min(60.0, num("search_timeout_s", 6.0)))
        sig = (str(cfg.get("command_mode.searxng_url", "") or "").strip(), timeout,
               int(max(200, min(20000, num("search_page_chars", 1500)))))
        if self._websearch is None or sig != self._websearch_sig:
            finder = self.search_finder
            self._websearch = WebSearch(searxng_url=sig[0], timeout_s=timeout,
                                        page_timeout_s=min(timeout, webanswer.PAGE_BUDGET_S), page_chars=sig[2],
                                        discovered=finder.current, on_server_down=finder.report_failure)
            self._websearch_sig = sig
        return self._websearch

    def _search_discovery_on(self) -> bool:
        cfg = self.cfg
        return (self._web_on() and bool(cfg.get("command_mode.searxng_discover", True))
                and not str(cfg.get("command_mode.searxng_url", "") or "").strip())

    def _sync_search_discovery(self) -> None:
        """Start / stop looking for a SearXNG server on the tailnet to match the settings (background thread; off,
        and no request of any kind, while web search is off or a searxng_url is set)."""
        try:
            self.search_finder.configure(
                self._search_discovery_on(),
                self.cfg.get("command_mode.searxng_discover_hosts", list(tailnet.DEFAULT_HOSTS)),
                self.cfg.get("command_mode.searxng_discover_port", tailnet.DEFAULT_PORT))
        except Exception:
            log.exception("search server discovery: configure failed")

    def search_server_status(self) -> dict:
        """Which search server a question would use now (Settings). ``state``: off (web search off) | custom
        (searxng_url set) | manual (discovery off) | looking | found | none; ``name`` / ``host`` when found."""
        if not self._web_on():
            return {"state": "off"}
        url = str(self.cfg.get("command_mode.searxng_url", "") or "").strip()
        if url:
            return {"state": "custom", "url": url}
        if not self.cfg.get("command_mode.searxng_discover", True):
            return {"state": "manual"}
        state, server = self.search_finder.status()
        if state == "found" and server is not None:
            return {"state": "found", "name": server.name, "host": server.host}
        return {"state": "none" if state == "none" else "looking"}

    def _status_cb(self, rid):
        """Pill status callback for a command / question job (calculator and web search texts)."""
        return lambda text: self._job_ov(rid, "processing", text)

    def _answer_question(self, rid, instruction: str, target, dur: float, stt_ms: int, t_rel: float) -> None:
        """Command mode question: answer it in the overlay card (exactly when it is a time span / arithmetic,
        otherwise via the LLM, with a web search first when command_mode.web_search is on and the question needs
        one). Nothing is inserted; the answer becomes last_text so paste-last can insert it."""
        hwnd, exe, title = target
        cfg = self.cfg
        question = ask.question_text(instruction)
        # web on: "search ..." / "look up ..." force a search (sent without the prefix), "no web ..." forbids one
        q, force = webanswer.split_prefix(question) if self._web_on() else (question, None)
        selection = ""
        web = None
        ans = None if force else ask.quick_answer(q, datetime.now())
        quick = bool(ans)       # worked out exactly, no model
        info = {"ms": 0, "llm": False}
        if not ans:
            if ask.references_text(q):          # about the selected text: never searched
                selection = self._question_selection(hwnd, exe)
                log.info("command: question selection %s", f"{len(selection)} chars" if selection else "none")
            elif force is not False and self._web_on():
                # a currency conversion is always searched: the model would answer with a made-up rate
                web = webanswer.WebQuestion(cfg, self.cleaner, self._web_searcher(),
                                            forced=force is True or pycalc.currency_question(q),
                                            on_status=self._status_cb(rid))
            if web is not None:
                ans, info = self.cleaner.answer(q, selection, exe, web=web, on_status=self._status_cb(rid))
            else:
                ans, info = self.cleaner.answer(q, selection, exe, on_status=self._status_cb(rid))
            if not ans:
                why = info.get("reason") or "no answer"
                return self._command_failed(why, instruction, exe, title, dur, toast=f"Couldn't answer: {why}", rid=rid)
        self.last_text = ans
        total_ms = int((time.perf_counter() - t_rel) * 1000)
        note = f"  [answer, on selection: {len(selection)} chars]" if selection else "  [answer]"
        if web is not None and web.searched:
            server = getattr(web, "server", "")
            note = f"  [answer, web: {web.provider or 'search'}" + (f" '{server}' on Tailscale]" if server else "]")
            if web.domains:
                note += f"  [sources: {', '.join(web.domains)}]"
        note += _calc_note(info, exact=quick)
        try:
            self.history.record_stats(kind="command")
        except Exception:
            log.exception("stats write failed")
        if cfg.get("history.enabled", True):
            try:
                self.history.add(instruction + note, ans, exe, dur, stt_ms, info.get("ms", 0), total_ms,
                                 title=title, style="command")
            except Exception:
                log.exception("history write failed")
        log.info("command answer (%s): llm %d ms | total %d ms | %d chars", "llm" if info.get("llm") else "local",
                 info.get("ms", 0), total_ms, len(ans))
        logsetup.text("command answer: %r", ans[:120])
        duration_ms = min(15000, 4000 + 50 * len(ans))
        spoken_s = 0.0 if self._newer_recording(rid) else self._speak_answer(rid, ans)
        if spoken_s > 0:        # keep the card up while the answer is read out
            duration_ms = max(duration_ms, int(spoken_s * 1000) + 2000)
        label = webanswer.answer_label(ANSWER_LABEL, web.domains, ans) if web is not None and web.searched else ""
        if not label or label == ANSWER_LABEL:  # searched: the pill above the card names the sites it came from
            label = _calc_label(info, exact=quick)
        self._show_card(rid, question, ans, label, duration_ms)

    def _speak_answer(self, rid, ans: str) -> float:
        """Read a question's answer aloud (command_mode.speak_answers). Seconds of speech expected, 0 = not spoken."""
        if self._meeting_on:            # never talk over (or into) a meeting recording
            return 0.0
        try:
            return float(self.tts.speak(ans, rid) or 0.0)
        except Exception:
            log.exception("tts: speak failed")
            return 0.0

    # ------------------------------------------------------------------ paste last
    def _run_paste(self, hwnd: int = 0) -> None:
        """Re-insert ``last_text`` into ``hwnd``: the window focused when the hotkey was pressed, or (tray) the
        last app window before the menu opened, focused again first. Nothing is pasted if focus moves away
        before the keystroke goes out. 0 = whatever has focus."""
        text = self.last_text
        if not text:
            self._ov("info", "Nothing to paste yet")
            return
        if hwnd and not focus_window(hwnd):
            self._ov("error", "Couldn't switch back to the window")
            self._snd("error")
            return
        cfg = self.cfg
        ins = insert_text(text, mode=cfg.get("insert.mode", "paste"),
                          restore=bool(cfg.get("insert.restore_clipboard", True)),
                          restore_delay_ms=int(cfg.get("insert.restore_delay_ms", 300)),
                          require_release=True, release_timeout=5.0, target_hwnd=hwnd)
        if not ins.get("ok", True):
            self._ov("error", {"modifiers held": "Release the keys to paste", "window changed": "Window changed",
                               "clipboard busy": "Clipboard busy"}.get(ins.get("reason"), "Couldn't paste"))
            self._snd("error")
            return
        log.info("pasted last transcript (%d chars)", len(text))

    def paste_last(self) -> None:
        """Tray: switch back to the window that was active before the menu opened and paste there."""
        self._jobs.put(("paste", self._last_ext_hwnd))

    def copy_last(self) -> None:
        if not self.last_text:
            self._ov("info", "Nothing to copy yet")
            return
        QApplication.clipboard().setText(self.last_text)
        self._ov("info", "Copied last transcript")

    def _track_foreground(self) -> None:
        """Main-thread timer: remember the last window of another app (the tray menu steals focus)."""
        try:
            h = foreground_hwnd()
            if h and h != self._last_ext_hwnd and is_external_target(h):
                self._last_ext_hwnd = h
        except Exception:
            pass

    # ------------------------------------------------------------------ transcripts / meetings
    def _transcripts_paused(self) -> bool:
        """Background transcript jobs hold while game mode is on, while the speech model is not loaded, and while
        it runs on the CPU fallback (a speech model the user configured for the CPU is fine)."""
        if self.game_active or not self.stt.ready or self._voz_down():     # Voz down: the next dictation retries it
            return True
        if getattr(self.stt, "engine", "whisper") == "voz":
            return False
        return self.stt.device != str(self.cfg.get("stt.device", "cuda") or "cuda")

    def _make_transcripts(self):
        """The transcripts service (file transcription, meeting recorder, AI notes), or None if it can't start:
        dictation keeps working either way."""
        if TranscriptService is None:
            log.error("transcripts unavailable: %s", _TR_IMPORT_ERROR)
            return None
        b = self.bridge
        try:
            return TranscriptService(
                self.cfg, self.stt, self.cleaner, self.gate, is_paused=self._transcripts_paused,
                request_extra_fn=self.cleaner._request_overrides,
                on_progress=b.tr_progress.emit, on_done=b.tr_done.emit,
                on_meeting=b.meeting_state.emit, on_levels=b.meeting_levels.emit)
        except Exception:
            log.exception("transcripts unavailable: service failed to start")
            return None

    def _recover_transcripts(self) -> None:
        try:
            ids = self.transcripts.recover()
            resumed = bool(self.cfg.get("transcripts.auto_resume", True))
            log.info("transcripts: recovery done (%d interrupted job(s)%s)", len(ids),
                     ", resumed" if ids and resumed else "")
        except Exception:
            log.exception("transcripts: recovery failed")

    @property
    def meeting_recording(self) -> bool:
        return bool(self.transcripts and self.transcripts.recorder.recording)

    def transcript_styles(self) -> list[str]:
        """Style choices for transcripts: "raw" (no AI cleanup) first, then the configured style names."""
        names = list((self.cfg.get("styles", {}) or {}).keys()) or list(styles.DEFAULT_STYLES)
        return ["raw"] + [n for n in names if n != "raw"]

    def start_meeting(self) -> bool:
        """Start the meeting recorder (any thread; blocks while the audio streams open). Errors -> toast."""
        if self.transcripts is None:
            self.bridge.toast.emit("error", "Meeting recording unavailable - see log")
            return False
        with self._meeting_start_lock:  # counted before the flag check, like _do_start's gate (see there)
            self._meeting_starting += 1
        try:
            return self._start_meeting()
        finally:
            with self._meeting_start_lock:
                self._meeting_starting -= 1

    def _start_meeting(self) -> bool:
        if self.installing_update:
            self.bridge.toast.emit("error", "LocalFlow is closing to install an update")
            return False
        try:
            st = self.transcripts.start_meeting()
            log.info("meeting recording started: %s", st.get("dir"))
            return True
        except RecorderError as e:
            log.warning("meeting recording failed to start: %s", e)
            self.bridge.toast.emit("error", str(e) or "Couldn't start recording")
        except Exception as e:
            log.exception("meeting recording failed to start")
            self.bridge.toast.emit("error", f"Couldn't start recording ({type(e).__name__})")
        return False

    def stop_meeting(self) -> Optional[int]:
        """Stop the meeting recorder and queue its transcription (any thread). Returns the transcript id."""
        if self.transcripts is None:
            return None
        try:
            tid = self.transcripts.stop_meeting()
        except Exception:
            log.exception("stopping the meeting recording failed")
            self.bridge.toast.emit("error", "Couldn't stop the recording - see log")
            return None
        log.info("meeting recording stopped (transcript %s)", tid)
        if tid is not None:
            self.bridge.toast.emit("info", "Meeting saved - transcribing")
        return tid

    def toggle_meeting(self) -> None:
        """Tray: start / stop the meeting recording off the UI thread."""
        fn = self.stop_meeting if self.meeting_recording else self.start_meeting
        threading.Thread(target=fn, name="meeting-ctl", daemon=True).start()

    def import_audio_file(self, path: str, style: Optional[str] = None) -> Optional[int]:
        """Queue an audio/video file for transcription (any thread). Returns the transcript id; errors -> toast."""
        if self.transcripts is None:
            self.bridge.toast.emit("error", "Transcription unavailable - see log")
            return None
        name = os.path.basename(path)
        try:
            tid = self.transcripts.import_file(path, style)
        except FileNotFoundError:
            self.bridge.toast.emit("error", f"File not found: {name}")
            return None
        except JobError as e:
            self.bridge.toast.emit("error", str(e))
            return None
        except Exception as e:
            log.error("import_file failed: %s", logsetup.exc_brief(e))
            logsetup.text("import_file failed for %s", path, exc_info=True)
            self.bridge.toast.emit("error", f"Couldn't open {name} ({type(e).__name__})")
            return None
        log.info("transcript %s queued (style=%s)", tid, style)
        logsetup.text("transcript %s file: %s", tid, path)
        self.bridge.toast.emit("info", f"Queued for transcription: {name}")
        return tid

    def transcribe_file_dialog(self, parent=None) -> None:
        """Main thread: pick a file + style, then queue it (the import runs off the UI thread)."""
        if self.transcripts is None:
            self._notify("error", "Transcription unavailable - see log")
            return
        flt = "Audio / video (" + " ".join(f"*.{e}" for e in AUDIO_EXTS.split()) + ");;All files (*)"
        path, _ = QFileDialog.getOpenFileName(parent, "Transcribe audio file", self._last_audio_dir, flt)
        if not path:
            return
        self._last_audio_dir = os.path.dirname(path)
        choices = self.transcript_styles()
        default = str(self.cfg.get("transcripts.file_style", "raw") or "raw")
        style, ok = QInputDialog.getItem(parent, "Transcribe audio file", "Style (raw = no AI cleanup):", choices,
                                         choices.index(default) if default in choices else 0, False)
        if not ok or not style:
            return
        threading.Thread(target=self.import_audio_file, args=(path, style), name="transcript-import",
                         daemon=True).start()

    def ask_ai(self, tid: int, preset: str, prompt: Optional[str] = None):
        """AI note on a transcript (summary | bullets | key_points | action_items | custom + prompt). Returns the
        jobs.AskHandle (``cancel()``); results arrive on bridge.ask_partial / ask_status / ask_done with it."""
        if self.transcripts is None:
            return None
        b = self.bridge
        holder: dict = {}
        known = threading.Event()

        def h():
            known.wait(2.0)             # callbacks can fire before ask() has returned the handle
            return holder.get("h")
        handle = self.transcripts.ask(tid, preset, prompt,
                                      on_partial=lambda t: b.ask_partial.emit(h(), t),
                                      on_status=lambda m: b.ask_status.emit(h(), m),
                                      on_done=lambda row, err: b.ask_done.emit(h(), row, err))
        holder["h"] = handle
        known.set()
        return handle

    # main-thread handlers for the service signals
    def _on_tr_done(self, tid: int, status: str) -> None:
        if status not in ("done", "failed") or self.transcripts is None:
            return
        try:
            row = self.transcripts.get(tid) or {}
        except Exception:
            row = {}
        title = row.get("title") or f"transcript {tid}"
        if status == "done":
            self._notify("info", f"Transcript ready: {title}" + (" (basic cleanup)" if row.get("error") else ""))
        else:
            self._notify("error", f"Transcript failed: {title}")

    def _on_meeting_state(self, st: dict) -> None:
        was = self._meeting_on
        self._meeting_on = bool(st.get("recording"))
        if self._meeting_on and not was:    # a meeting recording needs the call audio: unmute right away
            self.outmute.release(wait=0)
            self.tts.stop("meeting recording")
        self._apply_tray()
        reason = st.get("stop_reason") or ""
        if was and not self._meeting_on and reason:     # stopped by itself (max length, low disk, write error)
            log.warning("meeting recording auto-stopped: %s", reason)
            self._notify("info" if "maximum" in reason else "error", f"Recording stopped: {reason}")

    def _notify(self, state: str, text: str) -> None:
        """Main thread: overlay toast for background events. Waits while a dictation / command is in progress
        (it would replace the recording pill); skipped in game mode (no overlay over a game)."""
        if state == "update":
            self._update_notice()
            return
        if state == "answer":           # an answer finished during a newer recording (_show_card)
            self._flush_toasts()
            return
        log.info("notify (%s)", state)
        logsetup.text("notify: %s", text)
        self._toasts.append((state, text))
        self._flush_toasts()

    def _update_notice(self, until: float = 0.0) -> None:
        """Main thread, after a dictation / command finished: "Update 1.5.0 available - click to view" on the pill
        when update_ui says it is due (pending update, not skipped, checks on, not shown in the last 4 h). Only on
        a free pill: same rules as _flush_toasts, and any toast (an error above all) goes first. A short info pill
        ("Copied to clipboard") is waited out for up to UPDATE_NOTICE_WAIT_S; otherwise it waits for the next one."""
        upd = self.updates
        if upd is None or not self.cfg.get("ui.overlay", True) or self._game_ui:
            return
        text = upd.notice_text()
        if not text or self._recording or self.gate.busy() or self._toasts or self._late or \
                self._answer_until > time.monotonic():
            return
        cur = getattr(self.overlay, "current_state", None)
        shown = cur() if cur is not None else "hidden"
        if shown != "hidden":
            until = until or time.monotonic() + UPDATE_NOTICE_WAIT_S
            if shown == "info" and time.monotonic() < until:
                QTimer.singleShot(500, lambda: self._update_notice(until))
            return
        upd.notice_shown()
        self.overlay.set_state("update", text)

    def _hovered(self) -> bool:
        """The mouse keeps an answer / error on screen (or just left it)."""
        f = getattr(self.overlay, "hover_held", None)
        return bool(f is not None and f() is True)

    def _flush_later(self, ms: int) -> None:
        if not self._toast_timer:
            self._toast_timer = True

            def again():
                self._toast_timer = False
                self._flush_toasts()
            QTimer.singleShot(ms, again)

    def _flush_toasts(self) -> None:
        if not (self._toasts or self._late):
            return
        if self._game_ui:
            self._toasts.clear()
            self._late.clear()
            return
        left = self._answer_until - time.monotonic()        # an answer card is showing: let it finish first
        if self._recording or self.gate.busy() or left > 0:
            busy = self._recording or self.gate.busy()
            return self._flush_later(1000 if busy else int(left * 1000) + 250)
        cur = getattr(self.overlay, "current_state", None)
        shown = cur() if cur is not None else "hidden"
        if shown == "answer" or (shown == "error" and self._hovered()):
            return self._flush_later(300)       # its time is up but the mouse is over it: it stays until that leaves
        if self._late:
            # the newer job's own result ("Couldn't answer: ...", "Typed") is still up: it goes away by itself
            if shown in ("error", "info"):
                return self._flush_later(300)
            with self._rec_lock:        # re-checked: a recording may have started since (its pill comes after this card)
                while self._late and not (self._recording or self.gate.busy()):
                    at, question, ans, ms, label = self._late.pop(0)
                    if self._last_card[1:] == (question, ans) and self._last_card[0] > at:
                        continue        # asked again and already answered
                    if time.monotonic() - at > LATE_CARD_S:
                        saved = self.cfg.get("history.enabled", True)
                        self._toasts.append(("info", LATE_TOAST if saved else LATE_TOAST_OFF))    # too old for a card
                        continue
                    self._card_now(question, ans, ms, label)
                    return self._flush_later(ms + 250)
                if self._late:
                    return self._flush_later(1000)
        if not self._toasts:
            return
        # one pill at a time: the latest error wins over any info (an error must not be hidden by a later success)
        errors = [t for t in self._toasts if t[0] == "error"]
        state, text = errors[-1] if errors else self._toasts[-1]
        forced = text == fieldprobe.COPIED_TOAST        # dictation copied (no text box): shown even with ui.overlay off
        if len(self._toasts) > 1:
            text = f"{text} (+{len(self._toasts) - 1} more)"
        self._toasts.clear()
        if forced:
            self.overlay.set_state(state, text)
        else:
            self._ov(state, text)

    # ------------------------------------------------------------------ boot
    def _boot(self) -> None:
        try:
            self.audio.start()
            with self._gpu_lock:
                if self.game_active:        # game already running at startup: keep the GPU free
                    self.cleaner.server.suspended = True
                    self._game_ui = True
                    self._load_game_cpu_model()
                    self._sync_hotkey()
                    self._ready = True
                    self._set_status(self._game_text(), "game")
                    log.info("READY (game mode): stt=%s/%s", self.stt.model_name, self.stt.device)
                    return
                # llama-server is a separate process: start it now so it loads alongside Whisper instead of after it
                # (a cleanup model that still has to be downloaded starts after the speech model, as before)
                downloading = bool(self.cfg.get("cleanup.enabled", True)) and \
                    self._missing_download(self.cfg.get("cleanup.model_path", "")) is not None
                if not downloading:
                    self.cleaner.start()
                self._show_loading("Loading speech model...")
                self.stt.load()
                try:   # load the VAD used for chunked transcription now, not on the first long dictation
                    from faster_whisper.vad import get_vad_model
                    get_vad_model()
                except Exception:
                    log.exception("VAD preload failed")
                if downloading and not self._ensure_cleanup_model():    # download: its completion starts the server
                    self.cleaner.start()
                dev, mname, comp = self.stt.device, self.stt.model_name, self.stt.compute
            mic = self.audio.device_name
            self._ready = True
            if not self.game_active:        # a game may have started while the models were loading
                self._set_status(*self._ready_status())
                if self._voz_down():
                    self._end_loading("error", f"Speech engine unavailable: {_speech_error_text(self.stt.error)}",
                                      force=True)
                elif self._cpu_fallback():
                    self._end_loading("error", "GPU unavailable - using CPU")
                else:
                    self._end_loading("info", f"Ready - hold {self._hotkey_name()} to dictate")
            log.info("READY: stt=%s/%s/%s mic=%s", mname, dev, comp, mic)
            if not self.game_active:        # spoken answers: after the dictation models, never under a game
                self.tts.start()
                self._start_pending_switch()
        except Exception:
            log.exception("boot failed")
            self._fail_status = "Startup failed - see log"
            self._set_status(self._fail_status, "error")
            self._end_loading("error", "LocalFlow failed to start - see log", force=True)

    # ------------------------------------------------------------------ game mode
    def _game_text(self) -> str:
        if self.cfg.get("game_mode.while_active", "off") == "cpu":
            return "Game mode: GPU models unloaded (dictation on CPU)"
        return "Game mode: GPU models unloaded"

    def _load_game_cpu_model(self) -> None:
        if self.cfg.get("game_mode.while_active", "off") != "cpu":
            return
        try:
            if engine_of(self.cfg) == "voz":        # Voz on the CPU (its Whisper fallback may not be on disk)
                self.stt.load(strict=True, engine="voz", voz_ep="cpu")
            else:
                self.stt.load(strict=True, device="cpu", compute="int8",
                              name=self.cfg.get("stt.cpu_fallback_model", "small.en"), cpu_threads=4)
        except Exception:
            log.exception("game mode: CPU speech model failed to load - dictation stays off")

    def _game_enter(self) -> None:
        with self._gpu_lock:
            t0 = time.perf_counter()
            self.game_active = True
            self._game_ui = True
            if self._loading_msg:           # game came back mid-reload: never leave the loading pill over it
                self._loading_msg = ""
                self._ov("hidden")
            self.outmute.release(wait=0)
            self.tts.shutdown("game mode")      # frees its GPU memory (kills the server process)
            if self._recording:
                self.hotkey.force_idle()
                self._ctl.put(("cancel", "game mode"))
            self.cleaner.suspend()
            self.stt.unload()
            self._sync_hotkey()         # hook off right away in "off" mode (CPU load below can take seconds)
            self._load_game_cpu_model()
            self._sync_hotkey()
            self._set_status(self._game_text(), "game")
            log.info("game mode ON: GPU models unloaded in %.1fs", time.perf_counter() - t0)

    def _game_back(self) -> bool:
        """The game came back while we were reloading: unload again instead of loading under it."""
        if not self.watcher.game_running() or not self.cfg.get("game_mode.enabled", True):
            return False
        log.info("game mode: game relaunched during reload - staying in game mode")
        self.watcher.active = True
        self._game_enter()
        return True

    def _game_exit(self) -> None:
        with self._gpu_lock:
            if not self.game_active:
                return
            t0 = time.perf_counter()
            self._game_ui = False
            if self.watcher.game_running():     # game mode turned off by hand mid-game: no pill over the game
                self._set_status("Reloading models after game...", "busy")
            else:
                self._show_loading("Reloading models after game...")
            loaded = False
            delays = (5, 10, 20, 40)
            loading = engine_of(self.cfg)       # an engine switch is told only about a load of its own engine
            for i in range(len(delays) + 1):
                if self._game_back():
                    return
                try:
                    self.stt.load(strict=True)
                    loaded = True
                    break
                except Exception as e:
                    log.warning("game mode: GPU speech load failed (%s: %s) attempt %d/%d", type(e).__name__, e,
                                i + 1, len(delays) + 1)
                    if i < len(delays) and self._shutdown.wait(delays[i]):
                        return
            if self._game_back():
                return
            try:
                if not loaded:
                    log.error("game mode: GPU speech model never loaded - falling back to CPU")
                    # a switch committed during the game must not download a CPU model here: like _reload_stt, it
                    # only uses what is on disk
                    self.stt.load(local_only=bool(self.engines.committed_to()))
                try:
                    from faster_whisper.vad import get_vad_model
                    get_vad_model()
                except Exception:
                    log.exception("VAD preload failed")
                if self._ensure_cleanup_model():
                    self.cleaner.server.suspended = False   # model still downloading: its completion starts it
                else:
                    self.cleaner.resume()
            except Exception:
                log.exception("game mode: reload after game failed")
            finally:
                self.game_active = False        # never leave the hotkey dead, whatever failed above
                self._sync_hotkey()
            self.tts.start()                    # spoken answers come back last (after speech + cleanup models)
            self._report_switch(loading)        # an engine switch committed during the game was applied just now
            if not self.stt.ready:
                self._fail_status = "Speech model failed to load - see log"
                self._set_status(self._fail_status, "error")
                if not self.watcher.game_running():
                    self._end_loading("error", "Speech model failed to load - see log", force=True)
                return
            self._set_status(*self._ready_status())
            if not self.watcher.game_running():     # disabled by hand while the game still runs: no toast over it
                self._end_loading("info", "Game closed - models reloaded")
            log.info("game mode OFF: models reloaded in %.1fs (stt=%s)", time.perf_counter() - t0, self.stt.device)
        self._start_pending_switch()            # the update's switch waits while a game runs at start

    # ------------------------------------------------------------------ status (tray tooltip + startup pill)
    def _hotkey_name(self) -> str:
        return fmt_chord(self.cfg.get("hotkey", "ctrl+alt")) or "the hotkey"

    def _cpu_fallback(self) -> bool:
        """Speech model runs on the CPU although the config asks for the GPU."""
        if getattr(self.stt, "engine", "whisper") == "voz":
            return False        # Voz picks its own provider (DirectML / WebGPU / CPU); not a fallback
        return self.stt.device != "cuda" and str(self.cfg.get("stt.device", "cuda")) != "cpu"

    def _ready_status(self) -> tuple[str, str]:
        """Tray status (text, icon) built from what is really loaded right now."""
        if not self.stt.ready:
            return (self._fail_status, "error") if self._fail_status else ("Loading speech model...", "busy")
        self._fail_status = ""
        mic = getattr(self.audio, "device_name", "?")
        if self._voz_down():
            return (f"Speech engine unavailable (retries on next dictation) - mic: {mic}", "error")
        where = "GPU" if self.stt.device == "cuda" else ("CPU (fallback)" if self._cpu_fallback() else "CPU")
        model = getattr(self.stt, "model_name", "?")
        if getattr(self.stt, "engine", "whisper") == "voz":
            model = "Voz"
            where = {"dml": "GPU (DirectML)", "webgpu": "GPU (WebGPU)", "cpu": "CPU"}.get(self.stt.compute,
                                                                                        self.stt.compute)
        return (f"Ready - {model} on {where} - mic: {mic}",
                "error" if self._cpu_fallback() else "ready")

    def _voz_down(self) -> bool:
        """Voz is the engine in use but its sidecar is not running after a failed start (no Whisper on disk)."""
        stt = self.stt
        model = getattr(stt, "model", None)
        if getattr(stt, "engine", "") != "voz" or model is None:
            return False
        try:
            return not model.alive() and str(getattr(stt, "error", "") or "").startswith("Voz:")
        except Exception:
            return False

    def _refresh_ready_status(self) -> None:
        """Mic / pause changes: rebuild the tray status instead of claiming "Ready" while a model still loads.
        Never raises: the callers (config apply, mic hot-plug) must go on with their other work."""
        try:
            if self._game_ui:
                self._set_status(self._game_text(), "game")
            elif self.stt.ready or not self._loading_msg:
                self._set_status(*self._ready_status())
        except Exception:
            log.exception("status refresh failed")

    def _overlay_free(self) -> bool:
        return not (self._recording or self.gate.busy() or self._game_ui or self._late or
                    self._answer_until > time.monotonic() or self._hovered())   # a loading pill must not wipe an answer

    def _show_loading(self, text: str) -> None:
        """Model (re)load starts: tray status + a "loading" pill that stays until _end_loading. A running dictation
        keeps its own pill (its processing pill says "Loading model…" if it has to wait)."""
        self._set_status(text, "busy")
        self._loading_msg = text
        if self._overlay_free():
            self._ov("loading", text.replace("...", "…"))

    def _on_stt_stage(self, text: str) -> None:
        """Transcriber.load callback: download vs load from disk (only while a loading pill is up)."""
        if self._loading_msg and not self._game_ui:
            self._show_loading(text)

    def _end_loading(self, state: str, text: str, force: bool = False) -> None:
        """Replace the loading pill with a short result toast. Skipped while a dictation owns the pill (the
        dictation result says enough), except errors (``force``), which wait in the toast queue instead."""
        self._loading_msg = ""
        if force:
            self.bridge.toast.emit(state, text)
        elif self._overlay_free():
            self._ov(state, text)

    def _set_status(self, text: str, icon: str) -> None:
        if self._game_ui and icon != "paused":
            text, icon = self._game_text(), "game"
        self._status = text
        self.bridge.status.emit(text, icon if self.cfg.get("enabled", True) else "paused")

    # ------------------------------------------------------------------ config changes
    def _on_config_change(self, old: dict, new: dict) -> None:
        def ch(*path):
            def g(d):
                for p in path:
                    d = d.get(p, {}) if isinstance(d, dict) else {}
                return d
            return g(old) != g(new)
        # model_reasoning restarts llama-server only when the budget of the configured model changes (editing the
        # budget while reasoning is off, or another model's entry, needs no reload)
        ch.reasoning_launch_changed = _reasoning_budget_in(old) != _reasoning_budget_in(new)
        ch.engine_changed = _stt_engine(old) != _stt_engine(new)
        threading.Thread(target=self._apply_config, args=(ch,), daemon=True, name="cfg-apply").start()

    def _apply_config(self, ch) -> None:
        try:
            if ch("log"):
                logsetup.set_include_text(bool(self.cfg.get("log.include_text", False)))
            if ch("command_mode"):
                self._sync_search_discovery()
            if ch("hotkey"):
                self.hotkey.set_hotkey(self.cfg.get("hotkey"))
            if ch("command_mode", "enabled") or ch("command_mode", "hotkey"):
                self.hotkey.set_command_hotkey(self._command_spec())
            if ch("autocomplete") and getattr(self, "autocomplete", None) is not None:
                self.autocomplete.apply_config()
            if ch("paste_last"):
                self.hotkey.set_paste_hotkey(self._paste_spec())
            if ch("history", "max_entries") or ch("history", "retention_days"):
                self.history.set_limits(int(self.cfg.get("history.max_entries", 5000)),
                                        float(self.cfg.get("history.retention_days", 0) or 0))
            if ch("handsfree_key"):
                self.hotkey.set_handsfree_key(self.cfg.get("handsfree_key", "space"))
            if ch("enabled"):
                en = bool(self.cfg.get("enabled"))
                self._sync_hotkey()
                if en:
                    self._refresh_ready_status()
                else:
                    self._set_status("Paused", "paused")
                self._ov("info", "Resumed" if en else "Paused")
                if not en:
                    self.tts.shutdown("paused")
            if ch("enabled") or any(ch("command_mode", k) for k in ("speak_answers", "enabled", "answer_questions")):
                if self.tts.enabled() and self._ready and not self.game_active and self.cfg.get("enabled", True):
                    self.tts.start()
                elif not self.tts.enabled():
                    self.tts.shutdown("spoken answers off")
            if ch("mic") or ch("audio", "keep_open"):
                self.audio.reopen()
                self._refresh_ready_status()
            if ch("stt", "model") or ch("stt", "device") or ch("stt", "compute_type") or ch("stt", "voz_ep") \
                    or getattr(ch, "engine_changed", False):
                with self._gpu_lock:
                    if self.game_active:
                        # deferred: _game_exit loads from the then-current config
                        log.info("stt config changed during game mode - applied when the game closes")
                    else:
                        self._reload_stt(ch)
            if ch("game_mode", "while_active"):
                with self._gpu_lock:
                    if self.game_active:
                        if self.cfg.get("game_mode.while_active", "off") == "cpu":
                            self._load_game_cpu_model()
                        else:
                            self.stt.unload()
                            self._sync_hotkey()
                        self._sync_hotkey()
                        self._set_status(self._game_text(), "game")
            if any(ch("cleanup", k) for k in ("model_path", "model_args", "server_exe", "gpu_layers", "ctx")) or \
                    (ch("cleanup", "model_reasoning") and getattr(ch, "reasoning_launch_changed", True)):
                self._apply_cleanup_model()
            if ch("cleanup", "enabled") and self.cfg.get("cleanup.enabled"):
                if not self._ensure_cleanup_model():
                    self.cleaner.start()
            if ch("ui", "sound_volume"):
                sounds.ensure_sounds(float(self.cfg.get("ui.sound_volume", 0.25)))
        except Exception:
            log.exception("applying config failed")

    # ------------------------------------------------------------------ speech engine reload / switch
    def _engine_in_use(self, engine: str) -> bool:
        """``engine`` is loaded and working (a Voz client that failed to start does not count)."""
        stt = self.stt
        model = getattr(stt, "model", None)
        if not stt.ready or model is None or getattr(stt, "engine", "") != engine:
            return False
        return engine != "voz" or bool(getattr(model, "alive", lambda: True)())

    def _reload_stt(self, ch) -> None:
        """stt config changed (_gpu_lock held, not in game mode). An engine change unloads the old engine first,
        then loads the new one; if that fails the old one comes back. A switch committed by engines.py is told how it
        went (it deletes the old model only after a load that worked)."""
        want = engine_of(self.cfg)
        committed = self.engines.committed_to()
        if committed != want:
            committed = ""      # a reload for something else (or read before the commit): the commit's own reload reports
        engine_changed = bool(getattr(ch, "engine_changed", False))
        only_engine = engine_changed and not any(ch("stt", k) for k in ("model", "device", "compute_type", "voz_ep"))
        if only_engine and self._engine_in_use(want):
            # e.g. a failed switch put stt.engine back to the engine that is still loaded
            log.info("stt.engine %s is already in use - no reload", want)
            if committed:
                self.engines.reload_done(want, True)
            self.engines.settle()
            self._set_status(*self._ready_status())
            return
        prev = getattr(self.stt, "engine", "") if getattr(self.stt, "model", None) is not None else ""
        self.stt.ready = False
        self._show_loading(f"Switching to {ENGINE_NAMES.get(want, want)}..." if engine_changed
                           else "Loading speech model...")
        err = ""
        try:
            if engine_changed and getattr(self.stt, "model", None) is not None:
                self.stt.unload()           # the old engine leaves first: never both in GPU memory
            self.stt.load(local_only=bool(committed))
        except Exception as e:
            log.exception("speech model reload failed")
            err = f"{type(e).__name__}: {e}"
        ok = self._engine_in_use(want)
        if engine_changed and not ok:
            err = err or str(self.stt.error or "") or f"{ENGINE_NAMES.get(want, want)} did not load"
            if committed:
                self.engines.reload_done(getattr(self.stt, "engine", ""), False, err)   # config back to prev
            if prev and prev != want and not self._engine_in_use(prev):
                log.warning("speech engine %s did not load (%s) - back to %s", want, err, prev)
                try:
                    self.stt.load(engine=prev, local_only=True)
                except Exception:
                    log.exception("loading %s again failed", prev)
        elif committed:
            self.engines.reload_done(want, ok, err)
        self.engines.settle()
        if not self.stt.ready:
            # without this the tray stayed on "Reloading..." and dictation said "not ready" for 2 min
            self._fail_status = "Speech model failed to load - see log"
            self._set_status(self._fail_status, "error")
            self._end_loading("error", "Speech model failed to load - see log", force=True)
            return
        self._set_status(*self._ready_status())
        if engine_changed and not ok:
            if committed:
                self._end_loading("hidden", "")     # the switch's own message says what happened
            else:
                self._end_loading("error", f"{ENGINE_NAMES.get(want, want)} did not load - using "
                                  f"{ENGINE_NAMES.get(self.stt.engine, self.stt.engine)}", force=True)
        elif self._voz_down():
            self._end_loading("error", f"Speech engine unavailable: {_speech_error_text(self.stt.error)}",
                              force=True)
        elif self._cpu_fallback():
            self._end_loading("error", "GPU unavailable - using CPU")
        elif engine_changed:
            self._end_loading("info", f"Now using {ENGINE_NAMES.get(want, want)} for speech recognition")
        else:
            self._end_loading("info", f"Speech model: {self.stt.model_name}")

    def _report_switch(self, loaded_for: str) -> None:
        """After game mode's reload: tell a switch committed during the game whether its engine loaded. Only when
        that reload was for the switch's engine: a commit that landed during the reload gets its own reload next."""
        committed = self.engines.committed_to()
        if committed and committed == loaded_for:
            ok = self._engine_in_use(committed)
            self.engines.reload_done(getattr(self.stt, "engine", ""), ok,
                                     "" if ok else str(self.stt.error or "it did not load"))
        self.engines.settle()

    def _start_pending_switch(self) -> None:
        try:
            self.engines.start_pending(is_game=self.game_active)
        except Exception:
            log.exception("starting the pending engine switch failed")

    def switch_engine(self, target: str) -> str:
        """Settings picker: start a switch to ``target`` ("" = started or nothing to do, else why not)."""
        return self.engines.switch_to(target)

    def _apply_cleanup_model(self, background: bool = False) -> None:
        """Cleanup model (or its launch settings) changed: restart llama-server with it. Dictations meanwhile
        fall back to the basic regex cleanup. A failed load stays failed (no silent switch back).
        A downloadable model (modeldl.REGISTRY) that is not in models/ yet is downloaded first; a server running
        the previous model keeps serving until the download finishes and this runs again.
        ``background``: not started by the user (a download finished) - toasts wait for a running dictation."""
        say = self.bridge.toast.emit if background else self._ov
        name = model_display_name(self.cfg.get("cleanup.model_path", ""))
        with self._gpu_lock:
            # a finished switch (_finish_switch) offers to delete the old file once this load works; taken here, before
            # the early returns, so a load deferred to game mode's end or skipped (AI cleanup off) asks nothing
            old, self._offer_delete = getattr(self, "_offer_delete", ""), ""
            if self._shutdown.is_set():     # quitting: never (re)start llama-server after cleaner.shutdown()
                return
            if self.game_active:
                log.info("cleanup model changed during game mode - %s loads when the game closes", name)
                return
            if not self.cfg.get("cleanup.enabled", True):
                self.cleaner.restart()      # just stops a server running the old model
                self._set_status(f"Cleanup model set to {name} (AI cleanup is off)", "ready")
                return
            if self._ensure_cleanup_model():
                return
            log.info("switching cleanup model to %s", name)
            self._set_status(f"Loading cleanup model {name}...", "busy")
            say("loading", f"Loading {name}…")
            t0 = time.perf_counter()
            ok = self.cleaner.restart()
        if ok:
            log.info("cleanup model %s ready in %.1fs", name, time.perf_counter() - t0)
            self._set_status(f"Ready - cleanup model: {name}", "ready")
            say("info", f"Cleanup model: {name}")
            if old and not same_model(old, self.cfg.get("cleanup.model_path", "")):
                self.bridge.offer_delete.emit(old)
        else:
            why = self.cleaner.server.failed or "timed out"
            log.error("cleanup model %s failed to load: %s", name, why)
            self._set_status(f"Cleanup model {name} failed to load - see log", "error")
            say("error", f"{name} failed to load")

    # ------------------------------------------------------------------ cleanup model download
    def _missing_download(self, path: str) -> Optional[modeldl.ModelInfo]:
        """Registry entry if ``path`` names a downloadable model in models/ whose file is not there yet."""
        info = modeldl.lookup(os.path.basename(str(path or "")))
        if info is None or not same_model(path, f"models/{info.name}"):
            return None
        try:
            if resolve_path(path).is_file():
                return None
        except OSError:
            pass
        return info

    def _ensure_cleanup_model(self) -> bool:
        """Never blocks. If AI cleanup is on and the configured model is a downloadable one that is missing, start
        downloading it (unless that is already running) and return True: the caller must not start llama-server
        now, the download's completion does. A failed download is retried only when this runs again (next app
        start, picking the model again, turning AI cleanup back on): no retry loop."""
        if not self.cfg.get("cleanup.enabled", True):
            return False
        info = self._missing_download(self.cfg.get("cleanup.model_path", ""))
        if info is None:
            return False
        if not self.downloads.active(info.name):
            self._dl_pct = -1
        if self.downloads.start(info.name, self._on_download_progress, self._on_download_done):
            meanwhile = "the current model is used meanwhile" if self.cleaner.server.ready else \
                "dictation works meanwhile with basic cleanup"
            log.info("cleanup model %s is missing - downloading it", info.name)
            self.bridge.toast.emit("info", f"Downloading the cleanup model ({modeldl.gb(info.size)} GB) - {meanwhile}")
            self._set_status(self._download_text(info.name, 0, info.size), "ready")
        return True

    @staticmethod
    def _download_text(name: str, done: int, total: int) -> str:
        pct = int(done * 100 / total) if total else 0
        return (f"Downloading cleanup model {model_display_name(name)} ... {pct}% "
                f"({modeldl.gb(done)} / {modeldl.gb(total)} GB)")

    def _configured(self, name: str) -> bool:
        return same_model(self.cfg.get("cleanup.model_path", ""), f"models/{name}")

    def _switching(self, name: str) -> bool:
        """``name`` is downloading for a switch that keeps the current model until it is verified."""
        to = getattr(self, "_switch_to", "")
        return bool(to) and to.lower() == str(name or "").lower()

    @staticmethod
    def _model_file_present(path: str) -> bool:
        try:
            return bool(path) and resolve_path(path).is_file()
        except OSError:
            return False

    def _on_download_progress(self, name: str, done: int, total: int) -> None:
        """Download thread: tray tooltip / status (bridge.status is a queued signal), at most once per percent."""
        pct = int(done * 100 / total) if total else 0
        if pct == self._dl_pct or not (self._configured(name) or self._switching(name)):
            return
        self._dl_pct = pct
        self._set_status(self._download_text(name, done, total), "ready")

    def _on_download_done(self, name: str, ok: bool, err: str) -> None:
        """Download thread: load the model if it is still the configured one (same path as a model switch)."""
        if self._shutdown.is_set():
            return
        disp = model_display_name(name)
        if self._switching(name):       # the current model kept serving; switch only to a verified file
            old = self._switch_from
            self._switch_to = ""
            if ok:
                self.bridge.model_ready.emit(name, old)
                return
            self.bridge.toast.emit("error", f"{disp} download failed - still using {model_display_name(old)} "
                                            "(see log)")
            self._refresh_ready_status()
            return
        if not ok:
            using = "keeping the current model" if self.cleaner.server.ready else "using basic cleanup"
            self.bridge.toast.emit("error", f"Cleanup model download failed - {using} (see log)")
            if self._configured(name):
                self._set_status(f"Cleanup model download failed ({err[:40]}) - retries on next start", "error")
            return
        if not self._configured(name):
            self.bridge.toast.emit("info", f"{disp} downloaded - pick it under Cleanup model")
            return
        self.bridge.toast.emit("info", f"Cleanup model downloaded - loading {disp}")
        self._apply_cleanup_model(background=True)

    # ------------------------------------------------------------------ tray
    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(make_icon("busy"))
        self.tray.setToolTip("LocalFlow - starting")
        menu = QMenu()
        self.menu = menu
        a = menu.addAction("Open LocalFlow")
        a.triggered.connect(lambda: self.show_settings("home"))
        menu.setDefaultAction(a)
        a = menu.addAction("Settings...")
        a.triggered.connect(lambda: self.show_settings("general"))
        menu.addSeparator()
        self.act_meeting = menu.addAction("Start meeting recording")
        self.act_meeting.triggered.connect(self.toggle_meeting)
        self.act_transcribe = menu.addAction("Transcribe audio file...")
        self.act_transcribe.triggered.connect(lambda: self.transcribe_file_dialog())
        menu.addSeparator()
        self.act_paste_last = menu.addAction("Paste last transcript")
        self.act_paste_last.triggered.connect(self.paste_last)
        self.act_copy_last = menu.addAction("Copy last transcript")
        self.act_copy_last.triggered.connect(self.copy_last)
        menu.addSeparator()
        self.act_pause = menu.addAction("Pause dictation")
        self.act_pause.triggered.connect(self.toggle_pause)
        self.act_cleanup = menu.addAction("AI cleanup")
        self.act_cleanup.setCheckable(True)
        self.act_cleanup.triggered.connect(self.toggle_cleanup)
        self.act_game = menu.addAction("Game mode (auto)")
        self.act_game.setCheckable(True)
        self.act_game.triggered.connect(self.toggle_game_mode)
        self.act_autostyle = menu.addAction("Auto style by app")
        self.act_autostyle.setCheckable(True)
        self.act_autostyle.triggered.connect(self.toggle_auto_style)
        self.act_autocomplete = menu.addAction("Tab autocomplete")
        self.act_autocomplete.setCheckable(True)
        self.act_autocomplete.triggered.connect(self.toggle_autocomplete)
        self.mic_menu = menu.addMenu("Microphone")
        self.mic_menu.aboutToShow.connect(self._fill_mic_menu)
        self.model_menu = menu.addMenu("Cleanup model")
        self.model_menu.aboutToShow.connect(self._fill_model_menu)
        menu.addSeparator()
        self.act_update = menu.addAction("Check for updates...")     # "Update to X..." while one is pending
        self.act_update.triggered.connect(self._update_menu)
        a = menu.addAction("Open log")
        a.triggered.connect(lambda: os.startfile(str(LOG_PATH)))
        a = menu.addAction("Quit LocalFlow")
        a.triggered.connect(self.quit)
        menu.aboutToShow.connect(self._refresh_menu)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda r: self.show_settings("home") if r == QSystemTrayIcon.DoubleClick else None)
        self.tray.show()
        self.bridge.status.connect(self._on_status)
        self.bridge.open_settings.connect(lambda: self.show_settings("general"))
        self.bridge.open_history.connect(self.show_history)
        self.bridge.toast.connect(self._notify)
        self.bridge.tr_done.connect(self._on_tr_done)
        self.bridge.meeting_state.connect(self._on_meeting_state)
        self.bridge.model_ready.connect(self._finish_switch)
        self.bridge.offer_delete.connect(self._ask_delete_old_model, Qt.QueuedConnection)    # after the load returns
        self.bridge.cfg_status.connect(self._on_cfg_status)
        self.tray.messageClicked.connect(self._on_balloon_clicked)
        # emitted on the instance pipe's thread: queued, so the window opens (or the app quits) on the UI thread
        self.bridge.instance_show.connect(lambda: self.show_settings("home"), Qt.QueuedConnection)
        self.bridge.instance_quit.connect(self._quit_for_other_copy, Qt.QueuedConnection)

    def _on_cfg_status(self, st: dict) -> None:
        """Main thread: Config.status() changed. A config.json that does not parse (kept as it is, the app runs on
        defaults or the last good values) or a save that keeps failing gets a tray message once; the LocalFlow
        window shows a banner for as long as it lasts."""
        prev, self._cfg_status_prev = self._cfg_status_prev, st
        b, pb = st.get("broken"), prev.get("broken")
        msg = None
        if b and (not pb or pb.get("hash") != b.get("hash") or pb.get("unreadable") != b.get("unreadable")):
            msg = config_notice.tray_broken(b)
        elif st.get("save_error") and not prev.get("save_error"):     # also a reset whose save failed
            msg = config_notice.tray_save_failed(st["save_error"])
        elif pb and not b:
            reset = time.monotonic() - getattr(self.cfg, "reset_at", 0.0) < 10
            msg = config_notice.tray_reset() if reset else config_notice.tray_fixed()
        if msg is not None:
            log.info("config status: %s - %s", *msg)
            if self.tray is not None:
                try:
                    icon = QSystemTrayIcon.MessageIcon.Information if (pb and not b and not st.get("save_error")) \
                        else QSystemTrayIcon.MessageIcon.Warning
                    self._balloon_kind = "config"
                    self.tray.showMessage(msg[0], msg[1], icon, 20000)
                except Exception:
                    log.exception("tray message failed")
        win = self.settings_win
        if win is not None and hasattr(win, "set_config_status"):
            try:
                win.set_config_status(st)
            except Exception:
                log.exception("updating the config banner failed")

    def _on_balloon_clicked(self) -> None:
        """A click on a config.json tray message opens the LocalFlow window (its banner explains); update_ui handles
        a click on its own "update available" message."""
        if self._balloon_kind == "config":
            self.show_settings("")

    def _on_status(self, text: str, icon: str) -> None:
        self._status_text, self._status_icon = text, icon
        self._apply_tray()

    def _apply_tray(self) -> None:
        if self.tray:
            rec = "Recording meeting - " if self._meeting_on else ""
            self.tray.setToolTip(f"LocalFlow - {rec}{self._status_text}"[:127])
            self.tray.setIcon(make_icon("recording" if self._meeting_on else self._status_icon))

    def _refresh_menu(self) -> None:
        en = bool(self.cfg.get("enabled", True))
        self.act_pause.setText("Pause dictation" if en else "Resume dictation")
        self.act_cleanup.setChecked(bool(self.cfg.get("cleanup.enabled", True)))
        self.act_autostyle.setChecked(bool(self.cfg.get("auto_style", True)))
        self.act_autocomplete.setChecked(bool(self.cfg.get("autocomplete.enabled", True)))
        self.act_autocomplete.setEnabled(getattr(self, "autocomplete", None) is not None)
        self.act_game.setChecked(bool(self.cfg.get("game_mode.enabled", True)))
        has_last = bool(self.last_text)
        self.act_paste_last.setEnabled(has_last)
        self.act_copy_last.setEnabled(has_last)
        have = self.transcripts is not None
        self.act_meeting.setText("Stop meeting recording" if self.meeting_recording else "Start meeting recording")
        self.act_meeting.setEnabled(have)
        self.act_transcribe.setEnabled(have)
        self.act_update.setText(self.updates.menu_text() if self.updates is not None else "Check for updates...")

    def _fill_mic_menu(self) -> None:
        self.mic_menu.clear()
        grp = QActionGroup(self.mic_menu)
        grp.setExclusive(True)
        cur = self.cfg.get("mic.device", "")
        match = self.cfg.get("mic.match", "")
        label = f"Auto (Windows default: {default_input_name() or 'none'})"
        if match:
            label = f"Auto (match '{match}', else Windows default)"
        auto = self.mic_menu.addAction(label[:70])
        auto.setCheckable(True)
        auto.setChecked(not cur)
        grp.addAction(auto)
        auto.triggered.connect(lambda: self.cfg.set("mic.device", ""))
        self.mic_menu.addSeparator()
        for name in input_device_names():
            act = self.mic_menu.addAction(name[:60])
            act.setCheckable(True)
            act.setChecked(name == cur)
            grp.addAction(act)
            act.triggered.connect(lambda _=False, n=name: self.cfg.set("mic.device", n))
        self.mic_menu.addSeparator()
        info = self.mic_menu.addAction(f"In use: {self.audio.device_name}"[:70])
        info.setEnabled(False)

    def _fill_model_menu(self) -> None:
        """Rebuilt each time it opens, so the check mark follows the config and new .gguf files show up."""
        self.model_menu.clear()
        grp = QActionGroup(self.model_menu)
        grp.setExclusive(True)
        cur = self.cfg.get("cleanup.model_path", "")
        files = list_model_choices()        # files in models/ + downloadable models not fetched yet
        found = False
        for f, label in files:
            prog = self.downloads.progress(f)
            if prog:
                label = f"{model_display_name(f)} (downloading {int(prog[0] * 100 / max(1, prog[1]))}%)"
            act = self.model_menu.addAction(label)
            act.setCheckable(True)
            on = same_model(cur, f"models/{f}")
            found = found or on
            act.setChecked(on)
            grp.addAction(act)
            act.triggered.connect(lambda _=False, n=f: self.select_cleanup_model(n))
        if not files:
            self.model_menu.addAction("No .gguf models in the models folder").setEnabled(False)
        if cur and not found:
            self.model_menu.addAction(f"In use: {model_display_name(cur)}"[:70]).setEnabled(False)
        self.model_menu.addSeparator()
        a = self.model_menu.addAction("Open models folder")
        a.triggered.connect(lambda: os.startfile(str(MODELS_DIR)))

    def select_cleanup_model(self, filename: str) -> None:
        """Tray / Settings pick. A downloadable model (modeldl.REGISTRY) whose file is not in models/ yet, picked while
        AI cleanup is on and the current model's file is there, is downloaded first: the current model stays in use
        (also across a restart: the config is not changed yet) until the new file is verified, then the config
        switches to it and, once it has loaded, the old file is offered for deletion. Anything else switches now."""
        path = f"models/{filename}"
        cur = self.cfg.get("cleanup.model_path", "")
        if same_model(cur, path):
            self._switch_to = ""
            self._ensure_cleanup_model()    # picked again after a failed download: try once more
            return
        info = self._missing_download(path)
        if info is not None and self.cfg.get("cleanup.enabled", True) and self._model_file_present(cur):
            if not self.downloads.active(info.name):
                self._dl_pct = -1
            self._switch_to, self._switch_from = info.name, cur
            disp, using = model_display_name(info.name), model_display_name(cur)
            if self.downloads.start(info.name, self._on_download_progress, self._on_download_done):
                log.info("cleanup model %s: downloading it before switching from %s", info.name, using)
                self.bridge.toast.emit("info", f"Downloading {disp} ({modeldl.gb(info.size)} GB) - still using "
                                               f"{using}")
                self._set_status(self._download_text(info.name, 0, info.size), "ready")
            elif self.downloads.active(info.name):
                self.bridge.toast.emit("info", f"{disp} is already downloading")
            else:                           # downloader refuses new work (the app is quitting)
                self._switch_to = ""
            self._refresh_settings_model()
            return
        self._switch_to = ""
        self.cfg.set("cleanup.model_path", path)    # saved + _on_config_change restarts the server
        self._refresh_settings_model()

    def _refresh_settings_model(self) -> None:
        if self.settings_win is not None:
            try:
                self.settings_win.refresh_cleanup_model()
            except Exception:
                log.exception("settings window refresh failed")

    def _finish_switch(self, name: str, old: str) -> None:
        """Qt main thread: the model a switch waited for is downloaded and verified - switch the config to it unless
        the user picked another model meanwhile. Loading it offers to delete ``old`` (a known LocalFlow file only)."""
        new = f"models/{name}"
        if not same_model(self.cfg.get("cleanup.model_path", ""), old) or not self._model_file_present(new):
            self.bridge.toast.emit("info", f"{model_display_name(name)} downloaded - pick it under Cleanup model")
            return
        info = modeldl.lookup(os.path.basename(str(old or "")))
        self._offer_delete = old if info is not None and same_model(old, f"models/{info.name}") else ""
        log.info("cleanup model %s downloaded and verified - switching from %s", name, old)
        try:
            # _on_config_change loads it on its cfg-apply thread (the old model serves until then); that load takes
            # _offer_delete
            self.cfg.set("cleanup.model_path", new)
        except Exception:
            self._offer_delete = ""
            raise
        self._refresh_settings_model()

    def _ask_delete_old_model(self, old: str) -> None:
        """Qt main thread, after a switch loaded: offer to delete the previous model's file (never the one in use)."""
        try:
            p = resolve_path(old)
            if same_model(old, self.cfg.get("cleanup.model_path", "")) or not p.is_file():
                return
            size = modeldl.gb(p.stat().st_size)
        except OSError:
            return
        from .theme import confirm
        parent = self.settings_win if self.settings_win is not None and self.settings_win.isVisible() else None
        new = model_display_name(self.cfg.get("cleanup.model_path", ""))
        if not confirm(parent, "Delete old cleanup model?",
                       f"{new} is loaded. Delete {model_display_name(old)} to free {size} GB?",
                       "Delete", "It is no longer in use. Keep it if you want to switch back later."):
            log.info("kept the previous cleanup model %s", p.name)
            return
        try:
            p.unlink()
        except OSError as e:
            log.error("could not delete %s: %s", p, e)
            self.bridge.toast.emit("error", f"Could not delete {model_display_name(old)} (see log)")
            return
        log.info("deleted the previous cleanup model %s (%s GB)", p.name, size)
        self.bridge.toast.emit("info", f"Deleted {model_display_name(old)} - {size} GB freed")
        self._refresh_settings_model()

    def _retire_missing_previous_default(self) -> None:
        """Before the config callbacks run, so nothing downloads that another file in models/ makes unneeded:
        a config naming the previous default (Q8_0) whose file is gone (setup fetched Q6_K instead, or it was deleted)
        uses the current default; a config naming the current default (Q6_K) whose file is missing while the Q8_0
        file is there (a fresh config.json on an old install) keeps using Q8_0. Never downloads anything itself."""
        cur = self.cfg.get("cleanup.model_path", "")
        new, prev = f"models/{modeldl.DEFAULT_MODEL}", f"models/{modeldl.PREVIOUS_DEFAULT}"
        if self._model_file_present(cur):
            return
        if same_model(cur, prev):
            use = new
        elif same_model(cur, new) and self._model_file_present(prev):
            use = prev
        else:
            return
        log.info("cleanup model %s is not in models/ - using %s instead", os.path.basename(str(cur)),
                 os.path.basename(use))
        self.cfg.set("cleanup.model_path", use)

    def toggle_pause(self) -> None:
        self.cfg.set("enabled", not self.cfg.get("enabled", True))

    def toggle_cleanup(self) -> None:
        on = not self.cfg.get("cleanup.enabled", True)
        self.cfg.set("cleanup.enabled", on)
        self._ov("info", "AI cleanup on" if on else "AI cleanup off")

    def toggle_game_mode(self) -> None:
        self.cfg.set("game_mode.enabled", not self.cfg.get("game_mode.enabled", True))

    def toggle_autocomplete(self) -> None:
        on = not self.cfg.get("autocomplete.enabled", True)
        self.cfg.set("autocomplete.enabled", on)        # _on_config_change starts / stops it
        self._ov("info", "Tab autocomplete on" if on else "Tab autocomplete off")

    def toggle_auto_style(self) -> None:
        on = not self.cfg.get("auto_style", True)
        self.cfg.set("auto_style", on)
        self._ov("info", "Auto style on" if on else "Auto style off (neutral)")

    def _settings_window(self):
        """The LocalFlow window, built on first use (or ahead of time by _prebuild_settings)."""
        if self.settings_win is None:
            from .settings_ui import SettingsWindow
            self.settings_win = SettingsWindow(self.cfg, input_device_names, autostart.is_enabled, autostart.set_enabled,
                                               get_last_ctx=lambda: self._ctx, get_default_mic=default_input_name,
                                               app=self)
        return self.settings_win

    def _prebuild_busy(self) -> bool:
        """Something the ~1 s window build (and the device scan it starts) should not get in the way of."""
        return bool(not self._ready or self._loading_msg or self._recording or self._fg_rids or self.gate.busy()
                    or self._meeting_starting or self._meeting_on or self.meeting_recording or self._game_ui)

    def _prebuild_settings(self) -> None:
        """Build the LocalFlow window hidden while nothing else is going on, so the first open only has to show it.
        Building every page takes about a second of UI time on a fresh start, which was a freeze on the first
        tray click. Until the app has finished starting and while a model loads, a dictation or job runs, a meeting
        records or a game is up, it checks again every few seconds; it stops once the window exists (built here or
        opened from the tray). The window is never shown here: no taskbar entry, no focus change, and its
        showEvent work runs on first open."""
        if self.settings_win is not None:
            return
        if self._prebuild_busy():
            QTimer.singleShot(PREBUILD_RETRY_MS, self._prebuild_settings)
            return
        try:
            self._settings_window()
            log.info("LocalFlow window built ahead of time")
        except Exception:
            log.exception("building the LocalFlow window ahead of time failed (it is built on first open instead)")

    def show_settings(self, page: str = "general") -> None:
        """Open the LocalFlow window on a page ("home", "transcriptions", "general", ...)."""
        self._settings_window()
        if page:
            self.settings_win.show_page(page)     # switching pages never reloads (unsaved edits survive)
        if self.settings_win.isMinimized():
            self.settings_win.showNormal()
        self.settings_win.show()
        self.settings_win.raise_()
        self.settings_win.activateWindow()

    def check_for_updates(self) -> None:
        """Settings > About: look for a new release now and always report the result."""
        if self.updates is not None:
            self.updates.check(manual=True)

    def _update_menu(self) -> None:
        """Tray: "Update to X..." opens the offer for a pending update, "Check for updates..." checks now."""
        if self.updates is not None:
            self.updates.menu_action()

    def update_blocker(self) -> str:
        """What an update install must wait for ("" = nothing): quitting would cut it off."""
        starting = self._meeting_starting   # read first: it drops to 0 only after recording is already True
        if starting or self.meeting_recording:
            return "the meeting recording"
        if self._recording or self.gate.busy():
            return "the current dictation"
        return ""

    def show_history(self) -> None:
        """History now lives on the Home page of the LocalFlow window."""
        self.show_settings("home")

    def quit(self) -> None:
        log.info("quitting")
        self._shutdown.set()
        self.downloads.cancel_all()     # a model download keeps its .part and resumes on the next start
        self.engines.shutdown()         # an engine switch download stops; the update retries it next start
        self.outmute.shutdown()         # speakers back on even if we quit mid-dictation
        try:
            self.tts.shutdown("quit")
        except Exception:
            log.exception("tts shutdown failed")
        try:
            self.learner.stop()
        except Exception:
            log.exception("edit learner stop failed")
        try:
            self.watcher.stop()
            if getattr(self, "autocomplete", None) is not None:
                self.autocomplete.stop()
            self.hotkey.stop()
            self.audio.stop()
            if self.transcripts is not None:
                try:        # saves a running meeting recording, interrupts the job (resumes next start)
                    self.transcripts.shutdown()
                except Exception:
                    log.exception("transcripts shutdown failed")
            self.cleaner.shutdown()
        finally:
            if self.tray:
                self.tray.hide()
            self.qapp.quit()

    def _quit_for_other_copy(self) -> None:
        log.info("another LocalFlow copy asked this one to quit (the user switched to it)")
        self.quit()

    def _start_instance_server(self) -> None:
        """Answer a second LocalFlow ("which copy are you", "open your window", "quit"): instance.py."""
        try:
            from . import instance
            srv = instance.InstanceServer(on_show=self.bridge.instance_show.emit,
                                          on_quit=self.bridge.instance_quit.emit)
            srv.start()
            srv.ready.wait(2.0)
            if srv.error:
                log.warning("instance pipe unavailable: %s", srv.error)
            self.instance_server = srv
        except Exception:
            log.exception("instance pipe unavailable")

    # ------------------------------------------------------------------ run
    def run(self) -> int:
        self._build_tray()
        if os.name == "nt":
            self._start_instance_server()
        try:
            self._retire_missing_previous_default()
        except Exception:
            log.exception("checking the cleanup model file failed")
        self.cfg.on_change(self._on_config_change)
        self.cfg.on_status(self.bridge.cfg_status.emit)
        self._on_cfg_status(self.cfg.status())     # config.json that did not parse at start: tell the user now
        self._sync_search_discovery()       # only looks when web search is on (background thread)
        t = QTimer()
        t.setInterval(2000)
        t.timeout.connect(self.cfg.reload_if_changed)
        t.start()
        self._cfg_timer = t
        ft = QTimer()
        ft.setInterval(400)
        ft.timeout.connect(self._track_foreground)
        ft.start()
        self._fg_timer = ft
        self.outmute.recover()          # unmute speakers a crashed / killed run left muted
        threading.Thread(target=self._controller, name="controller", daemon=True).start()
        threading.Thread(target=self._worker, name="worker", daemon=True).start()
        ok = self.hotkey.start()
        if not ok:
            log.error("keyboard hook failed to install")
        if self.autocomplete is not None and self.autocomplete.enabled():
            self.autocomplete.start()
        try:    # first poll BEFORE boot: a game that is already running keeps the GPU models from loading at all
            self.game_active = self.watcher.detect_initial()
        except Exception:
            log.exception("game mode initial poll failed")
        threading.Thread(target=self._boot, name="boot", daemon=True).start()
        if self.transcripts is not None:    # off the UI thread: may convert leftover PCM recordings to FLAC
            threading.Thread(target=self._recover_transcripts, name="transcripts-recover", daemon=True).start()
        self.watcher.start()
        try:
            from .update_ui import UpdateController
            self.updates = UpdateController(self)
            self.updates.start()
        except Exception:
            log.exception("update checks unavailable")
        QTimer.singleShot(PREBUILD_DELAY_MS, self._prebuild_settings)
        log.info("LocalFlow %s started (hotkey=%s)", __version__, self.cfg.get("hotkey"))
        return self.qapp.exec()


def run() -> int:
    qapp = QApplication.instance() or QApplication([])
    qapp.setQuitOnLastWindowClosed(False)
    qapp.setApplicationName("LocalFlow")
    qapp.setStyle("Fusion")
    try:
        from .settings_ui import apply_theme
        apply_theme(qapp)
    except Exception:
        log.debug("theme not applied", exc_info=True)
    # the real entry point is the only place that may mute real speakers (never under LOCALFLOW_TEST_WAV)
    # spoken answers: off under the test-WAV hook unless the test asks for WAV output (LOCALFLOW_TTS_WAV_OUT)
    app = LocalFlowApp(qapp, real_output_mute=not os.environ.get("LOCALFLOW_TEST_WAV"),
                       real_tts=not os.environ.get("LOCALFLOW_TEST_WAV") or bool(os.environ.get("LOCALFLOW_TTS_WAV_OUT")),
                       real_learn=not os.environ.get("LOCALFLOW_TEST_WAV"))
    return app.run()
