"""The LocalFlow window: Home, Transcriptions and the settings pages (General, Dictionary, Snippets, Styles,
About). The theme lives in theme.py and is re-exported here for older imports."""
from __future__ import annotations

import copy
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import __version__
from . import styles as _styles
from . import config_notice, learn, logsetup, modeldl
from .cleanup import list_model_choices, model_display_name, resolve_path, same_model
from .config import _MAP_KEYS, voz_supports
from .stt import engine_of
from .paths import CONFIG_PATH, LOG_PATH, PROJECT_DIR

# ---------------------------------------------------------------- theme (lives in theme.py; re-exported here)
from .theme import (ACCENT, ACCENT_HOVER, ACCENT_PRESSED, ACCENT_TEXT, BG, BORDER, DANGER, DARK_QSS,  # noqa: F401,E402
                    MUTED, SIDEBAR, SURFACE, SURFACE2, TEXT, TEXT2, TEXT3, WARN, Card, Switch, _dark_palette, _url,
                    apply_theme, enable_dark_titlebar, label as _label, repolish, style_window)
from .palette import CONTROL_W  # noqa: E402
from .theme import KeyChip  # noqa: E402
from .theme import FocusWheelSlider, FocusWheelSpin, NoWheelCombo  # noqa: E402
from .theme import btn as _btn, confirm as _theme_confirm, page as _page  # noqa: E402
from .icons import icon as _icon, mark_pixmap, muted_icon, nav_icon, pixmap as _pixmap  # noqa: E402
from .uifmt import (RETENTION_CHOICES, command_combo_error, fmt_chord, handsfree_key_name,  # noqa: E402
                    parse_mods)


class _DeviceRelay(QObject):
    """Device scan thread -> UI thread: (microphone names, Windows default mic, recorder.list_devices() dict)."""
    ready = Signal(object)


def _combo(width: int = CONTROL_W) -> QComboBox:
    """Settings dropdown. ``width`` 0 = stretch (full-width stacked rows). Long entries get the full text as a
    tooltip, since the box elides them. The mouse wheel never changes it (it scrolls the page)."""
    c = NoWheelCombo()
    if width:
        c.setFixedWidth(width)
    c.setMaxVisibleItems(14)
    c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(12)
    c.currentIndexChanged.connect(lambda _i, c=c: c.setToolTip(c.currentText()))
    return c


def _set_combo_data(combo: QComboBox, data, fallback_label: str | None = None) -> None:
    i = combo.findData(data)
    if i < 0:
        combo.addItem(fallback_label or str(data), data)
        i = combo.count() - 1
    combo.setCurrentIndex(i)


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(40)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.horizontalHeader().setHighlightSections(False)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    t.setShowGrid(False)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                      | QAbstractItemView.AnyKeyPressed)
    t.setFrameShape(QFrame.NoFrame)
    t.setWordWrap(False)
    t.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    return t


LANGUAGES = [("en", "English"), ("auto", "Auto-detect"), ("es", "Spanish"), ("fr", "French"),
             ("de", "German"), ("it", "Italian"), ("pt", "Portuguese"), ("nl", "Dutch"), ("pl", "Polish"),
             ("ru", "Russian"), ("uk", "Ukrainian"), ("tr", "Turkish"), ("sv", "Swedish"),
             ("ja", "Japanese"), ("ko", "Korean"), ("zh", "Chinese"), ("hi", "Hindi"), ("ar", "Arabic")]

MODELS = [("large-v3-turbo", "large-v3-turbo  (recommended)"),
          ("large-v3", "large-v3  (most accurate)"),
          ("distil-large-v3", "distil-large-v3  (fast)"),
          ("medium.en", "medium.en  (English)"),
          ("small.en", "small.en  (English, light)"),
          ("base.en", "base.en  (English, tiny)"),
          ("tiny.en", "tiny.en  (English, fastest)")]


# Command mode search server rows: every user-visible string in one place (copy may replace these).
SEARXNG_TITLE = "SearXNG address"
SEARXNG_HINT = ("Tried first when set. Leave blank to auto-detect on Tailscale, or fall back to DuckDuckGo, Bing "
                "and Wikipedia.")
SEARXNG_PLACEHOLDER = "Auto, or http://..."
DISCOVER_TITLE = "Find SearXNG on Tailscale"
DISCOVER_HINT = ("Checks machines named hp, searxng or search on port 8888 (editable in config.json). Only your own "
                 "tailnet is checked.")
SEARCH_STATUS_TEXT = {
    "found": "Search server: {name} on {host}",
    "looking": "Search server: looking on Tailscale\u2026",
    "none": "Search server: none found, using DuckDuckGo, Bing and Wikipedia",
    "custom": "Search server: using the address above",
    "manual": "Search server: discovery off, using DuckDuckGo, Bing and Wikipedia",
}
SEARCH_STATUS_MS = 2000      # status line refresh while the window is visible


def search_status_text(st: dict | None) -> str:
    """The Settings status line for app.search_server_status(); "" = hide it (web search off / unknown)."""
    st = st or {}
    tpl = SEARCH_STATUS_TEXT.get(str(st.get("state") or ""))
    if not tpl:
        return ""
    try:
        return tpl.format(name=st.get("name") or "", host=st.get("host") or "")
    except (KeyError, IndexError, ValueError):
        return tpl


# Speech engine picker: every user-visible string in one place
ENGINES = [("voz", "Voz"), ("whisper", "Whisper")]
ENGINE_HINT = ("Voz (NVIDIA Parakeet TDT 0.6B v3) is the default: fast, 25 European languages. Whisper supports more "
               "languages and uses your dictionary as hints. Switching downloads the other model and removes the old "
               "one once the new one works.")
ENGINE_VOZ_LANGUAGE = "Voz does not support {lang}. Pick a supported language first, or keep Whisper."
ENGINE_SAVE_LANGUAGE = "Saved. Voz does not support {lang}. Switch the engine to Whisper to use it."
CREDITS_HTML = (
    'Speech recognition: Voz by Desert Ant Labs (<a href="https://desertant.com">desertant.com</a>), based on '
    'NVIDIA Parakeet TDT 0.6B v3 (<a href="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3">'
    'huggingface.co/nvidia/parakeet-tdt-0.6b-v3</a>), licensed CC BY 4.0 '
    '(<a href="https://creativecommons.org/licenses/by/4.0/">creativecommons.org/licenses/by/4.0</a>). '
    'Converted and compressed by Desert Ant Labs.'
    '<br><br>'
    'Whisper speech recognition: OpenAI Whisper (<a href="https://github.com/openai/whisper">MIT license</a>), run '
    'with faster-whisper by SYSTRAN (<a href="https://github.com/SYSTRAN/faster-whisper">MIT license</a>).')
PRIVACY_TEXT = ("Speech recognition and AI cleanup run on this PC. With Voz, the Desert Ant SDK checks its license "
                "with Desert Ant about once a month. That check sends an install ID, app ID, model and SDK versions, "
                "and platform, never audio or text. If you turn on web search for command mode, your question is "
                "sent to a search service.")


def speech_status_text(stt) -> str:
    """The Settings line under the speech engine: what is loaded right now and how ("" = hide: nothing loaded)."""
    if stt is None or not getattr(stt, "ready", False):
        return ""
    name, device, compute = (str(getattr(stt, k, "") or "?") for k in ("model_name", "device", "compute"))
    error = str(getattr(stt, "error", None) or "")
    if getattr(stt, "engine", "whisper") == "voz":
        model = getattr(stt, "model", None)
        try:
            down = model is not None and not model.alive() and error.startswith("Voz:")
        except Exception:
            down = False
        if down:
            return "Voz is not running (retries on next dictation): " + error[4:].strip()[:160]
        where = {"dml": "GPU (DirectML)", "webgpu": "GPU (WebGPU)", "cpu": "CPU"}.get(compute, compute)
        return f"In use: Voz on {where}"
    if error.startswith("Voz:"):
        return f"Voz failed to start, using Whisper: {name} ({device})"
    if device == "cuda":
        if compute == "int8_float16":
            return f"In use: {name} on GPU, memory-saving mode (int8_float16)"
        return f"In use: {name} on GPU ({compute})"
    if device == "cpu":
        return f"In use: {name} on CPU ({compute})"
    return ""


# wheel-safe controls live in theme.py (shared with transcripts_ui); older names kept
_NoWheelCombo = NoWheelCombo
_FocusWheelSpin = FocusWheelSpin


REASONING_SPIN_MIN, REASONING_SPIN_MAX, REASONING_SPIN_DEFAULT = 32, 4096, 256


class _DraftCfg:
    """Minimal cfg stand-in for styles.resolve(): live (unsaved) profiles + auto_style over the real config."""

    def __init__(self, base, overrides: dict):
        self._base = base
        self._over = overrides

    def get(self, key, default=None):
        if key in self._over:
            return self._over[key]
        return self._base.get(key, default)


def _style_flags(sd: dict) -> str:
    out = []
    if sd.get("lowercase"):
        out.append("lowercase")
    if sd.get("capitalize"):
        out.append("capitalized")
    stp = sd.get("strip_trailing_period")
    if stp:
        out.append("no final period" + (" (single sentence)" if stp == "single" else ""))
    if sd.get("abbreviations"):
        out.append("abbreviations")
    if sd.get("drop_apostrophes"):
        out.append("no apostrophes")
    if sd.get("email_layout"):
        out.append("email layout")
    return ", ".join(out) or "-"


# ---------------------------------------------------------------- settings window
PAGES = ("home", "transcriptions", "general", "dictionary", "snippets", "styles", "about")


def transcript_style_names(cfg) -> list[str]:
    """Style choices for transcripts ("raw" = no AI cleanup first), same rule as LocalFlowApp.transcript_styles."""
    try:
        names = list((cfg.get("styles", {}) or {}).keys()) or list(_styles.DEFAULT_STYLES)
    except Exception:
        names = list(_styles.DEFAULT_STYLES)
    return ["raw"] + [n for n in names if n != "raw"]


def _handsfree_text(key: str) -> tuple[str, str]:
    """Title + description of the hands-free lock switch for ``key`` ("Space")."""
    return (f"Hands-free lock with {key}",
            f"While holding the keys, tap {key} to keep recording without holding. The pill then says how to stop: "
            "press the keys again, or Esc to cancel. Turn this off if you lock it by accident: Space is then ignored "
            "while you hold the keys.")


def _form_changes(form: dict, base: dict) -> dict:
    """The part of the collected form that differs from what the form was loaded with. Save sends only that, so
    a hand edit of config.json (or a tray change) to a setting the user did not touch in the window is kept.
    User maps (snippets, replacements, ...) and lists count as one value."""
    out: dict = {}
    for k, v in form.items():
        b = base.get(k, _MISSING)
        if isinstance(v, dict) and isinstance(b, dict) and k not in _MAP_KEYS:
            sub = _form_changes(v, b)
            if sub:
                out[k] = sub
        elif v != b:
            out[k] = copy.deepcopy(v)
    return out


_MISSING = object()


class SettingsWindow(QWidget):
    def __init__(self, config, get_mics: Callable[[], list], autostart_get: Callable[[], bool],
                 autostart_set: Callable[[bool], None],
                 get_last_ctx: Callable[[], tuple[str, str]] | None = None,
                 get_default_mic: Callable[[], str] | None = None, app=None,
                 get_devices: Callable[[], dict] | None = None):
        """``get_last_ctx`` returns ``(exe, title)`` of the last dictated window (for the Styles page's
        "Add rule for last used app" button); None / empty disables the button. ``app`` (LocalFlowApp) powers the
        Home and Transcriptions pages; without it they show an "unavailable" state. ``get_devices`` returns
        recorder.list_devices() for the meeting device pickers (default: that function when ``app`` is given)."""
        super().__init__()
        self.config = config
        self.app = app
        self._get_last_ctx = get_last_ctx
        self._rules: list[dict] = []          # Styles page model: original rule dicts, edited in place
        self._rules_loading = False
        self._get_mics = get_mics
        self._get_default_mic = get_default_mic
        self._autostart_get = autostart_get
        self._autostart_set = autostart_set
        if get_devices is None and app is not None:
            def get_devices():
                from .recorder import list_devices
                return list_devices()
        self._get_devices = get_devices
        self._devices = None            # last device scan (mics, default mic, devices dict); None = none finished yet
        self._dev_scan: threading.Thread | None = None
        self._dev_relay = _DeviceRelay(self)
        self._dev_relay.ready.connect(self._on_devices)
        self.setWindowTitle("LocalFlow")
        self.resize(1100, 740)
        self.setMinimumSize(900, 600)
        style_window(self)
        self.setFocusPolicy(Qt.ClickFocus)    # so opening the window doesn't drop the caret into a search box
        self._built_dark_titlebar = False
        self._snip_loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)

        # sidebar
        sb = QWidget()
        sb.setObjectName("sidebarBox")
        sb.setAttribute(Qt.WA_StyledBackground, True)
        sb.setFixedWidth(212)
        sbl = QVBoxLayout(sb)
        sbl.setContentsMargins(0, 18, 0, 16)
        sbl.setSpacing(14)
        brow = QHBoxLayout()
        brow.setContentsMargins(20, 0, 0, 6)
        brow.setSpacing(10)
        mark = QLabel()
        mark.setObjectName("brandMark")
        mark.setPixmap(mark_pixmap(24))
        mark.setFixedSize(24, 24)
        brow.addWidget(mark)
        brand = QLabel("LocalFlow")
        brand.setObjectName("brand")
        brow.addWidget(brand)
        brow.addStretch(1)
        sbl.addLayout(brow)
        self.nav = QListWidget()
        self.nav.setObjectName("sidebar")
        self.nav.setFocusPolicy(Qt.NoFocus)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav.setIconSize(QSize(18, 18))
        sbl.addWidget(self.nav, 1)
        ver = QLabel(f"Version {__version__}")
        ver.setProperty("role", "faint")
        ver.setContentsMargins(22, 0, 0, 0)
        sbl.addWidget(ver)
        body.addWidget(sb)

        self.stack = QStackedWidget()
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self._build_config_banner())
        right.addWidget(self.stack, 1)
        body.addLayout(right, 1)
        self._page_index: dict[str, int] = {}
        for key, name, builder in (("home", "Home", self._build_home),
                                   ("transcriptions", "Transcriptions", self._build_transcriptions),
                                   (None, "Settings", None),
                                   ("general", "General", self._build_general),
                                   ("dictionary", "Dictionary", self._build_dictionary),
                                   ("snippets", "Snippets", self._build_snippets),
                                   ("styles", "Styles", self._build_styles),
                                   ("about", "About", self._build_about)):
            it = QListWidgetItem(name)
            if key is None:                       # group label between the app pages and the settings pages
                it.setFlags(Qt.NoItemFlags)
                it.setForeground(QColor(TEXT3))
                it.setData(Qt.UserRole, -1)
                self.nav.addItem(it)
                continue
            idx = self.stack.addWidget(builder())
            self._page_index[key] = idx
            it.setData(Qt.UserRole, idx)
            it.setIcon(nav_icon(key))
            self.nav.addItem(it)
        self._settings_pages = {self._page_index[k] for k in ("general", "dictionary", "snippets", "styles")}
        self.nav.currentRowChanged.connect(self._nav_changed)

        # bottom bar (settings pages only)
        bar = QWidget()
        bar.setObjectName("bottomBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        self.bottom_bar = bar
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(36, 12, 36, 12)
        bl.setSpacing(8)
        self.saved_label = QLabel("")
        self.saved_label.setObjectName("saved")
        bl.addWidget(self.saved_label)
        bl.addStretch(1)
        self.btn_close = _btn("Close", w=96)
        self.btn_save = _btn("Save", "primary", 110)
        self.btn_save.setDefault(True)
        bl.addWidget(self.btn_close)
        bl.addWidget(self.btn_save)
        right.addWidget(bar)
        self.btn_close.clicked.connect(self.close)
        self.btn_save.clicked.connect(self.save)

        self._saved_timer = QTimer(self)
        self._saved_timer.setSingleShot(True)
        self._saved_timer.timeout.connect(lambda: self.saved_label.setText(""))
        self.show_page("home")
        self.reload()
        # The first showEvent normally reloads again; when it follows right after this (the window was built to be
        # shown) and nothing changed, that second pass (Styles table, another device scan) is skipped.
        self._loaded_at: float | None = time.monotonic()
        self._loaded_cfg = copy.deepcopy(self.config.data)
        self._refresh_config_status()

    # ----- navigation -----
    def _nav_changed(self, row: int) -> None:
        it = self.nav.item(row)
        idx = it.data(Qt.UserRole) if it is not None else -1
        if idx is None or idx < 0:
            return
        self.stack.setCurrentIndex(idx)
        self.bottom_bar.setVisible(idx in self._settings_pages)
        self._refresh_last_ctx()

    def _goto_index(self, idx: int) -> None:
        for r in range(self.nav.count()):
            if self.nav.item(r).data(Qt.UserRole) == idx:
                self.nav.setCurrentRow(r)
                return

    def show_page(self, name: str) -> None:
        """Switch to a page by key ("home", "transcriptions", "general", ...). Never reloads the settings."""
        idx = self._page_index.get(name)
        if idx is not None:
            self._goto_index(idx)

    def current_page(self) -> str:
        idx = self.stack.currentIndex()
        return next((k for k, v in self._page_index.items() if v == idx), "")

    def _build_home(self) -> QWidget:
        from .home_ui import HomePage
        self.home_page = HomePage(getattr(self.app, "history", None))
        return self.home_page

    def _build_transcriptions(self) -> QWidget:
        from .transcripts_ui import TranscriptsPage
        self.transcripts_page = TranscriptsPage(self.app, self.config)
        return self.transcripts_page

    # ----- pages -----
    def _build_general(self) -> QWidget:
        sa, lay = _page("General", "Dictation basics. Changes apply when you press Save.")

        # --- input
        c = Card("Input")
        mods = QWidget()
        ml = QHBoxLayout(mods)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(8)
        self.mod_boxes: dict[str, QCheckBox] = {}
        for key, label in (("ctrl", "Ctrl"), ("alt", "Alt"), ("shift", "Shift"), ("win", "Win")):
            cb = KeyChip(label)
            cb.setObjectName("keyChip")
            cb.setCursor(Qt.PointingHandCursor)
            self.mod_boxes[key] = cb
            ml.addWidget(cb)
        ml.addStretch(1)
        c.add_row("Push-to-talk keys", "Hold these modifier keys together to dictate; release to insert. "
                  "Ctrl+Alt is the default.", mods, stack=True)
        self.handsfree_sw = Switch()
        self._handsfree_key = "space"       # the key turning the switch on saves (handsfree_key in config.json)
        self.handsfree_row = c.add_row(*_handsfree_text("Space"), self.handsfree_sw)
        self.handsfree_row.setToolTip("The key is handsfree_key in config.json (space, tab, enter or backspace).")
        self.mic_combo = _combo(0)
        c.add_row("Microphone", "Auto follows the Windows default recording device, even when you change it later.",
                  self.mic_combo, stack=True)
        self.outmute_sw = Switch()
        c.add_row("Mute speakers while dictating", "Mutes your default speakers while you hold the keys, so the "
                  "microphone only hears your voice. They unmute as soon as you let go. Devices that were already "
                  "muted stay muted.", self.outmute_sw)
        lay.addWidget(c)

        # --- command mode + paste last
        c = Card("Command mode")
        self.cmd_sw = Switch()
        c.add_row("Voice commands", "Hold the command keys and say what to do, like \"make this more formal\" or "
                  "\"translate to German\". With text selected it rewrites the selection, otherwise it writes the "
                  "answer at the cursor. Ask a question, like \"how many hours from 9 to 5?\", and the answer "
                  "shows in a card under the bar.", self.cmd_sw)
        self.ask_sw = Switch()
        c.add_row("Answer questions in the overlay", "Questions get their answer in a card under the bar instead of "
                  "being typed. Start with \"ask\" to always get a card, or \"write\" to always type.", self.ask_sw)
        self.calc_sw = Switch()
        c.add_row("Calculate with Python", "For conversions and maths, like \"convert one foot to inches\" or "
                  "\"15% tip on 84 dollars\", the AI writes a small Python script and LocalFlow runs it, so the "
                  "number is computed exactly instead of guessed.", self.calc_sw)
        self.web_sw = Switch()
        c.add_row("Search the web for questions", "Your question is sent to a search service and the top two "
                  "result pages are opened. Questions about selected text never search.", self.web_sw)
        self.searxng_edit = QLineEdit()
        self.searxng_edit.setPlaceholderText(SEARXNG_PLACEHOLDER)
        self.searxng_edit.setFixedWidth(CONTROL_W)
        self.searxng_edit.textChanged.connect(lambda _t: self._validate_cmd())
        c.add_row(SEARXNG_TITLE, SEARXNG_HINT, self.searxng_edit)
        self.discover_sw = Switch()
        discover_row = c.add_row(DISCOVER_TITLE, DISCOVER_HINT, self.discover_sw)
        # which server a question uses now (app state = saved settings); sits under the switch's hint
        self.search_status = _label("", role="faint")
        self.search_status.setObjectName("searchStatus")
        self.search_status.setWordWrap(True)
        self.search_status.setContentsMargins(0, 3, 0, 0)
        self.search_status.hide()
        discover_row.layout().itemAt(0).layout().addWidget(self.search_status)
        self._search_status_timer = QTimer(self)
        self._search_status_timer.setInterval(SEARCH_STATUS_MS)
        self._search_status_timer.timeout.connect(self._refresh_search_status)
        self.speak_sw = Switch()
        c.add_row("Speak answers", "Reads the answer card out loud. It stops as soon as you start a new recording "
                  "(tap the dictation keys to silence it). Uses about 2.6 GB of graphics memory while LocalFlow "
                  "runs, and is turned off in game mode.", self.speak_sw)
        self.voice_combo = _combo()
        from .tts import VOICES as _TTS_VOICES
        for val, lbl in _TTS_VOICES:
            self.voice_combo.addItem(lbl, val)
        c.add_row("Voice", "The voice that reads answers. Ryan and Aiden are native English speakers.",
                  self.voice_combo)
        self.tts_out_combo = _combo(0)
        c.add_row("Speak through", "Where spoken answers play. Windows default follows the device you pick in "
                  "Windows.", self.tts_out_combo, stack=True)
        box = QWidget()
        bl_ = QVBoxLayout(box)
        bl_.setContentsMargins(0, 0, 0, 0)
        bl_.setSpacing(6)
        cm = QHBoxLayout()
        cm.setSpacing(8)
        self.cmd_boxes: dict[str, QCheckBox] = {}
        for key, lbl in (("ctrl", "Ctrl"), ("alt", "Alt"), ("shift", "Shift"), ("win", "Win")):
            cb = KeyChip(lbl)
            cb.setObjectName("keyChip")
            cb.setCursor(Qt.PointingHandCursor)
            self.cmd_boxes[key] = cb
            cm.addWidget(cb)
        cm.addStretch(1)
        bl_.addLayout(cm)
        self.cmd_error = _label("", "fieldError", wrap=True)
        self.cmd_error.hide()
        bl_.addWidget(self.cmd_error)
        c.add_row("Command keys", "Hold these together for a command. They can't overlap the dictation keys. "
                  "Ctrl+Win is the default.", box, stack=True)
        self.paste_sw = Switch()
        self.paste_key = QLineEdit()
        self.paste_key.setReadOnly(True)
        self.paste_key.setFixedWidth(140)
        pk = QWidget()
        pkl = QHBoxLayout(pk)
        pkl.setContentsMargins(0, 0, 0, 0)
        pkl.setSpacing(16)
        pkl.addWidget(self.paste_key)
        pkl.addWidget(self.paste_sw)
        self.paste_key.setToolTip("To change the keys, edit paste_last in config.json.")
        row = c.add_row("Paste last transcript", "Press this shortcut to paste your last dictation again.", pk)
        row.setToolTip("To change the keys, edit paste_last in config.json.")
        self.ac_sw = Switch()
        c.add_row("Tab autocomplete", "While you type in a chat or email box, a gray guess of your next words "
                  "appears. Tab adds it, Backspace hides it for that sentence.", self.ac_sw)
        lay.addWidget(c)
        for cb in list(self.mod_boxes.values()) + list(self.cmd_boxes.values()):
            cb.toggled.connect(lambda _v: self._validate_cmd())
        self.cmd_sw.toggled.connect(lambda _v: self._validate_cmd())
        self.ask_sw.toggled.connect(lambda _v: self._validate_cmd())
        self.speak_sw.toggled.connect(lambda _v: self._validate_cmd())
        self.web_sw.toggled.connect(lambda _v: self._validate_cmd())

        # --- speech recognition
        c = Card("Speech recognition")
        self.lang_combo = _combo()
        for code, name in LANGUAGES:
            self.lang_combo.addItem(name, code)
        c.add_row("Language", "Spoken language, or let the model detect it.", self.lang_combo)
        # applied on its own through the app's engine switch (download first, swap once ready), never by Save
        self.engine_combo = _NoWheelCombo()
        self.engine_combo.setFixedWidth(CONTROL_W)
        for code, name in ENGINES:
            self.engine_combo.addItem(name, code)
        self.engine_combo.activated.connect(self._engine_picked)
        engine_row = c.add_row("Engine", ENGINE_HINT, self.engine_combo)
        self.model_combo = _combo()
        for code, name in MODELS:
            self.model_combo.addItem(name, code)
        self.model_row = c.add_row("Whisper model", "*.en models understand English only. Changing it reloads the "
                                   "model.", self.model_combo)
        # what is loaded now (GPU / CPU, memory-saving mode) or how a switch goes; under the hint like the search
        # status line
        self.speech_status = _label("", role="faint")
        self.speech_status.setObjectName("speechStatus")
        self.speech_status.setWordWrap(True)
        self.speech_status.setContentsMargins(0, 3, 0, 0)
        self.speech_status.hide()
        engine_row.layout().itemAt(0).layout().addWidget(self.speech_status)
        lay.addWidget(c)

        # --- output
        c = Card("Output")
        self.insert_combo = _combo()
        self.insert_combo.addItem("Paste (clipboard + Ctrl+V)", "paste")
        self.insert_combo.addItem("Type (simulated keystrokes)", "type")
        c.add_row("Insert method", "Paste is fastest and works almost everywhere; typing avoids the clipboard.",
                  self.insert_combo)
        self.restore_sw = Switch()
        c.add_row("Restore clipboard", "Put your previous clipboard contents back after pasting.", self.restore_sw)
        self.space_sw = Switch()
        c.add_row("Add trailing space", "Append a space after each dictation.", self.space_sw)
        self.nofield_sw = Switch()
        c.add_row("Copy when no text box", "If nothing you can type into is selected, put the dictation on the "
                  "clipboard and show a short notice instead.", self.nofield_sw)
        lay.addWidget(c)

        # --- AI cleanup
        c = Card("AI cleanup")
        self.cleanup_sw = Switch()
        c.add_row("Clean up with local AI", "Removes filler words and fixes punctuation using a small local model.",
                  self.cleanup_sw)
        self.llm_combo = _NoWheelCombo()      # the wheel would switch (and reload) models while scrolling
        self.llm_combo.setFixedWidth(CONTROL_W)
        self.llm_combo.currentIndexChanged.connect(lambda _i: self.llm_combo.setToolTip(self.llm_combo.currentText()))
        self.llm_combo.activated.connect(self._model_picked)
        c.add_row("Cleanup model", "The local model that does the cleanup (.gguf files in the models folder). "
                  "Applies right away: the model reloads in a few seconds, basic cleanup is used meanwhile.",
                  self.llm_combo)
        # reasoning: applied on its own (like the model dropdown), never through Save/_collect
        self.reason_spin = _FocusWheelSpin()
        self.reason_spin.setRange(REASONING_SPIN_MIN, REASONING_SPIN_MAX)
        self.reason_spin.setSingleStep(32)
        self.reason_spin.setSuffix(" tokens")
        self.reason_spin.setValue(REASONING_SPIN_DEFAULT)
        self.reason_spin.setFixedWidth(130)
        self.reason_spin.setToolTip("Most tokens the model may think for before it answers")
        self.reason_sw = Switch()
        self._reason_model = ""         # cleanup.model_path the two controls were filled for
        self._reason_shown = REASONING_SPIN_DEFAULT
        box = QWidget()
        hl = QHBoxLayout(box)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(12)
        hl.addWidget(self.reason_spin)
        hl.addWidget(self.reason_sw)
        c.add_row("Reasoning (smarter, slower)", "The model thinks before answering. Better on hard dictations, "
                  "slower. Applies to the selected model; it reloads.", box)
        self.reason_sw.toggled.connect(self._reasoning_toggled)
        self.reason_spin.editingFinished.connect(self._reasoning_budget_edited)
        self.minwords_spin = FocusWheelSpin()
        self.minwords_spin.setRange(0, 50)
        self.minwords_spin.setFixedWidth(90)
        c.add_row("Minimum words", "Utterances shorter than this skip the AI and are inserted as heard.",
                  self.minwords_spin)
        self.stream_sw = Switch()
        row = c.add_row("Transcribe while talking", "For long dictations (7 s+), finish sentences in the background "
                        "at natural pauses so text appears sooner after you release.", self.stream_sw)
        row.setToolTip("Pause thresholds are in config.json under \"streaming\".")
        lay.addWidget(c)

        # --- meetings + transcription
        c = Card("Meetings and audio files")
        self.meet_mic_combo = _combo(0)
        c.add_row("Meeting microphone", "Recorded as You. Same as dictation uses the microphone picked above.",
                  self.meet_mic_combo, stack=True)
        self.meet_out_combo = _combo(0)
        c.add_row("Other people's audio", "The speakers or headset you hear the meeting on. LocalFlow records what "
                  "plays there as Others.", self.meet_out_combo, stack=True)
        self.meet_style_combo = _combo()
        c.add_row("Meeting style", "Raw keeps the words as heard. A style runs AI cleanup on each turn.",
                  self.meet_style_combo)
        self.file_style_combo = _combo()
        c.add_row("Audio file style", "Preselected when you transcribe an audio file.", self.file_style_combo)
        lay.addWidget(c)

        # --- history
        c = Card("History")
        self.hist_sw = Switch()
        c.add_row("Save dictation history", "Keep what you dictate on the Home page. Usage numbers count either way.",
                  self.hist_sw)
        self.retention_combo = _combo()
        for days, lbl in RETENTION_CHOICES:
            self.retention_combo.addItem(lbl, days)
        c.add_row("Keep history for", "Older entries are deleted automatically.", self.retention_combo)
        self.hist_sw.toggled.connect(self.retention_combo.setEnabled)
        self.logtext_sw = Switch()
        c.add_row("Include dictated text in log",
                  "Write dictated text, window titles, and commands to localflow.log for debugging; turn this off "
                  "afterwards.", self.logtext_sw)
        self.log_clear = _btn("Clear log", "ghostDanger")
        self.log_clear.clicked.connect(self._clear_log)
        c.add_row("Log file",
                  "Empty localflow.log and delete its rotated copies, including any text logged by older versions.",
                  self.log_clear)
        lay.addWidget(c)

        # --- game mode
        c = Card("Game mode")
        self.game_sw = Switch()
        c.add_row("Free the GPU while gaming", "Unloads the speech and cleanup models when a listed game starts and "
                  "reloads them shortly after it closes. Only process names are checked.", self.game_sw)
        self.game_mode_combo = _combo()
        self.game_mode_combo.addItem("Dictation off", "off")
        self.game_mode_combo.addItem("Dictation on CPU (basic cleanup)", "cpu")
        c.add_row("While a game runs", "CPU dictation uses a small English model and no AI cleanup.",
                  self.game_mode_combo)
        w = QWidget()
        gl = QVBoxLayout(w)
        gl.setContentsMargins(0, 8, 0, 10)
        gl.setSpacing(10)
        hint = QLabel("Game process names (e.g. VALORANT-Win64-Shipping.exe).")
        hint.setObjectName("rowDesc")
        hint.setWordWrap(True)
        gl.addWidget(hint)
        self.game_list = QListWidget()
        self.game_list.setObjectName("plain")
        self.game_list.setMinimumHeight(90)
        self.game_list.setMaximumHeight(140)
        self.game_list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.game_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        gl.addWidget(self.game_list)
        r = QHBoxLayout()
        r.setSpacing(8)
        self.game_edit = QLineEdit()
        self.game_edit.setPlaceholderText("Add a process name...")
        self.game_edit.returnPressed.connect(self._add_game)
        add = _btn("Add", icon="plus", role="mini")
        add.clicked.connect(self._add_game)
        rm = _btn("Remove selected", "ghostDanger", icon="trash")
        rm.clicked.connect(self._remove_games)
        r.addWidget(self.game_edit, 1)
        r.addWidget(add)
        r.addWidget(rm)
        gl.addLayout(r)
        c.add_widget(w)
        lay.addWidget(c)

        # --- interface
        c = Card("Interface")
        self.overlay_sw = Switch()
        c.add_row("Show overlay", "The small waveform pill shown while recording.", self.overlay_sw)
        self.sounds_sw = Switch()
        c.add_row("Sounds", "Short start / stop / error cues.", self.sounds_sw)
        vol = QWidget()
        vl = QHBoxLayout(vol)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(10)
        self.vol_slider = FocusWheelSlider(Qt.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setFixedWidth(CONTROL_W - 50)
        self.vol_label = QLabel("25%")
        self.vol_label.setFixedWidth(40)
        self.vol_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.vol_slider.valueChanged.connect(lambda v: self.vol_label.setText(f"{v}%"))
        vl.addWidget(self.vol_slider)
        vl.addWidget(self.vol_label)
        c.add_row("Sound volume", "", vol)
        self.autostart_sw = Switch()
        c.add_row("Start at login", "Launch LocalFlow in the tray when you sign in to Windows.", self.autostart_sw)
        lay.addWidget(c)
        lay.addStretch(1)
        return sa

    def _build_dictionary(self) -> QWidget:
        sa, lay = _page("Dictionary", "Teach LocalFlow names, jargon and fixes for words it keeps getting wrong.")

        c = Card("Custom words")
        w = QWidget()
        wl = QVBoxLayout(w)
        wl.setContentsMargins(0, 8, 0, 10)
        wl.setSpacing(10)
        hint = QLabel("Names and terms to recognise and spell exactly (e.g. Kubernetes, Postgres, Alex).")
        hint.setObjectName("rowDesc")
        hint.setWordWrap(True)
        wl.addWidget(hint)
        self.words_list = QListWidget()
        self.words_list.setObjectName("plain")
        self.words_list.setMinimumHeight(150)
        self.words_list.setMaximumHeight(210)
        self.words_list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.words_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        wl.addWidget(self.words_list)
        r = QHBoxLayout()
        r.setSpacing(8)
        self.word_edit = QLineEdit()
        self.word_edit.setPlaceholderText("Add a word or phrase...")
        self.word_edit.returnPressed.connect(self._add_word)
        add = _btn("Add", icon="plus", role="mini")
        add.clicked.connect(self._add_word)
        rm = _btn("Remove selected", "ghostDanger", icon="trash")
        rm.clicked.connect(self._remove_words)
        r.addWidget(self.word_edit, 1)
        r.addWidget(add)
        r.addWidget(rm)
        wl.addLayout(r)
        c.add_widget(w)
        lay.addWidget(c)

        c = Card("Replacements")
        w = QWidget()
        rl = QVBoxLayout(w)
        rl.setContentsMargins(0, 8, 0, 10)
        rl.setSpacing(10)
        hint = QLabel("Rewrite what the model heard into what you want. Whole words, case-insensitive. "
                      "Double-click a cell to edit.")
        hint.setObjectName("rowDesc")
        hint.setWordWrap(True)
        rl.addWidget(hint)
        self.repl_table = _table(["Heard", "Replace with"])
        self.repl_table.setMinimumHeight(190)
        rl.addWidget(self.repl_table)
        r = QHBoxLayout()
        r.setSpacing(8)
        add = _btn("Add rule", "mini", icon="plus")
        add.clicked.connect(lambda: self._add_table_row(self.repl_table, "", ""))
        rm = _btn("Remove selected", "ghostDanger", icon="trash")
        rm.clicked.connect(lambda: self._remove_table_row(self.repl_table))
        r.addWidget(add)
        r.addWidget(rm)
        r.addStretch(1)
        rl.addLayout(r)
        c.add_widget(w)
        lay.addWidget(c)

        c = Card("Learn from your edits")
        self.learn_sw = Switch()
        c.add_row("Learn from my fixes", "When you fix a misheard word or name right after dictating (Jon to John), "
                  "LocalFlow spells it your way next time. Turn off to stop learning and stop using these.",
                  self.learn_sw)
        w = QWidget()
        ll = QVBoxLayout(w)
        ll.setContentsMargins(0, 8, 0, 10)
        ll.setSpacing(10)
        hint = QLabel("Fixes learned so far. Remove any that are wrong. Removing takes effect right away.")
        hint.setObjectName("rowDesc")
        hint.setWordWrap(True)
        ll.addWidget(hint)
        self.learned_list = QListWidget()
        self.learned_list.setObjectName("plain")
        self.learned_list.setMinimumHeight(120)
        self.learned_list.setMaximumHeight(210)
        self.learned_list.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.learned_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        ll.addWidget(self.learned_list)
        r = QHBoxLayout()
        r.setSpacing(8)
        self.learned_rm = _btn("Remove selected", "ghostDanger", icon="trash")
        self.learned_rm.clicked.connect(self._remove_learned)
        self.learned_clear = _btn("Clear all", "ghostDanger")
        self.learned_clear.clicked.connect(self._clear_learned)
        r.addWidget(self.learned_rm)
        r.addWidget(self.learned_clear)
        r.addStretch(1)
        ll.addLayout(r)
        c.add_widget(w)
        lay.addWidget(c)
        lay.addStretch(1)
        return sa

    def _build_snippets(self) -> QWidget:
        sa, lay = _page("Snippets", "Say a trigger phrase and LocalFlow inserts the full text instead.")
        c = Card("Snippets")
        w = QWidget()
        sl = QVBoxLayout(w)
        sl.setContentsMargins(0, 8, 0, 10)
        sl.setSpacing(10)
        self.snip_table = _table(["Trigger phrase", "Expands to"])
        self.snip_table.setMinimumHeight(190)
        self.snip_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.snip_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.snip_table.setColumnWidth(0, 230)
        sl.addWidget(self.snip_table)
        r = QHBoxLayout()
        r.setSpacing(8)
        add = _btn("Add snippet", "mini", icon="plus")
        add.clicked.connect(self._add_snippet)
        rm = _btn("Remove selected", "ghostDanger", icon="trash")
        rm.clicked.connect(lambda: self._remove_table_row(self.snip_table))
        r.addWidget(add)
        r.addWidget(rm)
        r.addStretch(1)
        sl.addLayout(r)
        lbl = QLabel("Expansion for the selected snippet (multi-line is fine)")
        lbl.setObjectName("rowDesc")
        sl.addWidget(lbl)
        self.snip_edit = QPlainTextEdit()
        self.snip_edit.setMinimumHeight(110)
        self.snip_edit.setMaximumHeight(160)
        self.snip_edit.setPlaceholderText("Select or add a snippet, then type what it should expand to...")
        self.snip_edit.setEnabled(False)
        sl.addWidget(self.snip_edit)
        c.add_widget(w)
        lay.addWidget(c)
        lay.addStretch(1)
        self.snip_table.currentCellChanged.connect(lambda r_, c_, pr, pc: self._snip_select(r_))
        self.snip_edit.textChanged.connect(self._snip_text_changed)
        self.snip_table.cellDoubleClicked.connect(lambda r_, c_: c_ == 1 and self.snip_edit.setFocus())
        return sa

    def _build_styles(self) -> QWidget:
        sa, lay = _page("Styles", "Choose how dictation is written in each app or browser tab. Profile rules are "
                                  "checked top to bottom and the first match wins. Changes apply when you press Save.")
        self._styles_page = sa

        # --- master switch
        c = Card("Automatic style")
        self.auto_sw = Switch()
        c.add_row("Auto style by app", "Pick the writing style from the app (and browser tab) you dictate into. "
                  "When off, everything uses the neutral style.", self.auto_sw)
        self.auto_sw.toggled.connect(lambda _v: self._update_test())
        lay.addWidget(c)

        # --- profiles
        c = Card("Profiles")
        w = QWidget()
        pl = QVBoxLayout(w)
        pl.setContentsMargins(0, 8, 0, 10)
        pl.setSpacing(10)
        hint = QLabel("Order matters: the first rule that matches wins, so put specific rules above general ones. "
                      "App = process names, comma separated (@browsers = all browsers). Title = regex matched "
                      "against the window title (case-insensitive); with both set, both must match. "
                      "Double-click a cell to edit.")
        hint.setObjectName("rowDesc")
        hint.setWordWrap(True)
        pl.addWidget(hint)
        self.rule_table = _table(["Name", "App", "Title regex", "Style"])
        self.rule_table.setMinimumHeight(320)
        hh = self.rule_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Interactive)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.Interactive)
        self.rule_table.setColumnWidth(0, 150)
        self.rule_table.setColumnWidth(3, 150)
        self.rule_table.itemChanged.connect(self._rule_item_changed)
        pl.addWidget(self.rule_table)

        r = QHBoxLayout()
        r.setSpacing(8)
        self.btn_rule_add = _btn("Add rule", "mini", icon="plus")
        self.btn_rule_add.clicked.connect(self._add_rule)
        self.btn_rule_last = _btn("Add rule for last used app", "mini", icon="plus")
        self.btn_rule_last.clicked.connect(self._add_last_app_rule)
        self.btn_rule_rm = _btn("Remove", "ghostDanger", icon="trash", tip="Remove the selected rule")
        self.btn_rule_rm.clicked.connect(self._remove_rule)
        self.btn_rule_up = _btn("", icon="up", tip="Move the selected rule up")
        self.btn_rule_up.clicked.connect(lambda: self._move_rule(-1))
        self.btn_rule_down = _btn("", icon="down", tip="Move the selected rule down")
        self.btn_rule_down.clicked.connect(lambda: self._move_rule(1))
        for b in (self.btn_rule_up, self.btn_rule_down):
            b.setFixedSize(32, 32)
            b.setProperty("role", "iconBox")
        for b in (self.btn_rule_add, self.btn_rule_last):
            r.addWidget(b)
        r.addStretch(1)
        for b in (self.btn_rule_up, self.btn_rule_down):
            r.addWidget(b)
        r.addSpacing(4)
        r.addWidget(self.btn_rule_rm)
        pl.addLayout(r)
        pl.addSpacing(8)

        t = QLabel("Test a window (uses the rules above, even before saving)")
        t.setObjectName("rowDesc")
        pl.addWidget(t)
        tr = QHBoxLayout()
        tr.setSpacing(8)
        self.test_exe = QLineEdit()
        self.test_exe.setPlaceholderText("Process, e.g. chrome.exe")
        self.test_exe.setFixedWidth(200)
        self.test_title = QLineEdit()
        self.test_title.setPlaceholderText("Window title, e.g. Inbox - Gmail - Google Chrome")
        self.test_result = QLabel("")
        self.test_result.setObjectName("testIdle")
        self.test_result.setMinimumWidth(180)
        tr.addWidget(self.test_exe)
        tr.addWidget(self.test_title, 1)
        pl.addLayout(tr)
        pl.addWidget(self.test_result)
        self.test_exe.textChanged.connect(lambda _t: self._update_test())
        self.test_title.textChanged.connect(lambda _t: self._update_test())
        c.add_widget(w)
        lay.addWidget(c)

        # --- style definitions
        c = Card("Styles")
        w = QWidget()
        sl = QVBoxLayout(w)
        sl.setContentsMargins(0, 8, 0, 10)
        sl.setSpacing(10)
        hint = QLabel('Styles are defined in config.json under "styles": each has a prompt, and optional '
                      "lowercase, strip_trailing_period, abbreviations, drop_apostrophes, capitalize and "
                      "examples. Edit the file to add or tweak one.")
        hint.setObjectName("rowDesc")
        hint.setWordWrap(True)
        sl.addWidget(hint)
        self.style_table = _table(["Name", "Description", "Behavior"])
        self.style_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.style_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.style_table.setFocusPolicy(Qt.NoFocus)
        sh = self.style_table.horizontalHeader()
        sh.setSectionResizeMode(0, QHeaderView.Interactive)
        sh.setSectionResizeMode(1, QHeaderView.Stretch)
        sh.setSectionResizeMode(2, QHeaderView.Interactive)
        self.style_table.setColumnWidth(0, 120)
        self.style_table.setColumnWidth(2, 250)
        sl.addWidget(self.style_table)
        r = QHBoxLayout()
        r.setSpacing(8)
        ob = _btn("Open config.json", "mini", icon="folder")
        ob.clicked.connect(self._open_config)
        rb = _btn("Reset profiles to defaults", "ghostDanger")
        rb.clicked.connect(self._reset_profiles)
        r.addWidget(ob)
        r.addWidget(rb)
        r.addStretch(1)
        sl.addLayout(r)
        c.add_widget(w)
        lay.addWidget(c)
        lay.addStretch(1)
        return sa

    # ----- styles page logic -----
    @staticmethod
    def _plist(rule: dict) -> list[str]:
        p = rule.get("process")
        if isinstance(p, str):
            p = [p]
        return [str(x).strip() for x in (p or []) if str(x).strip()]

    def _draft(self) -> _DraftCfg:
        return _DraftCfg(self.config, {"profiles": self._rules, "auto_style": self.auto_sw.isChecked()})

    def _load_styles_page(self) -> None:
        """Populate the Styles page from the config (discarding unsaved edits)."""
        cfg = self.config
        defs = cfg.get("styles", None) or _styles.DEFAULT_STYLES
        names = [n for n in defs if n != _styles.NEUTRAL]
        self._style_names = [_styles.NEUTRAL] + names
        self._rules = [copy.deepcopy(r) for r in (cfg.get("profiles", None) or []) if isinstance(r, dict)]
        self._rebuild_rules()
        self.style_table.setRowCount(0)
        for n in self._style_names:
            sd = defs.get(n) or _styles.DEFAULT_STYLES.get(n) or {}
            r = self.style_table.rowCount()
            self.style_table.insertRow(r)
            for col, txt in enumerate((n, str(sd.get("description", "")), _style_flags(sd))):
                it = QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                it.setToolTip(txt)
                self.style_table.setItem(r, col, it)
        self.style_table.setMinimumHeight(min(330, 48 + 40 * len(self._style_names)))
        self._refresh_last_ctx()

    def _rebuild_rules(self, select: int | None = None) -> None:
        """Re-render the rule table from the model (self._rules)."""
        t = self.rule_table
        self._rules_loading = True
        try:
            t.setRowCount(0)
            for rule in self._rules:
                r = t.rowCount()
                t.insertRow(r)
                t.setItem(r, 0, QTableWidgetItem(str(rule.get("name", ""))))
                procs = ", ".join(self._plist(rule))
                it = QTableWidgetItem(procs)
                it.setToolTip(procs)
                t.setItem(r, 1, it)
                it = QTableWidgetItem(str(rule.get("title", "") or ""))
                t.setItem(r, 2, it)
                self._flag_title(it)
                combo = _NoWheelCombo()
                combo.setEditable(True)
                combo.setInsertPolicy(QComboBox.NoInsert)
                combo.addItems(self._style_names)
                combo.setCurrentText(str(rule.get("style", "") or _styles.NEUTRAL))
                combo.currentTextChanged.connect(lambda txt, rule=rule: self._rule_style_changed(rule, txt))
                t.setCellWidget(r, 3, combo)
            if select is not None and 0 <= select < t.rowCount():
                t.setCurrentCell(select, 0)
            else:
                t.clearSelection()
        finally:
            self._rules_loading = False
        self._update_test()

    @staticmethod
    def _regex_error(pat: str) -> str:
        if not pat:
            return ""
        try:
            re.compile(pat, re.IGNORECASE)
            return ""
        except re.error as e:
            return f"Invalid regex: {e}"

    def _flag_title(self, item: QTableWidgetItem) -> bool:
        """Red text + tooltip on an invalid regex; returns True when the pattern is fine."""
        err = self._regex_error(item.text().strip())
        item.setForeground(QColor(DANGER) if err else QColor(TEXT))
        item.setToolTip(err or "Regex searched in the window title (case-insensitive)")
        return not err

    def _rule_item_changed(self, item: QTableWidgetItem) -> None:
        if self._rules_loading:
            return
        row, col = item.row(), item.column()
        if not (0 <= row < len(self._rules)):
            return
        rule = self._rules[row]
        txt = item.text()
        self._rules_loading = True   # setting tooltip/colour below re-emits itemChanged
        try:
            if col == 0:
                rule["name"] = txt.strip()
            elif col == 1:
                rule["process"] = [p.strip() for p in txt.split(",") if p.strip()]
                item.setToolTip(txt)
            elif col == 2:
                rule["title"] = txt.strip()
                self._flag_title(item)
        finally:
            self._rules_loading = False
        self._update_test()

    def _rule_style_changed(self, rule: dict, text: str) -> None:
        if self._rules_loading:
            return
        rule["style"] = text.strip()
        self._update_test()

    def _add_rule(self) -> None:
        self._rules.append({"name": "New rule", "style": _styles.NEUTRAL})
        self._rebuild_rules(select=len(self._rules) - 1)
        self.rule_table.scrollToBottom()
        self.rule_table.editItem(self.rule_table.item(len(self._rules) - 1, 0))

    def _remove_rule(self) -> None:
        r = self.rule_table.currentRow()
        if 0 <= r < len(self._rules):
            del self._rules[r]
            self._rebuild_rules(select=min(r, len(self._rules) - 1))

    def _move_rule(self, delta: int) -> None:
        r = self.rule_table.currentRow()
        n = r + delta
        if 0 <= r < len(self._rules) and 0 <= n < len(self._rules):
            self._rules[r], self._rules[n] = self._rules[n], self._rules[r]
            self._rebuild_rules(select=n)

    def _last_ctx(self) -> tuple[str, str]:
        if self._get_last_ctx is None:
            return "", ""
        try:
            exe, title = self._get_last_ctx() or ("", "")
            return str(exe or "").strip().lower(), str(title or "")
        except Exception:
            return "", ""

    def _refresh_last_ctx(self) -> None:
        exe, _title = self._last_ctx()
        ok = bool(exe)
        self.btn_rule_last.setEnabled(ok)
        self.btn_rule_last.setToolTip(f"New rule at the top for {exe}" if ok else
                                      "Available after you dictate into an app")

    def _add_last_app_rule(self) -> None:
        exe, title = self._last_ctx()
        self._refresh_last_ctx()
        if not exe:
            return
        # reuse an existing app-only rule for this exe instead of duplicating it
        for i, rule in enumerate(self._rules):
            if [p.lower() for p in self._plist(rule)] == [exe] and not rule.get("title"):
                self._rules.insert(0, self._rules.pop(i))
                break
        else:
            ctx = _styles.resolve(exe, title, self._draft())
            self._rules.insert(0, {"name": _styles.pretty_app(exe) or exe, "process": [exe], "style": ctx.style})
        self._rebuild_rules(select=0)
        self.rule_table.scrollToTop()

    def _update_test(self) -> None:
        exe, title = self.test_exe.text().strip(), self.test_title.text()
        if not exe and not title.strip():
            txt, ok = "Enter a process and/or window title to see which style would be used.", False
        else:
            try:
                ctx = _styles.resolve(exe, title, self._draft())
                if not ctx.auto:
                    txt = f"{ctx.style}  -  auto style is off"
                elif ctx.rule:
                    txt = f"{ctx.style}  -  rule: {ctx.rule}"
                else:
                    txt = f"{ctx.style}  -  no rule matched"
                ok = True
            except Exception as e:  # never let a bad rule break typing
                txt, ok = f"error: {e}", False
        self.test_result.setText(txt)
        name = "testOk" if ok else "testIdle"
        if self.test_result.objectName() != name:
            self.test_result.setObjectName(name)
            repolish(self.test_result)

    def _collect_profiles(self, quiet: bool = False) -> list[dict] | None:
        """Rule list for saving, or None (with a message unless quiet) when a rule has an invalid title regex."""
        out = []
        for i, rule in enumerate(self._rules):
            err = self._regex_error(str(rule.get("title", "") or "").strip())
            if err:
                if quiet:
                    return None
                self._goto_index(self.stack.indexOf(self._styles_page))
                self.rule_table.setCurrentCell(i, 2)
                self._flash(f"Rule '{rule.get('name') or i + 1}': {err}", ok=False)
                return None
            r = copy.deepcopy(rule)          # keeps extra keys such as "note"
            r["name"] = str(r.get("name", "") or "").strip()
            procs = self._plist(r)
            title = str(r.get("title", "") or "").strip()
            for k, v in (("process", procs), ("title", title)):
                if v:
                    r[k] = v
                else:
                    r.pop(k, None)
            r["style"] = _styles.canon_style(str(r.get("style", "") or ""))
            if not (r["name"] or procs or title):
                continue                      # blank row
            out.append(r)
        return out

    def _confirm(self, title: str, text: str, ok_text: str = "Yes") -> bool:
        """Themed yes/no (theme.ConfirmDialog). The first line is the question, the rest the detail."""
        head, _, rest = text.partition("\n")
        return _theme_confirm(self, title, head, ok_text, rest.strip(), danger=True)

    def _reset_profiles(self) -> None:
        if not self._confirm("Reset profiles", "Replace all profile rules with the built-in defaults?\n"
                             "Your own rules are discarded when you press Save.", "Reset profiles"):
            return
        self._rules = copy.deepcopy(_styles.DEFAULT_PROFILES)
        self._rebuild_rules()

    def _open_config(self) -> None:
        """Open config.json in the user's default app for .json; Notepad when there is none."""
        path = str(getattr(self.config, "path", None) or CONFIG_PATH)
        try:
            os.startfile(path)  # noqa: S606
        except Exception:
            try:
                import subprocess
                subprocess.Popen(["notepad.exe", path])
            except Exception:
                pass

    # ----- config.json trouble banner (Config.status()) -----
    def _build_config_banner(self) -> QWidget:
        """Warning strip above every page while config.json does not parse or can't be saved. Hidden otherwise."""
        bn = QWidget()
        bn.setObjectName("configBanner")
        bn.setAttribute(Qt.WA_StyledBackground, True)
        hl = QHBoxLayout(bn)
        hl.setContentsMargins(33, 14, 36, 14)       # 33 + the 3px amber edge lines the text up with the pages
        hl.setSpacing(12)
        ic = QLabel()
        ic.setPixmap(_pixmap("warn", 18, WARN))
        ic.setFixedSize(18, 20)
        ic.setAlignment(Qt.AlignTop)
        hl.addWidget(ic, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        self.banner_title = QLabel("")
        self.banner_title.setObjectName("bannerTitle")
        self.banner_title.setWordWrap(True)
        self.banner_body = QLabel("")
        self.banner_body.setObjectName("bannerBody")
        self.banner_body.setWordWrap(True)
        self.banner_body.setTextFormat(Qt.PlainText)
        self.banner_body.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.banner_body.setCursor(Qt.IBeamCursor)
        col.addWidget(self.banner_title)
        col.addWidget(self.banner_body)
        btns = QHBoxLayout()
        btns.setContentsMargins(0, 6, 0, 0)
        btns.setSpacing(8)
        self.banner_open = _btn(config_notice.OPEN_FILE, icon="folder")
        self.banner_reset = _btn(config_notice.RESET, "danger")
        self.banner_open.clicked.connect(self._open_config)
        self.banner_reset.clicked.connect(self._reset_config)
        btns.addWidget(self.banner_open)
        btns.addWidget(self.banner_reset)
        btns.addStretch(1)
        col.addLayout(btns)
        hl.addLayout(col, 1)
        self.config_banner = bn
        self._config_status: dict = {"broken": None, "save_error": None}
        bn.hide()
        return bn

    def _refresh_config_status(self) -> None:
        status_fn = getattr(self.config, "status", None)
        st = None
        if callable(status_fn):
            try:
                st = status_fn()
            except Exception:
                st = None
        self.set_config_status(st if isinstance(st, dict) else {})

    def set_config_status(self, status: dict) -> None:
        """Show, update or hide the config.json banner for a Config.status() dict (main thread). "broken" wins
        over "save_error"; neither hides the banner."""
        status = dict(status or {})
        was_broken = bool(getattr(self, "_config_status", {}).get("broken"))
        self._config_status = {"broken": status.get("broken"), "save_error": status.get("save_error")}
        if was_broken and not status.get("broken") and hasattr(self, "_form_cfg"):
            # the file was fixed (or reset): the form still shows the stand-in values; a Save now would write them
            self.reload()
            self._loaded_cfg = copy.deepcopy(self.config.data)
        broken, err = self._config_status["broken"], self._config_status["save_error"]
        if broken:
            title, body = config_notice.banner_broken(broken)
        elif err:
            title, body = config_notice.banner_save_failed(str(err))
        else:
            self.config_banner.hide()
            return
        self.banner_title.setText(title)
        self.banner_body.setText(body)
        self.banner_open.setVisible(True)
        self.banner_reset.setVisible(bool(broken))
        self.config_banner.show()

    def _reset_config(self) -> None:
        if not self._confirm(config_notice.RESET_CONFIRM_TITLE,
                             config_notice.reset_confirm(self._config_status.get("broken")), config_notice.RESET):
            return
        try:
            res = self.config.reset_to_defaults()
        except Exception:
            res = "no_copy"
        if res is True:
            res = "saved"
        if res not in ("saved", "unsaved"):            # no copy could be made: nothing changed
            self._refresh_config_status()
            self._flash(config_notice.RESET_FAILED, ok=False)
            return
        self.reload()
        self._loaded_cfg = copy.deepcopy(self.config.data)
        self._refresh_config_status()
        if res == "unsaved":                            # the defaults apply; writing them is retried
            self._flash(config_notice.RESET_NOT_SAVED, warn=True)

    def _build_about(self) -> QWidget:
        sa, lay = _page("About")
        c = Card("LocalFlow")
        v = QWidget()
        vl = QHBoxLayout(v)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(12)
        vl.addWidget(QLabel(f"Version {__version__}"))
        if getattr(self.app, "check_for_updates", None) is not None:
            ub = _btn("Check for updates", "mini")
            ub.clicked.connect(lambda: self.app.check_for_updates())
            vl.addWidget(ub)
        c.add_row("Version", "Local push-to-talk dictation.", v)
        # the folder this copy runs from: tells two LocalFlow copies apart (a source checkout and the installed one)
        for title, path in (("Program folder", PROJECT_DIR), ("Config file", CONFIG_PATH), ("Log file", LOG_PATH)):
            box = QWidget()
            bl = QHBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(8)
            le = QLineEdit(str(path))
            le.setReadOnly(True)
            le.setCursorPosition(0)
            ob = _btn("Show in folder", "mini", icon="folder")
            ob.clicked.connect(lambda _=False, p=path: self._reveal(p))
            bl.addWidget(le, 1)
            bl.addWidget(ob)
            c.add_row(title, "", box, stack=True)
        lay.addWidget(c)
        c = Card("Credits and privacy")
        credits = QLabel(CREDITS_HTML)
        credits.setObjectName("rowDesc")
        credits.setTextFormat(Qt.RichText)
        credits.setOpenExternalLinks(True)
        credits.setTextInteractionFlags(Qt.TextBrowserInteraction)
        credits.setWordWrap(True)
        credits.setContentsMargins(0, 8, 0, 8)
        c.add_widget(credits)
        privacy = QLabel(PRIVACY_TEXT)
        privacy.setObjectName("rowDesc")
        privacy.setWordWrap(True)
        privacy.setContentsMargins(0, 8, 0, 14)
        c.add_widget(privacy)
        self.credits_label, self.privacy_label = credits, privacy
        lay.addWidget(c)
        lay.addStretch(1)
        return sa

    # ----- helpers -----
    @staticmethod
    def _reveal(path) -> None:
        try:
            import subprocess
            p = Path(path)
            if p.exists():
                subprocess.Popen(["explorer", f"/select,{p}"])
            else:
                os.startfile(str(p.parent))  # noqa: S606
        except Exception:
            pass

    def _add_word(self) -> None:
        w = self.word_edit.text().strip()
        if not w:
            return
        existing = {self.words_list.item(i).text().lower() for i in range(self.words_list.count())}
        if w.lower() not in existing:
            self._append_word(w)
            self.words_list.scrollToBottom()
        self.word_edit.clear()

    def _append_word(self, w: str) -> None:
        it = QListWidgetItem(w)
        it.setFlags(it.flags() | Qt.ItemIsEditable)
        self.words_list.addItem(it)

    def _add_game(self) -> None:
        g = self.game_edit.text().strip()
        if not g:
            return
        existing = {self.game_list.item(i).text().lower() for i in range(self.game_list.count())}
        if g.lower() not in existing:
            self._append_game(g)
            self.game_list.scrollToBottom()
        self.game_edit.clear()

    def _append_game(self, g: str) -> None:
        it = QListWidgetItem(g)
        it.setFlags(it.flags() | Qt.ItemIsEditable)
        self.game_list.addItem(it)

    def _remove_games(self) -> None:
        for it in self.game_list.selectedItems():
            self.game_list.takeItem(self.game_list.row(it))

    def _remove_words(self) -> None:
        for it in self.words_list.selectedItems():
            self.words_list.takeItem(self.words_list.row(it))

    def _reload_learned(self) -> None:
        self.learned_list.clear()
        entries = learn.stored(self.config)
        for e in entries:
            n = learn._count(e)
            it = QListWidgetItem(f"{e['from']}  →  {e['to']}" + (f"  ({n}×)" if n > 1 else ""))
            it.setData(Qt.UserRole, [e["from"], e["to"]])
            self.learned_list.addItem(it)
        if not entries:
            it = QListWidgetItem("Nothing learned yet")
            it.setFlags(Qt.NoItemFlags)
            self.learned_list.addItem(it)
        self.learned_rm.setEnabled(bool(entries))
        self.learned_clear.setEnabled(bool(entries))

    def _remove_learned(self) -> None:
        # written straight to the config (not on Save): the learner adds to the same list in the background
        keys = [tuple(it.data(Qt.UserRole)) for it in self.learned_list.selectedItems() if it.data(Qt.UserRole)]
        if keys:
            learn.remove(self.config, keys)
            self._reload_learned()

    def _clear_log(self) -> None:
        # right away, not on Save: logs from older versions still hold dictated text
        if _theme_confirm(self, "Clear log", "Empty localflow.log and delete its rotated copies?", "Clear log",
                          "This can't be undone.", danger=True):
            try:
                logsetup.clear_log()
                done = "Log cleared"
            except OSError as e:
                logging.getLogger(__name__).warning("clearing the log failed (%s)", type(e).__name__)
                done = "Couldn't clear (file in use)"
            self.log_clear.setText(done)
            QTimer.singleShot(3000, self.log_clear, lambda: self.log_clear.setText("Clear log"))

    def _clear_learned(self) -> None:
        if _theme_confirm(self, "Clear learned fixes", "Forget every fix LocalFlow learned from your edits?",
                          "Clear all", "This can't be undone.", danger=True):
            learn.clear(self.config)
            self._reload_learned()

    def _add_table_row(self, table: QTableWidget, a: str, b: str, edit: bool = True) -> int:
        r = table.rowCount()
        table.insertRow(r)
        table.setItem(r, 0, QTableWidgetItem(a))
        table.setItem(r, 1, QTableWidgetItem(b))
        if edit:
            table.setCurrentCell(r, 0)
            table.editItem(table.item(r, 0))
        return r

    def _remove_table_row(self, table: QTableWidget) -> None:
        r = table.currentRow()
        if r >= 0:
            table.removeRow(r)

    # snippets: column 1 shows a one-line preview; the real text lives in the item's UserRole
    def _add_snippet(self) -> None:
        r = self._add_snippet_row("", "", edit=True)
        self.snip_table.setCurrentCell(r, 0)

    def _add_snippet_row(self, trigger: str, text: str, edit: bool = False) -> int:
        r = self.snip_table.rowCount()
        self.snip_table.insertRow(r)
        self.snip_table.setItem(r, 0, QTableWidgetItem(trigger))
        it = QTableWidgetItem(self._preview(text))
        it.setData(Qt.UserRole, text)
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
        self.snip_table.setItem(r, 1, it)
        if edit:
            self.snip_table.setCurrentCell(r, 0)
            self.snip_table.editItem(self.snip_table.item(r, 0))
        return r

    @staticmethod
    def _preview(text: str) -> str:
        return " ↵ ".join(ln.strip() for ln in text.splitlines() if ln.strip()) if text else ""

    def _snip_select(self, row: int) -> None:
        self._snip_loading = True
        try:
            if row < 0 or row >= self.snip_table.rowCount():
                self.snip_edit.setPlainText("")
                self.snip_edit.setEnabled(False)
            else:
                self.snip_edit.setEnabled(True)
                self.snip_edit.setPlainText(self.snip_table.item(row, 1).data(Qt.UserRole) or "")
        finally:
            self._snip_loading = False

    def _snip_text_changed(self) -> None:
        if self._snip_loading:
            return
        r = self.snip_table.currentRow()
        if r < 0:
            return
        it = self.snip_table.item(r, 1)
        txt = self.snip_edit.toPlainText()
        it.setData(Qt.UserRole, txt)
        it.setText(self._preview(txt))

    # ----- load / save -----
    def reload(self) -> None:
        """Populate every control from the current config."""
        cfg = self.config
        mods = {m.strip().lower() for m in str(cfg.get("hotkey", "ctrl+alt")).split("+")}
        for k, cb in self.mod_boxes.items():
            cb.setChecked(k in mods)
        hf = handsfree_key_name(cfg.get("handsfree_key", "space"))
        self._handsfree_key = hf or "space"
        self.handsfree_sw.setChecked(bool(hf))
        title, desc = _handsfree_text(fmt_chord(self._handsfree_key))
        for lbl in self.handsfree_row.findChildren(QLabel):
            if lbl.objectName() == "rowTitle":
                lbl.setText(title)
            elif lbl.objectName() == "rowDesc":
                lbl.setText(desc)

        # microphones and speakers: filled from the last scan now, refilled when a fresh one finishes
        self._fill_devices({"mic": cfg.get("mic.device", "") or "", "meet_mic": cfg.get("meetings.mic", "") or "",
                            "meet_out": cfg.get("meetings.output_device", "") or "",
                            "tts_out": cfg.get("command_mode.tts_device", "") or ""})
        self._scan_devices()

        _set_combo_data(self.lang_combo, cfg.get("stt.language", "en"))
        _set_combo_data(self.model_combo, cfg.get("stt.model", "large-v3-turbo"))
        self._sync_engine_picker()
        _set_combo_data(self.insert_combo, cfg.get("insert.mode", "paste"))
        self.restore_sw.setChecked(bool(cfg.get("insert.restore_clipboard", True)))
        self.space_sw.setChecked(bool(cfg.get("insert.trailing_space", False)))
        self.nofield_sw.setChecked(bool(cfg.get("insert.copy_when_no_field", True)))
        self.cleanup_sw.setChecked(bool(cfg.get("cleanup.enabled", True)))
        self.stream_sw.setChecked(bool(cfg.get("streaming.enabled", True)))
        self.game_sw.setChecked(bool(cfg.get("game_mode.enabled", True)))
        _set_combo_data(self.game_mode_combo, cfg.get("game_mode.while_active", "off"))
        self.game_list.clear()
        for g in cfg.get("game_mode.processes", []) or []:
            self._append_game(str(g))
        self.minwords_spin.setValue(int(cfg.get("cleanup.min_words", 4)))
        self._fill_models()
        self.overlay_sw.setChecked(bool(cfg.get("ui.overlay", True)))
        self.sounds_sw.setChecked(bool(cfg.get("ui.sounds", True)))
        self.outmute_sw.setChecked(bool(cfg.get("audio.mute_output_while_dictating", True)))
        self.vol_slider.setValue(int(round(float(cfg.get("ui.sound_volume", 0.25)) * 100)))
        try:
            self.autostart_sw.setChecked(bool(self._autostart_get()))
        except Exception:
            self.autostart_sw.setChecked(False)
        self._reload_new_general(cfg)

        # dictionary
        self.words_list.clear()
        for w in cfg.get("dictionary.words", []) or []:
            self._append_word(str(w))
        self.repl_table.setRowCount(0)
        for k, v in (cfg.get("dictionary.replacements", {}) or {}).items():
            self._add_table_row(self.repl_table, str(k), str(v), edit=False)
        self.repl_table.clearSelection()
        self.learn_sw.setChecked(bool(cfg.get("learning.enabled", True)))
        self._reload_learned()

        # snippets
        self.snip_table.setRowCount(0)
        for k, v in (cfg.get("snippets", {}) or {}).items():
            self._add_snippet_row(str(k), str(v))
        self.snip_table.clearSelection()
        self._snip_select(-1)

        # styles
        self.auto_sw.setChecked(bool(cfg.get("auto_style", True)))
        self._load_styles_page()
        self.saved_label.setText("")
        try:        # what the form shows, as Save serializes it: Save writes only what differs from it
            self._form_cfg = self._collect(quiet=True)
        except Exception:
            logging.getLogger(__name__).exception("recording the form's values failed; Save writes the whole form")
            self._form_cfg = None

    def _collect(self, quiet: bool = False) -> dict | None:
        """The form as config data, or None when something is invalid (with a message and that page shown, unless
        quiet: reload() uses quiet to record what the form shows, so Save can send only what was changed)."""
        mods = [k for k in ("ctrl", "alt", "shift", "win") if self.mod_boxes[k].isChecked()]
        if not mods:
            if quiet:
                return None
            self._flash("Pick at least one hotkey modifier", ok=False)
            self.show_page("general")
            return None
        words, seen = [], set()
        for i in range(self.words_list.count()):
            w = self.words_list.item(i).text().strip()
            if w and w.lower() not in seen:
                seen.add(w.lower())
                words.append(w)
        games, gseen = [], set()
        for i in range(self.game_list.count()):
            g = self.game_list.item(i).text().strip()
            if g and g.lower() not in gseen:
                gseen.add(g.lower())
                games.append(g)
        repl = {}
        for r in range(self.repl_table.rowCount()):
            a = (self.repl_table.item(r, 0).text() if self.repl_table.item(r, 0) else "").strip()
            b = (self.repl_table.item(r, 1).text() if self.repl_table.item(r, 1) else "").strip()
            if a:
                repl[a] = b
        snips = {}
        for r in range(self.snip_table.rowCount()):
            a = (self.snip_table.item(r, 0).text() if self.snip_table.item(r, 0) else "").strip()
            txt = self.snip_table.item(r, 1).data(Qt.UserRole) or ""
            if a and txt:
                snips[a] = txt
        cmd_on = self.cmd_sw.isChecked()
        cmd_mods = [k for k in ("ctrl", "alt", "shift", "win") if self.cmd_boxes[k].isChecked()]
        err = self._validate_cmd()
        if cmd_on and err:
            if quiet:
                return None
            self._flash(err, ok=False)
            self.show_page("general")
            return None
        profiles = self._collect_profiles(quiet)
        if profiles is None:
            return None
        return {
            "hotkey": "+".join(mods),
            "handsfree_key": self._handsfree_key if self.handsfree_sw.isChecked() else "none",
            "mic": {"device": self.mic_combo.currentData() or ""},
            "audio": {"mute_output_while_dictating": self.outmute_sw.isChecked()},
            "stt": {"model": self.model_combo.currentData(), "language": self.lang_combo.currentData()},
            "insert": {"mode": self.insert_combo.currentData(),
                       "restore_clipboard": self.restore_sw.isChecked(),
                       "trailing_space": self.space_sw.isChecked(),
                       "copy_when_no_field": self.nofield_sw.isChecked()},
            "cleanup": {"enabled": self.cleanup_sw.isChecked(), "min_words": self.minwords_spin.value()},
            "streaming": {"enabled": self.stream_sw.isChecked()},
            "game_mode": {"enabled": self.game_sw.isChecked(), "processes": games,
                          "while_active": self.game_mode_combo.currentData() or "off"},
            "ui": {"overlay": self.overlay_sw.isChecked(), "sounds": self.sounds_sw.isChecked(),
                   "sound_volume": round(self.vol_slider.value() / 100.0, 2)},
            "dictionary": {"words": words, "replacements": repl},
            "learning": {"enabled": self.learn_sw.isChecked()},     # corrections are written by learn.py only
            "snippets": snips,
            "auto_style": self.auto_sw.isChecked(),
            "profiles": profiles,
            # an invalid combo with command mode off is not saved (the stored one stays)
            "command_mode": {"enabled": cmd_on, "answer_questions": self.ask_sw.isChecked(),
                             "run_python": self.calc_sw.isChecked(),
                             "web_search": self.web_sw.isChecked(),
                             "searxng_url": self.searxng_edit.text().strip(),
                             "searxng_discover": self.discover_sw.isChecked(),
                             "speak_answers": self.speak_sw.isChecked(),
                             "tts_voice": self.voice_combo.currentData() or "Ryan",
                             "tts_device": self.tts_out_combo.currentData() or "",
                             **({"hotkey": "+".join(cmd_mods)} if not err else {})},
            "paste_last": {"enabled": self.paste_sw.isChecked()},
            "autocomplete": {"enabled": self.ac_sw.isChecked()},
            "meetings": {"mic": self.meet_mic_combo.currentData() or "",
                         "output_device": self.meet_out_combo.currentData() or "",
                         "style": self.meet_style_combo.currentData() or "raw"},
            "transcripts": {"file_style": self.file_style_combo.currentData() or "raw"},
            "history": {"enabled": self.hist_sw.isChecked(),
                        "retention_days": self.retention_combo.currentData() or 0},
            "log": {"include_text": self.logtext_sw.isChecked()},
        }

    def _validate_cmd(self) -> str:
        """Inline check of the command keys against the dictation keys; returns the error ("" = fine)."""
        dic = [k for k, cb in self.mod_boxes.items() if cb.isChecked()]
        cmd = [k for k, cb in self.cmd_boxes.items() if cb.isChecked()]
        err = command_combo_error(dic, cmd)
        on = self.cmd_sw.isChecked()
        for cb in self.cmd_boxes.values():
            cb.setEnabled(on)
        self.ask_sw.setEnabled(on)
        self.calc_sw.setEnabled(on)
        speak = on and self.ask_sw.isChecked()
        self.speak_sw.setEnabled(speak)
        self.web_sw.setEnabled(speak)                   # web search is for questions (the answer card)
        web = speak and self.web_sw.isChecked()
        self.searxng_edit.setEnabled(web)
        self.discover_sw.setEnabled(web and not self.searxng_edit.text().strip())   # automatic = empty address
        self.voice_combo.setEnabled(speak and self.speak_sw.isChecked())
        self.tts_out_combo.setEnabled(speak and self.speak_sw.isChecked())
        self.cmd_error.setText(err)
        self.cmd_error.setVisible(bool(err) and on)
        return err

    def _reload_new_general(self, cfg) -> None:
        cmd = parse_mods(cfg.get("command_mode.hotkey", "ctrl+win"))
        for k, cb in self.cmd_boxes.items():
            cb.setChecked(k in cmd)
        self.cmd_sw.setChecked(bool(cfg.get("command_mode.enabled", True)))
        self.ask_sw.setChecked(bool(cfg.get("command_mode.answer_questions", True)))
        self.calc_sw.setChecked(bool(cfg.get("command_mode.run_python", True)))
        self.speak_sw.setChecked(bool(cfg.get("command_mode.speak_answers", True)))
        self.web_sw.setChecked(bool(cfg.get("command_mode.web_search", False)))
        self.searxng_edit.setText(str(cfg.get("command_mode.searxng_url", "") or ""))
        self.discover_sw.setChecked(bool(cfg.get("command_mode.searxng_discover", True)))
        v = str(cfg.get("command_mode.tts_voice", "Ryan") or "Ryan")
        i = next((k for k in range(self.voice_combo.count())
                  if str(self.voice_combo.itemData(k)).lower() == v.lower()), 0)
        self.voice_combo.setCurrentIndex(i)
        self.paste_sw.setChecked(bool(cfg.get("paste_last.enabled", True)))
        self.ac_sw.setChecked(bool(cfg.get("autocomplete.enabled", True)))
        self.paste_key.setText(fmt_chord(cfg.get("paste_last.hotkey", "alt+shift+z")) or "-")
        self._validate_cmd()

        names = transcript_style_names(cfg)
        for combo, key in ((self.meet_style_combo, "meetings.style"), (self.file_style_combo, "transcripts.file_style")):
            combo.clear()
            for n in names:
                combo.addItem("Raw (no cleanup)" if n == "raw" else n, n)
            _set_combo_data(combo, str(cfg.get(key, "raw") or "raw"))

        self.hist_sw.setChecked(bool(cfg.get("history.enabled", True)))
        try:
            days = int(float(cfg.get("history.retention_days", 0) or 0))
        except Exception:
            days = 0
        _set_combo_data(self.retention_combo, days, f"{days} days")
        self.retention_combo.setEnabled(self.hist_sw.isChecked())
        self.logtext_sw.setChecked(bool(cfg.get("log.include_text", False)))

    def _fill_models(self) -> None:
        cur = self.config.get("cleanup.model_path", "")
        combo = self.llm_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            idx = -1
            for f, label in list_model_choices():     # + downloadable models not fetched yet ("(download, 1.7 GB)")
                path = f"models/{f}"
                combo.addItem(label, path)
                if idx < 0 and same_model(cur, path):
                    idx = combo.count() - 1
            if idx < 0 and cur:
                combo.addItem(f"{model_display_name(cur)} (current)", cur)
                idx = combo.count() - 1
            combo.setCurrentIndex(idx)
        finally:
            combo.blockSignals(False)
        self._fill_reasoning()

    def refresh_cleanup_model(self) -> None:
        """The cleanup model changed elsewhere (tray): show it and its reasoning setting."""
        self._fill_models()

    # ----- reasoning (cleanup.model_reasoning[<model file>]) -----
    def _reasoning_entry(self) -> tuple[str, str, Optional[str], dict]:
        """(model path, model file name, existing key matching it case-insensitively or None, the map)."""
        path = str(self.config.get("cleanup.model_path", "") or "")
        fname = Path(path).name if path else ""
        table = self.config.get("cleanup.model_reasoning", {})
        table = table if isinstance(table, dict) else {}
        key = next((k for k in table if fname and str(k).lower() == fname.lower()), None)
        return path, fname, key, table

    def _fill_reasoning(self) -> None:
        path, fname, key, table = self._reasoning_entry()
        entry = table.get(key) if key is not None else None
        entry = entry if isinstance(entry, dict) else {}
        try:
            budget = int(entry.get("budget", REASONING_SPIN_DEFAULT))
        except (TypeError, ValueError, OverflowError):
            budget = REASONING_SPIN_DEFAULT
        budget = max(REASONING_SPIN_MIN, min(REASONING_SPIN_MAX, budget))
        for w in (self.reason_sw, self.reason_spin):
            w.blockSignals(True)
        try:
            self.reason_sw.setChecked(entry.get("enabled") is True)
            self.reason_spin.setValue(budget)
        finally:
            for w in (self.reason_sw, self.reason_spin):
                w.blockSignals(False)
        self._reason_model = path
        self._reason_shown = self.reason_spin.value()
        self.reason_sw.setEnabled(bool(fname))
        self.reason_spin.setEnabled(bool(fname))

    def _reasoning_stale(self) -> bool:
        """The model changed since the controls were filled (tray switch): show the new model's setting instead."""
        if same_model(self._reason_model, self.config.get("cleanup.model_path", "")) or \
                self._reason_model == self.config.get("cleanup.model_path", ""):
            return False
        self._fill_models()
        self._flash("The cleanup model changed - showing its setting", ok=False)
        return True

    def _write_reasoning(self, enabled: bool, budget: int) -> bool:
        path, fname, key, table = self._reasoning_entry()
        if not fname:
            return False
        table = copy.deepcopy(table)
        k = key if key is not None else fname
        entry = dict(table[k]) if isinstance(table.get(k), dict) else {}
        entry["enabled"] = bool(enabled)
        entry["budget"] = int(budget)
        table[k] = entry
        try:
            self.config.set("cleanup.model_reasoning", table)     # saved; the app restarts llama-server
        except Exception as e:
            self._flash(f"Could not change reasoning: {e}", ok=False)
            return False
        return True

    def _reasoning_toggled(self, on: bool) -> None:
        if self._reasoning_stale():
            return
        if self._write_reasoning(on, self.reason_spin.value()):
            self._reason_shown = self.reason_spin.value()
            name = model_display_name(self._reason_model)
            self._flash(f"Reasoning {'on' if on else 'off'} - reloading {name}...", ok=True)

    def _reasoning_budget_edited(self) -> None:
        v = self.reason_spin.value()
        if v == self._reason_shown:
            return
        if self._reasoning_stale():
            return
        on = self.reason_sw.isChecked()
        if self._write_reasoning(on, v):     # while off it is only saved: the app reloads when the budget in use changes
            self._reason_shown = v
            if on:
                self._flash(f"Reasoning budget {v} tokens - reloading {model_display_name(self._reason_model)}...",
                            ok=True)
            else:
                self._flash(f"Reasoning budget set to {v} tokens (used when reasoning is on)", ok=True)

    def _model_picked(self, i: int) -> None:
        # applied on its own (not through Save/_collect), so a stale dropdown can never undo a tray switch
        path = self.llm_combo.itemData(i)
        if not path:
            return
        info = modeldl.lookup(Path(path).name)
        missing = info is not None and not resolve_path(path).is_file()
        if same_model(self.config.get("cleanup.model_path", ""), path):
            # picked again: retry a download that failed (the app ignores it if one is running or AI cleanup is off)
            if missing and self.app is not None and self.config.get("cleanup.enabled", True):
                try:
                    self.app.select_cleanup_model(Path(path).name)
                    self._flash(f"Downloading {model_display_name(path)} ({modeldl.gb(info.size)} GB) - it loads "
                                "when the download is done", ok=True)
                except Exception as e:
                    self._flash(f"Could not start the download: {e}", ok=False)
            return
        if missing and self.app is not None and self.config.get("cleanup.enabled", True) and \
                resolve_path(self.config.get("cleanup.model_path", "")).is_file():
            # the app downloads it first and switches once it is verified; the current model stays selected meanwhile
            try:
                self.app.select_cleanup_model(Path(path).name)
                self._flash(f"Downloading {model_display_name(path)} ({modeldl.gb(info.size)} GB) - still using "
                            f"{model_display_name(self.config.get('cleanup.model_path', ''))} until ready", ok=True)
            except Exception as e:
                self._flash(f"Could not start the download: {e}", ok=False)
            self.refresh_cleanup_model()
            return
        try:
            self.config.set("cleanup.model_path", path)
        except Exception as e:
            self._flash(f"Could not switch model: {e}", ok=False)
            return
        self._fill_reasoning()
        if missing:
            if self.config.get("cleanup.enabled", True):
                self._flash(f"Downloading {model_display_name(path)} ({modeldl.gb(info.size)} GB) - it loads when "
                            "the download is done", ok=True)
            else:
                self._flash(f"{model_display_name(path)} downloads when AI cleanup is turned on", ok=True)
        else:
            self._flash(f"Loading {model_display_name(path)}...", ok=True)

    def save(self) -> bool:
        data = self._collect()
        if data is None:
            return False
        try:
            want = self.autostart_sw.isChecked()
            try:
                cur = bool(self._autostart_get())
            except Exception:
                cur = None
            if cur is None or cur != want:
                self._autostart_set(want)
            base = getattr(self, "_form_cfg", None)
            self.config.update(_form_changes(data, base) if isinstance(base, dict) else data)
            if isinstance(base, dict) and self._form_cfg is base:     # not reloaded meanwhile (a live fix)
                self._form_cfg = copy.deepcopy(data)
        except Exception as e:  # keep the window usable
            self._flash(f"Save failed: {e}", ok=False)
            return False
        self._refresh_config_status()
        st = self._config_status
        lang = self.config.get("stt.language", "en")
        if st.get("broken"):
            self._flash(config_notice.SAVED_NOT_WRITTEN, warn=True)
        elif st.get("save_error"):
            self._flash(config_notice.SAVED_WRITE_FAILED, warn=True)
        elif engine_of(self.config) == "voz" and not voz_supports(lang):
            self._flash(ENGINE_SAVE_LANGUAGE.format(lang=self._language_name(lang)), warn=True)
        else:
            self._flash("✓  Saved", ok=True)
        self._refresh_search_status()
        return True

    def _flash(self, text: str, ok: bool = True, warn: bool = False) -> None:
        """Message in the bottom bar: green (ok), amber (warn: applied, but with a catch) or red (failed)."""
        ok = ok and not warn
        self.saved_label.setObjectName("savedWarn" if warn else "saved" if ok else "savedErr")
        self.saved_label.setStyleSheet("")  # force re-polish for the new objectName
        self.saved_label.style().unpolish(self.saved_label)
        self.saved_label.style().polish(self.saved_label)
        self.saved_label.setText(text)
        self._saved_timer.start(2600 if ok else 4500)

    def _refresh_search_status(self) -> None:
        """Status line under the Tailscale switch: hidden without an app or with web search off."""
        st = None
        if self.app is not None:
            try:
                st = self.app.search_server_status()
            except Exception:
                st = None
        text = search_status_text(st)
        self.search_status.setText(text)
        self.search_status.setVisible(bool(text))
        self._refresh_speech_status()

    # ----- device pickers -----
    def _fill_devices(self, want: dict) -> None:
        """Fill the four device pickers from the last scan and select ``want`` ("mic", "meet_mic", "meet_out",
        "tts_out" -> device name, "" = the default entry). Until the first scan is done a saved device is shown by
        its plain name; after that, one that is missing reads "(not connected)"."""
        known = self._devices is not None
        mics, default_mic, devs = self._devices if known else ([], "", {})

        def put(combo: QComboBox, first: str, names, cur: str) -> None:
            combo.clear()
            combo.addItem(first, "")
            seen = set()
            for n in names or []:
                if n and n not in seen:
                    seen.add(n)
                    combo.addItem(n, n)
            if cur:
                _set_combo_data(combo, cur, f"{cur} (not connected)" if known else cur)
            else:
                combo.setCurrentIndex(0)

        match = self.config.get("mic.match", "") or ""
        win = f"Windows default: {default_mic or 'none found'}" if known else "Windows default"
        put(self.mic_combo, f"Auto (match '{match}', else {win})" if match else f"Auto ({win})", mics,
            want.get("mic", ""))
        put(self.meet_mic_combo, "Same as dictation", devs.get("inputs"), want.get("meet_mic", ""))
        d_out = devs.get("default_output") or ""
        out_first = f"Windows default ({d_out})" if d_out else "Windows default output"
        put(self.meet_out_combo, out_first, devs.get("outputs"), want.get("meet_out", ""))
        put(self.tts_out_combo, out_first, devs.get("outputs"), want.get("tts_out", ""))

    def _device_picks(self) -> dict:
        return {"mic": self.mic_combo.currentData() or "", "meet_mic": self.meet_mic_combo.currentData() or "",
                "meet_out": self.meet_out_combo.currentData() or "", "tts_out": self.tts_out_combo.currentData() or ""}

    def _scan_devices(self) -> None:
        """List microphones and speakers on a background thread. PortAudio takes a few hundred ms on Windows and
        this ran on every open, freezing the window; the pickers now refill when the scan is done."""
        if self._dev_scan is not None and self._dev_scan.is_alive():
            return              # one is running; its result is on the way
        get_mics, get_default, get_devices = self._get_mics, self._get_default_mic, self._get_devices
        relay = self._dev_relay

        def safe(fn, empty):
            if fn is None:
                return empty
            try:
                return fn() or empty
            except Exception:
                return empty

        def work():
            res = ([str(m) for m in safe(get_mics, []) if m], str(safe(get_default, "")), safe(get_devices, {}))
            try:
                relay.ready.emit(res)
            except RuntimeError:
                pass            # the window is gone
        self._dev_scan = threading.Thread(target=work, name="settings-devices", daemon=True)
        self._dev_scan.start()

    def _on_devices(self, res) -> None:
        picks = self._device_picks()        # keep what is selected now (the saved values, or a pick just made)
        self._devices = res
        self._fill_devices(picks)

    def _refresh_speech_status(self) -> None:
        """What is in use now; while a switch runs, its progress; after one failed, why (above what is in use)."""
        sw = self._switcher()
        now = speech_status_text(getattr(self.app, "stt", None) if self.app is not None else None)
        try:
            switch = sw.status_text() if sw is not None else ""
            busy = bool(sw is not None and sw.busy())
        except Exception:
            switch, busy = "", False
        if busy:
            text = switch
        elif switch:
            text = f"{switch}\n{now}" if now else switch
        else:
            text = now
        self.speech_status.setText(text)
        self.speech_status.setVisible(bool(text))
        self._sync_engine_picker()

    # ----- speech engine picker -----
    def _switcher(self):
        return getattr(self.app, "engines", None) if self.app is not None else None

    def _sync_engine_picker(self) -> None:
        """Picker shows the configured engine (a switch changes it only once the new engine is ready); disabled
        while a switch runs. The Whisper model row only shows for Whisper."""
        sw = self._switcher()
        busy = bool(sw is not None and sw.busy())
        eng = engine_of(self.config)
        if not self.engine_combo.view().isVisible() and self.engine_combo.currentData() != eng:
            _set_combo_data(self.engine_combo, eng)
        self.engine_combo.setEnabled(not busy)
        self.model_row.setVisible(eng == "whisper")

    def _language_name(self, code) -> str:
        return dict(LANGUAGES).get(str(code or ""), str(code or "?"))

    def _engine_picked(self, i: int) -> None:
        target = self.engine_combo.itemData(i)
        cur = engine_of(self.config)
        if not target or target == cur:
            return
        lang = self.lang_combo.currentData() or self.config.get("stt.language", "en")
        if target == "voz" and not voz_supports(lang):
            self._flash(ENGINE_VOZ_LANGUAGE.format(lang=self._language_name(lang)), ok=False)
            _set_combo_data(self.engine_combo, cur)
            return
        if target == "voz" and not voz_supports(self.config.get("stt.language", "en")):
            self._flash("Save the new language first, then pick Voz.", ok=False)
            _set_combo_data(self.engine_combo, cur)
            return
        if self.app is None or getattr(self.app, "switch_engine", None) is None:
            _set_combo_data(self.engine_combo, cur)
            return
        try:
            why = self.app.switch_engine(target)
        except Exception as e:
            why = f"Could not start the switch: {e}"
        _set_combo_data(self.engine_combo, cur)     # the config (and this picker) changes once the new one works
        if why:
            self._flash(why, ok=False)
        else:
            name = dict(ENGINES).get(target, target)
            self._flash(f"Downloading {name}. Still using {dict(ENGINES).get(cur, cur)} until it is ready.", ok=True)
        self._refresh_speech_status()

    # ----- window behaviour -----
    def hideEvent(self, e):
        self._search_status_timer.stop()
        super().hideEvent(e)

    def showEvent(self, e):
        if not self._built_dark_titlebar:
            enable_dark_titlebar(self)
            self._built_dark_titlebar = True
        if not e.spontaneous():
            if not self._fresh_from_init():
                self.reload()
            self._loaded_at = None
        super().showEvent(e)
        self._refresh_search_status()
        if self.app is not None:
            self._search_status_timer.start()
        if not e.spontaneous():
            QTimer.singleShot(0, self.setFocus)

    FRESH_S = 2.0       # a first show this soon after the constructor, with the config unchanged, skips reload()

    def _fresh_from_init(self) -> bool:
        """True when the constructor's reload() is still current: first show, soon after, config unchanged. A window
        built ahead of time (app prebuild) is shown much later, so it reloads like any other open."""
        return (self._loaded_at is not None and time.monotonic() - self._loaded_at < self.FRESH_S
                and self.config.data == self._loaded_cfg)

    def closeEvent(self, e):
        e.ignore()
        self.hide()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(e)


# ---------------------------------------------------------------- demo
if __name__ == "__main__":
    import sys

    from .config import Config

    tmp = Path(tempfile.gettempdir()) / "localflow_demo_config.json"
    cfg = Config(path=tmp)
    cfg.update({"dictionary": {"words": ["Kubernetes", "Postgres", "Alex", "Qwen"],
                               "replacements": {"jason": "JSON", "get hub": "GitHub", "pie torch": "PyTorch"}},
                "snippets": {"my email": "you@example.com",
                             "sign off": "Best regards,\nAlex"}})
    state = {"auto": False}
    app = QApplication(sys.argv)
    apply_theme(app)
    w = SettingsWindow(cfg, lambda: ["Microphone (USB Audio Device)", "Headset Mic (Realtek Audio)",
                                     "Line In (USB Audio)"],
                       lambda: state["auto"], lambda v: state.update(auto=v),
                       lambda: ("discord.exe", "general - Discord"))
    w.show()
    sys.exit(app.exec())
