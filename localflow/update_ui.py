"""Update prompt + controller: checks GitHub in the background, offers the new version, downloads its setup
program with a progress bar, then starts it and quits so setup can replace this copy (see updater.py)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QProgressBar, QSystemTrayIcon, QVBoxLayout, QWidget

from . import updater
from .theme import (DARK_QSS, SURFACE, _dark_palette, _set_window_icon, btn, enable_dark_titlebar, label)

log = logging.getLogger(__name__)

LAUNCH_DELAY_MS = 15_000            # first check after start
TICK_MS = 10 * 60 * 1000            # then this timer compares the wall clock with the last check (sleep-proof)
DEFAULT_INTERVAL_H = 4.0            # updates.check_interval_hours: hours between successful checks...
MIN_INTERVAL_H = 1.0                # ...never less than this (GitHub allows 60 unauthenticated requests per hour)
RETRY_S = 30 * 60                   # a failed check (offline, GitHub error) is retried after 30 min
DEFER_MS = 60_000                   # the "update available" balloon waits while dictating / recording / in game mode
# overlay pill after a dictation (state "update"). The click opens the offer window, it does not install: "view"
NOTICE_FMT = "Update {version} available - click to view"
NOTICE_EVERY_S = 4 * 3600           # the pill notice for the same version at most this often


class UpdateDialog(QDialog):
    """One themed window for every update state: offer, downloading, waiting, installing, error, message."""

    def __init__(self, ctl: "UpdateController"):
        super().__init__(None)
        self.ctl = ctl
        self.setObjectName("confirm")
        self.setWindowTitle("LocalFlow update")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setPalette(_dark_palette())
        self.setStyleSheet(DARK_QSS)
        _set_window_icon(self)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setMinimumWidth(440)
        self.setMaximumWidth(540)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(24, 22, 24, 22)
        bl.setSpacing(8)
        self.title = label("", "dialogTitle", wrap=True)
        self.text = label("", "dialogText", wrap=True)
        self.notes = label("", role="faint", wrap=True)
        self.notes.setTextFormat(Qt.PlainText)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.status = label("", role="muted", wrap=True)
        for w in (self.title, self.text, self.notes, self.bar, self.status):
            bl.addWidget(w)
        outer.addWidget(body)
        bar = QWidget()
        bar.setObjectName("dialogButtons")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(24, 14, 24, 14)
        hl.setSpacing(8)
        self.skip_btn = btn("Skip this version", "ghost")
        self.release_btn = btn("Open release page", "ghost")
        self.later_btn = btn("Later")
        self.cancel_btn = btn("Cancel")
        self.close_btn = btn("Close")
        self.ok_btn = btn("Download and install", "primary")
        hl.addWidget(self.skip_btn)
        hl.addWidget(self.release_btn)
        hl.addStretch(1)
        for b in (self.later_btn, self.cancel_btn, self.close_btn, self.ok_btn):
            b.setMinimumWidth(88)
            b.setAutoDefault(True)
            hl.addWidget(b)
        outer.addWidget(bar)
        self.skip_btn.clicked.connect(ctl.skip)
        self.release_btn.clicked.connect(ctl.open_release_page)
        self.later_btn.clicked.connect(self.close)
        self.close_btn.clicked.connect(self.close)
        self.cancel_btn.clicked.connect(ctl.cancel)
        self.ok_btn.clicked.connect(ctl.download_and_install)
        self._dark_done = False

    def show_state(self, title: str, text: str, buttons: tuple[str, ...], notes: str = "", progress: bool = False,
                   status: str = "") -> None:
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        self.notes.setText(notes)
        self.notes.setVisible(bool(notes))
        self.bar.setVisible(progress)
        self.status.setText(status)
        self.status.setVisible(bool(status))
        names = {"skip": self.skip_btn, "release": self.release_btn, "later": self.later_btn,
                 "cancel": self.cancel_btn, "close": self.close_btn, "ok": self.ok_btn}
        for k, b in names.items():
            b.setVisible(k in buttons)
        for k in ("ok", "close", "cancel", "later"):       # Enter: the main action of this state
            if k in buttons:
                names[k].setDefault(True)
                names[k].setFocus()
                break
        self.adjustSize()

    def set_progress(self, done: int, total: int) -> None:
        self.bar.setValue(int(1000 * done / total) if total > 0 else 0)
        self.status.setText(f"{updater.mb(done)} of {updater.mb(total)} MB")
        self.status.setVisible(True)

    def showEvent(self, e):
        if not self._dark_done:
            enable_dark_titlebar(self, SURFACE)
            self._dark_done = True
        super().showEvent(e)

    def reject(self):
        """Esc, the title bar X and close() all end here (QDialog.closeEvent calls reject). Downloading or waiting
        to install: closing the window cancels that (nothing carries on unseen)."""
        if self.ctl.busy:
            self.ctl.cancel()
        super().reject()


class UpdateController(QObject):
    """Owns the update check timers, the dialog and the download thread. ``app`` is the LocalFlowApp."""
    _checked = Signal(object, str, bool)        # UpdateInfo or None, error ("" = ok), manual
    _progress = Signal(int, int)
    _downloaded = Signal(str, str)              # path, error ("" = ok; "cancelled" = user cancelled)

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.cfg = app.cfg
        self.info: Optional[updater.UpdateInfo] = None
        self.dialog: Optional[UpdateDialog] = None
        self._checking = False
        self._manual_waiting = False            # a manual check asked while a launch check was already running
        self._cancel: Optional[threading.Event] = None
        self._state = "idle"                    # idle | downloading | waiting | installing
        self._installer = ""
        self._pending: Optional[updater.UpdateInfo] = None      # newest offerable version found (see pending())
        self._clock = time.time                 # wall clock: a 4 h interval must survive sleep / hibernate
        self._last_ok: Optional[float] = None   # wall time of the last successful check
        self._last_fail: Optional[float] = None  # wall time of a failed check not yet followed by a good one
        self._ballooned: set[str] = set()       # versions the tray balloon was shown for (once per version)
        self._balloon_waiting = False
        self._notice_ver = ""                   # version the pill notice was last shown for, and when
        self._notice_at: Optional[float] = None
        self._wait_timer = QTimer(self)
        self._wait_timer.setInterval(1000)
        self._wait_timer.timeout.connect(self._install_when_free)
        self._ticker = QTimer(self)
        self._ticker.setInterval(TICK_MS)
        self._ticker.timeout.connect(self._tick)
        self._checked.connect(self._on_checked)
        self._progress.connect(self._on_progress)
        self._downloaded.connect(self._on_downloaded)

    @property
    def busy(self) -> bool:
        return self._state != "idle"

    def start(self) -> None:
        """Schedule the launch check and the periodic re-checks (all skipped while updates.check_on_launch is off)."""
        QTimer.singleShot(LAUNCH_DELAY_MS, self._tick)
        self._ticker.start()
        tray = getattr(self.app, "tray", None)
        if tray is not None:
            tray.messageClicked.connect(self._balloon_clicked)     # the "update available" balloon
        clicked = getattr(getattr(self.app, "overlay", None), "clicked", None)
        if clicked is not None:
            clicked.connect(self._pill_clicked)                     # the "update" pill (only clickable in that state)

    # ----- periodic check -----
    def interval_s(self) -> float:
        """Seconds between successful background checks (updates.check_interval_hours, at least 1 h)."""
        try:
            h = float(self.cfg.get("updates.check_interval_hours", DEFAULT_INTERVAL_H))
        except (TypeError, ValueError):
            h = DEFAULT_INTERVAL_H
        if h != h:      # NaN
            h = DEFAULT_INTERVAL_H
        return max(MIN_INTERVAL_H, h) * 3600.0

    def _due(self) -> bool:
        """A background check is due: never checked yet, the interval passed since the last good check, or 30 min
        since a failed one. Wall-clock based, so a PC that slept through the time checks on the next tick."""
        if not self.cfg.get("updates.check_on_launch", True) or self._checking or self.busy:
            return False
        if self._last_fail is not None:
            since, wait = self._last_fail, RETRY_S
        elif self._last_ok is not None:
            since, wait = self._last_ok, self.interval_s()
        else:
            return True
        elapsed = self._clock() - since
        return elapsed < 0 or elapsed >= wait       # clock set back: check rather than wait for it to catch up

    def _tick(self) -> None:
        if self._due():
            self.check(manual=False)

    # ----- check -----
    def check(self, manual: bool = False) -> None:
        """Look for an update on a background thread (never more than one request at a time). Manual checks always
        report back in the dialog; background checks only remember an offerable version (see pending())."""
        if not manual and not self.cfg.get("updates.check_on_launch", True):
            return
        if self.busy or (self.dialog is not None and self.dialog.isVisible() and self.info is not None):
            if manual:
                self._raise()
            return
        if self._checking:
            self._manual_waiting = self._manual_waiting or manual
            return
        self._checking = True
        self._manual_waiting = manual

        def run():
            info, err = None, ""
            try:
                info = updater.check_latest()
            except updater.UpdateError as e:
                err = str(e)
            except Exception as e:      # never let a check take anything down
                log.exception("update check failed")
                err = f"{type(e).__name__}: {e}"
            self._checked.emit(info, err, False)
        threading.Thread(target=run, name="update-check", daemon=True).start()

    def _on_checked(self, info, err: str, _manual: bool) -> None:
        self._checking = False
        manual, self._manual_waiting = self._manual_waiting, False
        if err:
            self._last_fail = self._clock()     # retried after RETRY_S, not after the full interval
            log.info("update check: %s", err)
            if manual:
                self._show("error", err=f"Couldn't check for updates: {err}")
            return
        self._last_ok, self._last_fail = self._clock(), None
        if info is None:
            self._pending = None
            log.info("update check: %s is the latest version", updater.current_version())
            if manual:
                self._show("latest")
            return
        log.info("update check: %s available", info.tag)
        if not updater.should_offer(info, str(self.cfg.get("updates.skipped_version", "") or ""), manual):
            log.info("update check: %s was skipped by the user", info.version)
            return
        self._pending = info
        if manual:
            self.info = info
            self._show("offer", activate=True)
        else:
            self._balloon_when_quiet()      # no window pops up by itself: balloon, tray entry and the pill say it

    def pending(self) -> Optional[updater.UpdateInfo]:
        """The update a check found that is not skipped and not being installed (None = nothing to offer)."""
        p = self._pending
        if p is None or self.busy:
            return None
        if not updater.should_offer(p, str(self.cfg.get("updates.skipped_version", "") or "")):
            return None
        return p

    def _quiet(self) -> bool:
        return not (getattr(self.app, "game_active", False) or self.app.update_blocker())

    def _balloon_when_quiet(self) -> None:
        """Background check found a version: tray balloon once per version, not mid-dictation or over a game."""
        self._balloon_waiting = False
        p = self.pending()
        if p is None or p.version in self._ballooned or not self.cfg.get("updates.check_on_launch", True):
            return
        if not self._quiet():
            self._balloon_waiting = True
            QTimer.singleShot(DEFER_MS, self._balloon_when_quiet)
            return
        self._ballooned.add(p.version)
        tray = getattr(self.app, "tray", None)
        if tray is not None and QSystemTrayIcon.supportsMessages():
            try:
                self.app._balloon_kind = "update"
            except Exception:
                pass
            tray.showMessage("LocalFlow update", f"LocalFlow {p.version} is available. Click to update.",
                             QSystemTrayIcon.Information, 8000)

    # ----- pill notice / tray entry -----
    def notice_text(self) -> str:
        """Text for the overlay "update" pill after a dictation, "" when it is not due: no offerable update,
        automatic checks off, or already shown for this version less than NOTICE_EVERY_S ago."""
        if not self.cfg.get("updates.check_on_launch", True):
            return ""
        p = self.pending()
        if p is None:
            return ""
        if p.version == self._notice_ver and self._notice_at is not None:
            elapsed = self._clock() - self._notice_at
            if 0 <= elapsed < NOTICE_EVERY_S:
                return ""
        return NOTICE_FMT.format(version=p.version)

    def notice_shown(self) -> None:
        """The app put the notice on the pill: start the NOTICE_EVERY_S wait for this version."""
        p = self.pending()
        self._notice_ver = p.version if p is not None else ""
        self._notice_at = self._clock()

    def menu_text(self) -> str:
        p = self.pending()
        return f"Update to {p.version}..." if p is not None else "Check for updates..."

    def menu_action(self) -> None:
        """Tray entry: "Update to X..." opens the offer, "Check for updates..." checks now."""
        if self.pending() is not None:
            self.open_offer()
        else:
            self.check(manual=True)

    def open_offer(self) -> None:
        """Show the offer dialog for the pending update (pill / tray / balloon click). Nothing pending: check now."""
        if self.busy:
            self._raise()
            return
        p = self.pending()
        if p is None:
            self.check(manual=True)
            return
        self.info = p
        self._show("offer", activate=True)

    def _balloon_clicked(self) -> None:
        kind = getattr(self.app, "_balloon_kind", "")
        if isinstance(kind, str) and kind not in ("", "update"):
            return                  # a click on another tray message (config.json trouble)
        if self.pending() is not None:
            self.open_offer()
        else:
            self._raise()

    def _pill_clicked(self) -> None:
        ov = getattr(self.app, "overlay", None)
        if ov is not None:
            ov.set_state("hidden")
        self.open_offer()

    # ----- dialog -----
    def _dialog(self) -> UpdateDialog:
        if self.dialog is None:
            self.dialog = UpdateDialog(self)
        return self.dialog

    def _raise(self) -> None:
        d = self.dialog
        if d is not None:
            if d.isMinimized():
                d.showNormal()
            d.show()
            d.raise_()
            d.activateWindow()

    def _show(self, state: str, err: str = "", activate: bool = True) -> None:
        d = self._dialog()
        cur = updater.current_version()
        if state == "latest":
            d.show_state("You're on the latest version", f"LocalFlow {cur} is the newest release.", ("close",))
        elif state == "error":
            d.show_state("Update problem", err, ("release", "close"))
        elif state == "offer":
            i = self.info
            how = ("LocalFlow closes, installs the update and starts again."
                   if updater.can_self_update() else
                   "This copy wasn't installed with the setup program, so Download opens the release page.")
            d.show_state(f"Update available ({i.tag})", f"You have {cur}. {how}",
                         ("skip", "later", "ok"), notes=updater.trim_notes(i.notes))
            d.ok_btn.setText("Download and install" if updater.can_self_update() else "Download")
        if not d.isVisible():
            d.setAttribute(Qt.WA_ShowWithoutActivating, not activate)
            d.show()
        if activate:
            self._raise()

    # ----- actions -----
    def open_release_page(self) -> None:
        url = self.info.html_url if self.info is not None else updater.RELEASES_URL
        QDesktopServices.openUrl(QUrl(url))

    def skip(self) -> None:
        if self.info is not None:
            self.cfg.set("updates.skipped_version", self.info.version)
            log.info("update: user skipped %s", self.info.version)
        if self.dialog is not None:
            self.dialog.close()

    def download_and_install(self) -> None:
        if self.info is None or self.busy:
            return
        if not updater.can_self_update():
            self.open_release_page()
            self.dialog.close()
            return
        info = self.info
        self._state = "downloading"
        self._cancel = threading.Event()
        cancel = self._cancel
        d = self._dialog()
        d.show_state(f"Downloading LocalFlow {info.version}", "", ("cancel",), progress=True,
                     status=f"0.0 of {updater.mb(info.size)} MB")
        d.bar.setValue(0)

        def run():
            try:
                path = updater.download(info, progress=self._progress.emit, cancel=cancel)
                self._downloaded.emit(str(path), "")
            except updater.UpdateCancelled:
                self._downloaded.emit("", "cancelled")
            except updater.UpdateError as e:
                self._downloaded.emit("", str(e))
            except Exception as e:
                log.exception("update download failed")
                self._downloaded.emit("", f"{type(e).__name__}: {e}")
        threading.Thread(target=run, name="update-download", daemon=True).start()

    def cancel(self) -> None:
        if self._state == "downloading" and self._cancel is not None:
            self._cancel.set()          # _on_downloaded resets the state
        elif self._state == "waiting":
            self._wait_timer.stop()
            self._state = "idle"
            log.info("update: install cancelled while waiting")
            if self.dialog is not None:
                self.dialog.close()

    def _on_progress(self, done: int, total: int) -> None:
        if self._state == "downloading" and self.dialog is not None:
            self.dialog.set_progress(done, total)

    def _on_downloaded(self, path: str, err: str) -> None:
        if self._cancel is not None and self._cancel.is_set():
            err = "cancelled"           # cancelled after the download had already finished: don't install
        if err == "cancelled":
            self._state = "idle"
            log.info("update: download cancelled")
            if self.dialog is not None and self.dialog.isVisible():
                self.dialog.close()
            return
        if err:
            self._state = "idle"
            log.warning("update: download failed: %s", err)
            self._show("error", err=f"The download failed: {err}\n\nYou can download the new version from the "
                                    "release page instead.")
            return
        self._installer = path
        self._state = "waiting"
        self._install_when_free()

    def _install_when_free(self) -> None:
        """Start setup once no dictation / meeting recording is running, then quit so setup can replace us."""
        if self._state != "waiting":
            self._wait_timer.stop()
            return
        why = self.app.update_blocker()
        if not why:
            self.app.installing_update = True  # no new dictation / meeting from here on...
            why = self.app.update_blocker()    # ...then check again, so nothing starts between check and quit
            if why:
                self.app.installing_update = False
        if why:
            if not self._wait_timer.isActive():
                self._wait_timer.start()
                self.dialog.show_state("Update downloaded", f"The update installs when {why} finishes.",
                                       ("cancel",), progress=True)
                self.dialog.bar.setValue(1000)
            return
        self._wait_timer.stop()
        try:
            updater.launch_installer(self._installer)
        except Exception as e:
            self._state = "idle"
            self.app.installing_update = False
            log.exception("update: could not start setup")
            self._show("error", err=f"Couldn't start the setup program: {e}")
            return
        self._state = "installing"
        self.dialog.show_state("Installing the update",
                               "LocalFlow is closing now. It starts again when the update is installed.", (),
                               progress=True)
        self.dialog.bar.setValue(1000)
        QTimer.singleShot(800, self.app.quit)
