"""Rotating file logging + crash capture (the app runs under pythonw, so there is no console).

The log never holds what the user said or typed: dictated text, window titles, command instructions, answers,
search queries and file names go through ``text()``, which writes them (at DEBUG, logger ``localflow.text``) only
while the ``log.include_text`` setting is on. Everything else logs lengths, timings, style and app names."""
from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import traceback

from .paths import DATA_DIR, LOG_PATH

_crash_file = None
_TEXT_OFF = logging.CRITICAL + 10
_text_log = logging.getLogger("localflow.text")
_text_log.setLevel(_TEXT_OFF)       # off until the config turns it on, even with --debug


def set_include_text(on: bool) -> None:
    """``log.include_text``: write user text to the log (DEBUG lines from ``localflow.text``) or keep it out."""
    _text_log.setLevel(logging.DEBUG if on else _TEXT_OFF)


def include_text() -> bool:
    return _text_log.isEnabledFor(logging.DEBUG)


def text(msg: str, *args, **kw) -> None:
    """Log a line that holds user text (dictations, window titles, instructions, answers, queries, file names).
    Written only when ``log.include_text`` is on. ``exc_info=True`` adds the full traceback with its message."""
    _text_log.debug(msg, *args, **kw)


def exc_brief(e: BaseException) -> str:
    """The exception type and the traceback frames, without the message: a message can quote a file name or text
    (``FileNotFoundError: ... 'C:\\...\\Meeting with Sam.mp3'``). Log the full one with ``text(..., exc_info=True)``."""
    tb = "".join(traceback.format_tb(e.__traceback__)).rstrip()
    return f"{type(e).__name__}\n{tb}" if tb else type(e).__name__


def clear_log() -> int:
    """Empty localflow.log and delete its rotated copies (.1 .. .N). Returns the number of files cleared. The
    handler reopens the file on the next line, so logging carries on."""
    handlers = [h for h in logging.getLogger().handlers if isinstance(h, logging.handlers.RotatingFileHandler)
                and os.path.abspath(h.baseFilename) == os.path.abspath(str(LOG_PATH))]
    for h in handlers:
        h.acquire()
    try:
        for h in handlers:
            if h.stream is not None:
                h.stream.close()
                h.stream = None             # FileHandler.emit opens it again (mode "a") on the next record
        n, err = 0, None
        backups = max([h.backupCount for h in handlers] + [3])
        for i in range(1, backups + 1):
            p = f"{LOG_PATH}.{i}"
            try:
                if os.path.exists(p):
                    os.remove(p)
                    n += 1
            except OSError as e:        # held open by a viewer: clear the rest, report it at the end
                err = err or e
        try:
            if os.path.exists(LOG_PATH):
                with open(LOG_PATH, "w", encoding="utf-8"):
                    pass
                n += 1
        except OSError as e:
            err = err or e
        if err is not None:
            raise err
        return n
    finally:
        for h in reversed(handlers):
            h.release()


def setup(debug: bool = False) -> None:
    global _crash_file
    # pythonw has no std streams; make sure libs that print/tqdm don't blow up
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fh = logging.handlers.RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(fh)
    if os.environ.get("LOCALFLOW_CONSOLE"):
        sh = logging.StreamHandler(sys.__stderr__ or sys.stderr)
        sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(sh)
    for noisy in ("urllib3", "PIL", "httpx", "httpcore", "huggingface_hub", "faster_whisper", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    try:
        _crash_file = open(DATA_DIR / "crash.log", "a", buffering=1)
        faulthandler.enable(_crash_file)
    except Exception:
        pass

    def excepthook(t, v, tb):
        logging.getLogger("crash").error("uncaught exception", exc_info=(t, v, tb))

    def thread_hook(args):
        logging.getLogger("crash").error("uncaught thread exception in %s", args.thread.name if args.thread else "?",
                                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = excepthook
    threading.excepthook = thread_hook
    sys.setswitchinterval(0.002)   # keep the keyboard-hook thread snappy under GIL contention
