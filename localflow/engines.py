"""Switching the speech engine (Voz <-> Whisper) without ever leaving the user without one.

One switch path for the Settings picker and the 1.8 update (stt.pending_engine):

1. prepare (background thread, the current engine keeps working): Voz runs the sidecar with ``--prefetch --ep cpu``
   (downloads the bundle into LocalFlow's cache, loads it and transcribes a probe, then exits); Whisper downloads the
   model repo the current rules pick (``snapshot_download``).
2. commit: write stt.engine (and clear stt.pending_engine). The app's normal config reload does the swap: it unloads
   the old engine, loads the new one, and goes back to the old one if that fails (app._reload_stt).
3. clean up: only once the new engine loaded in that reload and the config file was written, the old engine's model
   is deleted (only LocalFlow's own folders: see delete_whisper_models / delete_voz_bundle).

A failed prepare changes nothing: same engine, same model on disk, stt.pending_engine kept so the update retries on
the next start. One switch at a time; there is no cancel (the picker is disabled while one runs).
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .config import voz_supports

log = logging.getLogger(__name__)

NAMES = {"voz": "Voz", "whisper": "Whisper"}
# the only Hugging Face cache folders LocalFlow ever deletes: the Whisper models it downloads itself
WHISPER_REPOS = ("h2oai/faster-whisper-large-v3-turbo", "Systran/faster-whisper-small.en")
DELETE_TAG = ".lf-delete-"


def repo_folder(repo: str) -> str:
    return "models--" + repo.replace("/", "--")


def hf_hub_cache() -> Path:
    """The Hugging Face hub cache huggingface_hub uses (honors HF_HUB_CACHE / HF_HOME)."""
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)


def _is_local_path(name: str) -> bool:
    return os.path.isdir(name) or any(c in name for c in ("\\", ":")) or name.startswith((".", "/"))


def whisper_dirs_to_delete(cfg, cache: Optional[Path] = None) -> list[Path]:
    """LocalFlow's Whisper model folders that exist in the cache and may go. Nothing when stt.model is a local
    folder or a model LocalFlow does not download by default (the user picked it: theirs to keep)."""
    from .stt import MODEL_REPOS
    st = cfg.get("stt", {}) or {}
    model = str(st.get("model", "large-v3-turbo") or "large-v3-turbo")
    if _is_local_path(model) or MODEL_REPOS.get(model, model) not in WHISPER_REPOS:
        return []
    cache = Path(cache) if cache is not None else hf_hub_cache()
    return [cache / repo_folder(r) for r in WHISPER_REPOS if (cache / repo_folder(r)).is_dir()]


def _remove_dir(path: Path, parent: Path, allowed: tuple[str, ...]) -> bool:
    """Rename ``path`` out of the way (so a half-deleted model can never pass a local_files_only check), then delete
    it. Only a real folder directly in ``parent`` with an allowed name. Errors are logged; False when not removed."""
    try:
        if path.parent.resolve() != parent.resolve() or path.name not in allowed or path.is_symlink() \
                or not path.is_dir():
            log.error("engine switch: refusing to delete %s", path)
            return False
        doomed = path.with_name(f"{path.name}{DELETE_TAG}{os.getpid()}-{int(time.time())}")
        os.replace(path, doomed)
    except OSError as e:
        log.warning("engine switch: could not move %s aside (%s); kept", path, e)
        return False
    shutil.rmtree(doomed, onerror=lambda fn, p, exc: log.warning("engine switch: could not delete %s (%s)", p,
                                                                   exc[1]))
    log.info("engine switch: deleted %s", path)
    return True


def _sweep(parent: Path, allowed: tuple[str, ...]) -> None:
    """Delete leftovers of an earlier deletion that could not finish (folders renamed with DELETE_TAG)."""
    try:
        for p in parent.iterdir():
            base = p.name.split(DELETE_TAG)[0]
            if DELETE_TAG in p.name and base in allowed and p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def delete_whisper_models(cfg, cache: Optional[Path] = None) -> list[Path]:
    cache = Path(cache) if cache is not None else hf_hub_cache()
    allowed = tuple(repo_folder(r) for r in WHISPER_REPOS)
    gone = [p for p in whisper_dirs_to_delete(cfg, cache) if _remove_dir(p, cache, allowed)]
    _sweep(cache, allowed)
    return gone


def delete_voz_bundle(root: Optional[Path] = None) -> bool:
    """Delete <models>/voz/desert-ant-models/desert-ant-labs/voz (every version of the bundle) and nothing else."""
    from . import voz
    path = voz.bundle_dir(root)
    if not path.is_dir():
        return False
    ok = _remove_dir(path, path.parent, ("voz",))
    _sweep(path.parent, ("voz",))
    return ok


def _short(e: BaseException, n: int = 140) -> str:
    msg = " ".join(str(e).split()) or type(e).__name__
    if "ENOTFOUND" in msg or "ECONNREFUSED" in msg or "fetch failed" in msg or "getaddrinfo" in msg.lower() or \
            "ConnectError" in msg or "Failed to establish" in msg or "ProxyError" in msg or "offline" in msg.lower():
        return "no internet connection"
    return msg if len(msg) <= n else msg[: n - 3] + "..."


class EngineSwitcher:
    """``notify(state, text)``: a toast ("info" | "error") from any thread. ``is_game``: game mode is on (the
    pending update switch waits for the game to close). ``prefetch_voz`` / ``download_whisper`` / ``delete_*`` are
    injectable for tests."""

    def __init__(self, cfg, notify: Optional[Callable[[str, str], None]] = None,
                 prefetch_voz: Optional[Callable] = None, download_whisper: Optional[Callable] = None,
                 delete_whisper: Optional[Callable] = None, delete_voz: Optional[Callable] = None,
                 background: bool = True, in_use: Optional[Callable[[str], bool]] = None):
        self.cfg = cfg
        self._notify_cb = notify
        self._in_use = in_use           # in_use(engine): that engine is loaded and working (app._engine_in_use)
        self._prefetch_voz = prefetch_voz or self._default_prefetch_voz
        self._download_whisper = download_whisper or self._default_download_whisper
        self._delete_whisper = delete_whisper or (lambda c: delete_whisper_models(c))
        self._delete_voz = delete_voz or (lambda c: delete_voz_bundle())
        self._background = background
        self._lock = threading.Lock()
        self._cancel = threading.Event()        # quit only
        self.target = ""            # engine being prepared / switched to ("" = none)
        self.phase = ""             # "download" while preparing, "switch" between commit and the reload's result
        self.percent: Optional[int] = None
        self.error = ""             # last failure, shown in Settings until the next switch starts
        self.reason = ""            # "update" (pending_engine) or "user" (Settings)
        self._commit: Optional[dict] = None     # {"to", "from", "whisper_cfg"} between commit and reload result
        self._pending_tried = False             # the update switch is tried once per start
        self._from = ""
        self._written = threading.Event()       # the commit's config write returned (saved or not)

    # ------------------------------------------------------------------ state for the UI
    def busy(self) -> bool:
        return bool(self.target)

    def status_text(self) -> str:
        """Settings speech card line while a switch runs or after one failed ("" = nothing to say)."""
        name = NAMES.get(self.target, self.target)
        if self.phase == "download":
            if self.target == "voz" and self.percent is not None:
                return f"Downloading {name}... {self.percent}%"
            return f"Downloading {name}..."
        if self.phase == "switch":
            return f"Switching to {name}..."
        return self.error

    def _say(self, state: str, text: str) -> None:
        cb = self._notify_cb
        if cb is not None:
            try:
                cb(state, text)
            except Exception:
                log.debug("engine switch notify failed", exc_info=True)

    # ------------------------------------------------------------------ starting a switch
    def switch_to(self, target: str, reason: str = "user") -> str:
        """Start preparing ``target`` in the background. Returns "" when started, else why not (shown as is)."""
        from .stt import engine_of
        target = str(target or "").strip().lower()
        if target not in NAMES:
            return f"Unknown speech engine {target!r}"
        if target == "voz" and not voz_supports(self.cfg.get("stt.language", "en")):
            return "Voz does not support the selected language. Pick one of its 25 European languages first."
        with self._lock:
            if self.target:
                return f"Already switching to {NAMES[self.target]}"
            current = engine_of(self.cfg)
            if current == target:
                return ""
            self.target, self.phase, self.percent, self.error, self.reason = target, "download", None, "", reason
            self._from = current            # the engine whose model goes once the switch worked
        log.info("engine switch to %s started (%s)", target, reason)
        if self._background:
            threading.Thread(target=self._run, args=(target,), name="engine-switch", daemon=True).start()
        else:
            self._run(target)
        return ""

    def start_pending(self, is_game: bool = False) -> bool:
        """After a normal start (and after game mode ends): run the switch the 1.8 update left in stt.pending_engine,
        once per start. True when one started."""
        from .stt import engine_of
        pending = str(self.cfg.get("stt.pending_engine", "") or "").strip().lower()
        if not pending or self._pending_tried or self.busy() or is_game:
            return False
        if pending not in NAMES or pending == engine_of(self.cfg) or \
                (pending == "voz" and not voz_supports(self.cfg.get("stt.language", "en"))):
            log.info("engine switch: dropping pending switch to %r (not needed or not possible)", pending)
            self._pending_tried = True
            try:
                self.cfg.set("stt.pending_engine", "")
            except Exception:
                log.exception("engine switch: could not clear stt.pending_engine")
            return False
        self._pending_tried = True
        if pending == "voz":
            from . import voz
            self._say("info", f"Setting up the new Voz speech engine ({voz.BUNDLE_SIZE_MB} MB download). "
                              "Whisper stays in use until it is ready.")
        return self.switch_to(pending, reason="update") == ""

    # ------------------------------------------------------------------ prepare + commit
    def _on_fraction(self, frac: float) -> None:
        if 0.0 < frac < 1.0:
            self.percent = int(frac * 100)

    def _default_prefetch_voz(self, on_download, cancel) -> None:
        from . import voz
        voz.prefetch(ep="cpu", on_download=on_download, cancel=cancel)

    def _default_download_whisper(self, cfg, cancel) -> None:
        from huggingface_hub import snapshot_download
        from .stt import MODEL_REPOS, WHISPER_FILES, whisper_model_for
        name = whisper_model_for(cfg)
        if os.path.isdir(name):
            return
        repo = MODEL_REPOS.get(name, name)
        path = snapshot_download(repo, allow_patterns=WHISPER_FILES)
        snapshot_download(repo, local_files_only=True, allow_patterns=WHISPER_FILES)   # the check the load makes
        if not os.path.isfile(os.path.join(path, "model.bin")):
            raise FileNotFoundError(f"{repo}: model.bin missing after the download")

    def _run(self, target: str) -> None:
        try:
            if target == "voz":
                self._prefetch_voz(self._on_fraction, self._cancel)
            else:
                self._download_whisper(self.cfg, self._cancel)
        except Exception as e:
            self._failed(target, e)
            return
        if self._cancel.is_set():
            self._finish()
            return
        self._commit_switch(target)

    def _commit_switch(self, target: str) -> None:
        from .stt import engine_of
        old = self._from        # read when the switch started: the config may name the target already by now
        self.phase, self.percent = "switch", None
        self._written.clear()
        # recorded before the write: the write's config listener starts the reload that reports back
        self._commit = {"to": target, "from": old}

        already: list = []

        def fn(d: dict) -> None:
            stt = d.setdefault("stt", {})
            if target == "voz" and not voz_supports(stt.get("language", "en")):
                # the language changed to one Voz does not know while it downloaded
                raise ValueError("Voz does not support the selected language")
            already.append(engine_of(d) == target)      # the app's own reading: no reload when it is the same
            stt["engine"] = target
            stt["pending_engine"] = ""
        try:
            self.cfg.mutate(fn)
        except Exception as e:
            self._commit = None
            self._written.set()
            self._failed(target, e)
            return
        c = self._commit
        if c is not None:
            c["written"] = True
        self._written.set()
        log.info("engine switch: config now says %s (saved: %s)", target, self._saved())
        if already and already[-1]:
            # the config named the target already (a reset or hand edit meanwhile): no engine change, so no reload
            # will report back. Settle it here instead of staying "busy" for good.
            if self._in_use is not None and self._in_use(target):
                self.reload_done(target, True)
            else:
                self._commit = None
                self._finish()

    def _saved(self) -> bool:
        return getattr(self.cfg, "save_error", None) is None and getattr(self.cfg, "broken", None) is None

    def _failed(self, target: str, e: BaseException) -> None:
        name = NAMES.get(target, target)
        from .stt import engine_of
        cur = NAMES.get(engine_of(self.cfg), engine_of(self.cfg))
        log.error("engine switch to %s failed: %s: %s", target, type(e).__name__, e)
        if self._cancel.is_set():
            self._finish()
            return
        retry = " Will try again on next start." if self.reason == "update" else ""
        self.error = f"Couldn't {'download' if self.phase == 'download' else 'switch to'} {name} ({_short(e)}). " \
                     f"Still using {cur}.{retry}"
        self._finish()
        self._say("error", self.error)

    def _finish(self) -> None:
        with self._lock:
            self.target, self.phase, self.percent = "", "", None

    # ------------------------------------------------------------------ the app's reload reports back
    def settle(self) -> None:
        """After any speech reload: a written commit whose engine the config no longer names (a hand edit or a reset
        put another engine back) will never be reported; end the switch without deleting or reverting anything."""
        from .stt import engine_of
        c = self._commit
        if c is not None and c.get("written") and engine_of(self.cfg) != c["to"]:
            log.info("engine switch to %s: the config names %s now - switch dropped", c["to"], engine_of(self.cfg))
            self._commit = None
            self._finish()

    def committed_to(self) -> str:
        """The engine a committed switch waits to see loaded ("" = none): the app's reload tells reload_done()."""
        c = self._commit
        return c["to"] if c else ""

    def reload_done(self, loaded_engine: str, ok: bool, error: str = "") -> None:
        """The config reload after the commit finished. ``ok``: the new engine loaded and is in use. Then (and only
        when the config file has the new engine) the old engine's model is deleted. Otherwise the config goes back to
        the old engine (and a switch from the update stays pending); the app has already loaded the old engine."""
        c, self._commit = self._commit, None
        if c is None:
            return
        target, old = c["to"], c["from"]
        if ok and loaded_engine == target:          # the reload's pill says "Now using ..."
            if old == target or old not in NAMES:
                log.warning("engine switch: no old engine to remove (from %r to %r)", old, target)
            elif self._saved() and str(self.cfg.get("stt.engine", "") or "") == target:
                threading.Thread(target=self._delete_old, args=(old, target), name="engine-cleanup",
                                 daemon=True).start() if self._background else self._delete_old(old, target)
            else:
                log.warning("engine switch: config.json was not written; keeping the %s model for now", old)
            self._finish()
            return
        reason = self.reason

        def back(d: dict) -> None:
            stt = d.setdefault("stt", {})
            stt["engine"] = old
            stt["pending_engine"] = target if reason == "update" else ""
        try:
            self.cfg.mutate(back)
        except Exception:
            log.exception("engine switch: could not put stt.engine back to %s", old)
        self._failed(target, RuntimeError(error or f"{NAMES.get(target, target)} did not load"))

    def _delete_old(self, old: str, target: str = "") -> None:
        from .stt import engine_of
        # a reload can finish while the commit's save is still running: wait for it, then check again
        if not self._written.wait(60) or not self._saved() or (target and engine_of(self.cfg) != target):
            log.warning("engine switch: config.json does not have %s (yet); keeping the %s model", target, old)
            return
        try:
            if old == "whisper":
                gone = self._delete_whisper(self.cfg)
            else:
                gone = self._delete_voz(self.cfg)
            log.info("engine switch: removed the %s model: %s", old, gone)
        except Exception:
            log.exception("engine switch: deleting the %s model failed (kept)", old)

    def shutdown(self) -> None:
        self._cancel.set()
