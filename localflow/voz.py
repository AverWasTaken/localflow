"""Voz speech-to-text (the default engine): Desert Ant Labs' Parakeet TDT 0.6B v3 build, run in a Node sidecar.

Desert Ant's terms only allow the Voz weights to run through their own SDKs, so the model is never loaded in Python:
``voz/voz_server.mjs`` runs the official ``@desert-ant-labs/voz`` package on onnxruntime-node and this module talks
to it with JSON lines over stdin/stdout (audio as base64 float32). install.ps1 puts a portable Node in ``node/`` and
runs ``npm ci`` in ``voz/``; the model bundle (~385 MB) downloads into ``models/voz`` on first use.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional

import numpy as np

from .paths import DATA_DIR, MODELS_DIR, PROJECT_DIR

log = logging.getLogger(__name__)

ENGINE = "voz"
LABEL = "Voz"
MODEL_NAME = "voz-parakeet-tdt-0.6b-v3"
VOZ_DIR = PROJECT_DIR / "voz"
SERVER_SCRIPT = VOZ_DIR / "voz_server.mjs"
VOZ_LOG = DATA_DIR / "voz-server.log"
NODE_EXE = PROJECT_DIR / "node" / "node.exe"     # portable Node from install.ps1
# The SDK's model cache: always LocalFlow's own folder (DAL_CACHE_ROOT), so the uninstaller removes it and an engine
# switch can delete exactly this bundle. The SDK puts it under desert-ant-models/desert-ant-labs/voz/<version>/web.
CACHE_ROOT = MODELS_DIR / "voz"
LICENSE_STATE = DATA_DIR / "voz-license.json"   # the SDK's install ID and license (voz_server.mjs --state)
BUNDLE_SIZE_MB = 385                            # measured download (6 files, 384,832,967 bytes)
SAMPLE_RATE = 16000
LOAD_TIMEOUT_S = 1200          # first start: includes the download of the ~385 MB bundle
CACHED_LOAD_TIMEOUT_S = 180    # bundle already on disk (a cached load takes ~5 s on DirectML)
RESTART_TIMEOUT_S = 120        # restart after a crash
TRANSCRIBE_TIMEOUT_S = 180
RETRY_AFTER_S = 15             # a failed (re)start is not tried again sooner: one dictation never waits for it twice
CREATE_NO_WINDOW = 0x08000000
EPS = ("auto", "dml", "webgpu", "cpu")


class VozUnavailable(RuntimeError):
    """Node, the sidecar or its npm packages are missing, or the model failed to load."""


def find_node() -> Optional[str]:
    if NODE_EXE.is_file():
        return str(NODE_EXE)
    exe = shutil.which("node")
    if exe:
        return exe
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = os.path.join(base, "nodejs", "node.exe")
            if os.path.isfile(p):
                return p
    return None


def bundle_dir(root=None):
    """The folder the SDK keeps every Voz model version in (the one an engine switch deletes)."""
    from pathlib import Path
    return Path(root or CACHE_ROOT) / "desert-ant-models" / "desert-ant-labs" / "voz"


def bundle_cached(root=None) -> bool:
    """True when LocalFlow's Voz cache already holds the encoder weights. The SDK writes each file under a temporary
    name and renames it when complete, so a file that exists is whole."""
    import glob
    return bool(glob.glob(os.path.join(str(bundle_dir(root)), "*", "web", "encoder.onnx.data")))


def sidecar_env() -> dict:
    env = dict(os.environ)
    env["DAL_CACHE_ROOT"] = str(CACHE_ROOT)
    return env


def check_installed() -> str:
    """The sidecar's Node path; raises VozUnavailable when Node, the script or its npm packages are missing."""
    node = find_node()
    if not node:
        raise VozUnavailable("Voz needs Node.js (node.exe not found)")
    if not SERVER_SCRIPT.is_file():
        raise VozUnavailable(f"Voz sidecar missing: {SERVER_SCRIPT}")
    if not (VOZ_DIR / "node_modules" / "@desert-ant-labs" / "voz").is_dir():
        raise VozUnavailable(f"Voz npm packages missing in {VOZ_DIR} (reinstall LocalFlow)")
    return node


def sidecar_args(node: str, ep: str, prefetch: bool = False) -> list:
    args = [node, str(SERVER_SCRIPT), "--ep", ep, "--state", str(LICENSE_STATE)]
    return args + ["--prefetch"] if prefetch else args


def prefetch(ep: str = "cpu", on_download: Optional[Callable[[float], None]] = None,
             timeout: float = LOAD_TIMEOUT_S, cancel: Optional[threading.Event] = None,
             popen=subprocess.Popen, log_path=VOZ_LOG) -> str:
    """Download the model bundle if needed, load it and run the probe in a separate sidecar (``--prefetch``) that
    exits when done; nothing stays running. Returns the provider that loaded. Raises VozUnavailable with the
    sidecar's reason (offline, download error, load error), or when ``cancel`` is set or ``timeout`` passes."""
    node = check_installed()
    ep = ep if ep in EPS else "cpu"
    events: queue.Queue = queue.Queue()
    with open(log_path, "ab") as err:
        proc = popen(sidecar_args(node, ep, prefetch=True), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                     stderr=err, cwd=str(VOZ_DIR), env=sidecar_env(),
                     creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
    job = VozClient._assign_job(proc)
    threading.Thread(target=VozClient._read, args=(proc, events), name="voz-prefetch-io", daemon=True).start()
    deadline = time.monotonic() + timeout
    ready: Optional[dict] = None
    error = ""
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise VozUnavailable("cancelled")
            if time.monotonic() > deadline:
                raise VozUnavailable(f"timed out after {int(timeout)} s")
            try:
                ev = events.get(timeout=0.25)
            except queue.Empty:
                continue
            kind = ev.get("ev")
            if kind == "download":
                if on_download is not None:
                    try:
                        on_download(float(ev.get("fraction") or 0.0))
                    except Exception:
                        log.debug("voz prefetch on_download callback failed", exc_info=True)
            elif kind == "ready":
                ready = ev
            elif kind == "error":
                error = str(ev.get("message") or "load failed")
            elif kind == "disconnected":
                break
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            code = None
        if ready is not None and code == 0:
            return str(ready.get("ep") or ep)
        raise VozUnavailable(error or f"the Voz helper exited with code {code} (see {log_path})")
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        if job is not None:
            try:
                job.Close()
            except Exception:
                pass


def words_to_segments(words, offset_s: float = 0.0, gap_s: float = 0.8,
                      max_s: float = 15.0) -> list[tuple[float, float, str]]:
    """[(text, start, end)] word timings -> [(start, end, text)] segments, cut at pauses, after a sentence end once
    a segment is a few seconds long, and at ``max_s``."""
    out: list[tuple[float, float, str]] = []
    cur: list = []

    def flush():
        if cur:
            text = " ".join(w[0] for w in cur).strip()
            if text:
                out.append((round(float(cur[0][1]) + offset_s, 3), round(float(cur[-1][2]) + offset_s, 3), text))
            cur.clear()

    for w in words or []:
        try:
            text, start, end = str(w[0]).strip(), float(w[1]), float(w[2])
        except (TypeError, ValueError, IndexError):
            continue
        if not text:
            continue
        if cur and (start - cur[-1][2] > gap_s or end - cur[0][1] > max_s):
            flush()
        cur.append((text, start, end))
        if text[-1:] in ".?!" and end - cur[0][1] > 4.0:
            flush()
    flush()
    return out


class VozClient:
    """One request at a time (the Transcriber lock serializes callers). Restarts the server if it died."""

    def __init__(self, ep: str = "auto", on_download: Optional[Callable[[float], None]] = None,
                 popen=subprocess.Popen, log_path=VOZ_LOG):
        self.ep_wanted = ep if ep in EPS else "auto"
        self.ep = "?"               # the provider that really loaded ("dml", "webgpu", "cpu")
        self.load_ms = 0
        self._on_download = on_download
        self._popen = popen
        self._log_path = log_path
        self._proc = None
        self._job = None
        self._events: queue.Queue = queue.Queue()
        self._next_id = 0
        self._failed_at = 0.0           # time.monotonic() of the last failed start; its error in _failed_err
        self._failed_err: Optional[BaseException] = None

    # ------------------------------------------------------------------ process
    def start(self, timeout: Optional[float] = None) -> None:
        try:
            self._start(timeout)
        except BaseException as e:
            self._failed_at, self._failed_err = time.monotonic(), e
            raise
        self._failed_at, self._failed_err = 0.0, None

    def _start(self, timeout: Optional[float]) -> None:
        if timeout is None:
            timeout = CACHED_LOAD_TIMEOUT_S if bundle_cached() else LOAD_TIMEOUT_S
        node = check_installed()
        self._events = queue.Queue()
        t0 = time.perf_counter()
        try:
            with open(self._log_path, "ab") as err:
                self._proc = self._popen(
                    sidecar_args(node, self.ep_wanted),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, cwd=str(VOZ_DIR),
                    env=sidecar_env(), creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            self._job = self._assign_job(self._proc)
            threading.Thread(target=self._read, args=(self._proc, self._events), name="voz-io",
                             daemon=True).start()
            ev = self._wait(lambda e: e.get("ev") == "ready", timeout, "ready")
        except Exception:
            self.stop(graceful=False)
            raise
        self.ep = str(ev.get("ep") or "?")
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        if ev.get("tried"):
            log.warning("voz: providers that failed before %s: %s", self.ep, ev.get("tried"))
        log.info("voz ready on %s (server load %s ms, total %d ms)", self.ep, ev.get("load_ms"), self.load_ms)

    @staticmethod
    def _read(proc, events: queue.Queue) -> None:
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    log.warning("voz: unexpected output %r", line[:200])
                    continue
                if isinstance(ev, dict):
                    events.put(ev)
        except (OSError, ValueError) as e:
            events.put({"ev": "disconnected", "message": str(e)})
            return
        events.put({"ev": "disconnected", "message": "Voz server exited"})

    def _wait(self, match, timeout: float, what: str, rid=None) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Voz server timed out waiting for {what} (see {self._log_path})")
            try:
                ev = self._events.get(timeout=remaining)
            except queue.Empty:
                continue
            kind = ev.get("ev")
            if match(ev):
                return ev
            if kind == "download":
                if self._on_download is not None:
                    try:
                        self._on_download(float(ev.get("fraction") or 0.0))
                    except Exception:
                        log.debug("voz on_download callback failed", exc_info=True)
                continue
            if kind == "result":
                continue                    # a late reply to an earlier, abandoned request
            if kind in ("error", "disconnected"):
                raise VozUnavailable(f"Voz server: {ev.get('message') or kind} (see {self._log_path})")
            if kind == "failed" and ev.get("id") == rid:
                raise RuntimeError(f"Voz transcription failed: {ev.get('message')}")

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self, *, graceful: bool = True) -> None:
        proc, self._proc = self._proc, None
        job, self._job = self._job, None
        if proc is None:
            return
        try:
            if graceful and proc.poll() is None:
                try:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    proc.stdin.flush()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        finally:
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            if job is not None:
                try:
                    job.Close()
                except Exception:
                    pass

    @staticmethod
    def _assign_job(proc):
        try:
            from .tts import TtsManager
            return TtsManager._assign_job(proc)
        except Exception:
            log.debug("voz: no job object", exc_info=True)
            return None

    # ------------------------------------------------------------------ transcription
    def transcribe(self, audio: np.ndarray) -> dict:
        """16 kHz mono float32 -> {"text", "words": [[text, start, end]], "ms", "duration", "ep"}."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size < SAMPLE_RATE // 10:
            return {"text": "", "words": [], "ms": 0, "duration": audio.size / SAMPLE_RATE, "ep": self.ep}
        if not self.alive():
            if self._failed_err is not None and time.monotonic() - self._failed_at < RETRY_AFTER_S:
                # it just failed to start: do not make this request wait for another try
                raise VozUnavailable(str(self._failed_err) or type(self._failed_err).__name__)
            if self._proc is not None:
                log.warning("voz: server exited - restarting")
            else:
                log.info("voz: starting the server (it was not running)")
            self.stop(graceful=False)
            self.start(RESTART_TIMEOUT_S if bundle_cached() else None)
        self._next_id += 1
        rid = self._next_id
        req = {"cmd": "transcribe", "id": rid,
               "audio": base64.b64encode(audio.astype("<f4", copy=False).tobytes()).decode("ascii")}
        proc = self._proc
        # one deadline over the write and the reply: a hung server that stops reading would otherwise block the
        # pipe write (hundreds of KB) forever; killing it ends the write with an OSError
        watchdog = threading.Timer(TRANSCRIBE_TIMEOUT_S + 5, self._kill, args=(proc,))
        watchdog.daemon = True
        watchdog.start()
        try:
            proc.stdin.write(json.dumps(req).encode("utf-8") + b"\n")
            proc.stdin.flush()
            return self._wait(lambda e: e.get("ev") == "result" and e.get("id") == rid,
                              TRANSCRIBE_TIMEOUT_S, "a transcription", rid=rid)
        except RuntimeError as e:
            if isinstance(e, VozUnavailable):
                self.stop(graceful=False)
            raise
        except Exception:
            self.stop(graceful=False)      # a reply may still be in flight: never mix it into the next request
            raise
        finally:
            watchdog.cancel()

    @staticmethod
    def _kill(proc) -> None:
        if proc is not None and proc.poll() is None:
            log.error("voz: no reply within %d s - killing the server", TRANSCRIBE_TIMEOUT_S)
            try:
                proc.kill()
            except Exception:
                pass
