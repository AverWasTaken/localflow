"""Speech-to-text: Voz (the default, a Node sidecar, see voz.py) or faster-whisper (CTranslate2) kept warm on the GPU,
with hallucination filtering."""
from __future__ import annotations

import glob
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import logsetup

log = logging.getLogger(__name__)

# Blackwell (sm_120) has no precompiled CTranslate2 kernels in some wheels; the driver JIT-compiles PTX
# the first time (~30 s) and caches it. Make sure that cache is big enough to never be evicted.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))
os.environ.setdefault("CUDA_CACHE_DISABLE", "0")

# A single 0.0 leaves the compression ratio check with no retry. Clean decodes still stop at 0.0.
_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

# Dictations longer than this are decoded with timestamps and full 30 s windows. Without timestamps, when the decoder
# stops early in a window (it often does at a pause, 15-20 s into a 30 s window), faster-whisper jumps to the next
# window and the rest of the speech is never transcribed; with timestamps it carries on from the last timestamp.
# The short padded windows of _patch_dynamic_padding throw the timestamps off, so the decoder loops and falls back
# through the temperatures (up to 27 s on the CPU model): long clips get the normal 30 s padding instead. Shorter
# clips keep the faster text-only decode on padded windows: it cost no words in testing.
TIMESTAMPS_ABOVE_S = 20.0
_pad = threading.local()        # .full = True: pad every window to the full 30 s (set during a long-clip decode)

MODEL_REPOS = {
    "large-v3-turbo": "h2oai/faster-whisper-large-v3-turbo",
    "turbo": "h2oai/faster-whisper-large-v3-turbo",
    "small.en": "Systran/faster-whisper-small.en",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v3": "Systran/faster-whisper-large-v3",
}

# the files faster-whisper's own download fetches. A local lookup must name them too: huggingface_hub 2.x calls a
# snapshot downloaded with allow_patterns "incomplete" (README.md, .gitattributes missing) without them
WHISPER_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]

_dll_dirs_added = False


def add_cuda_dll_dirs() -> None:
    """Make the pip-installed nvidia-cublas/cudnn DLLs findable by ctranslate2."""
    global _dll_dirs_added
    if _dll_dirs_added:
        return
    _dll_dirs_added = True
    try:
        import nvidia
        for base in nvidia.__path__:
            for b in glob.glob(os.path.join(base, "*", "bin")):
                os.add_dll_directory(b)
                os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")
                log.debug("cuda dll dir: %s", b)
        # IMPORTANT: ctranslate2 otherwise resolves cublas64_12.dll from an old system CUDA toolkit on PATH
        # (12.4: no native sm_120 kernels -> encoder ~2.4x slower). Preload the pip 12.9 build by full path
        # so the loader reuses it by name.
        import ctypes
        for base in nvidia.__path__:
            for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
                p = os.path.join(base, "cublas", "bin", name)
                if os.path.exists(p):
                    ctypes.CDLL(p)
                    log.info("preloaded %s", p)
    except Exception as e:
        log.warning("nvidia pip packages not found (%s); relying on system CUDA", e)


# stt.compute_type "auto": NVIDIA cards with less total memory than this (MiB, as nvidia-smi reports it) run Whisper as
# int8_float16 (about 1 GB less GPU memory, same accuracy on LibriSpeech, 12-20% slower on an RTX 5060 Ti); bigger
# cards, unknown memory and the CPU keep float16. A 10 GB card reports 10240 MiB and keeps float16.
SMALL_GPU_MIB = 10240
GPU_MIB_ENV = "LOCALFLOW_TEST_GPU_MIB"      # test hook: pretend the card has this many MiB in total
_gpu_mib_cache: list = []                   # [total MiB or None] once nvidia-smi was asked


def _nvidia_smi() -> Optional[str]:
    import shutil
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    p = os.path.join(root, "System32", "nvidia-smi.exe")
    return p if os.path.isfile(p) else None


def gpu_total_mib() -> Optional[int]:
    """Total memory of the first NVIDIA GPU in MiB (nvidia-smi, the same query as install.ps1), or None when there is
    no NVIDIA driver or the query fails. Asked once per process."""
    env = os.environ.get(GPU_MIB_ENV, "").strip()
    if env:
        try:
            return int(env)
        except ValueError:
            log.warning("%s=%r is not a number - ignored", GPU_MIB_ENV, env)
    if _gpu_mib_cache:
        return _gpu_mib_cache[0]
    mib = None
    try:
        import subprocess
        exe = _nvidia_smi()
        if exe:
            out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            first = (out.stdout or "").strip().splitlines()[:1]
            if out.returncode == 0 and first:
                mib = int(re.sub(r"[^\d]", "", first[0]) or 0) or None
    except Exception as e:
        log.info("GPU memory unknown (%s: %s)", type(e).__name__, e)
    _gpu_mib_cache[:] = [mib]
    return mib


def resolve_compute_type(value, device: str, total_mib=None) -> tuple[str, str]:
    """stt.compute_type -> (compute type for faster-whisper, why). Anything but "auto" is used as it is (why = "").
    "auto": int8_float16 on a CUDA device with under SMALL_GPU_MIB of total memory, else float16 (also when the
    memory cannot be read, and on the CPU: what every version before "auto" used)."""
    v = str(value or "").strip()
    if v.lower() != "auto":
        return (v or "float16"), ""
    if str(device or "").lower() != "cuda":
        return "float16", "auto: not on the GPU"
    try:
        mib = (total_mib or gpu_total_mib)()
    except Exception:
        mib = None
    if not mib:
        return "float16", "auto: GPU memory unknown"
    if mib < SMALL_GPU_MIB:
        return "int8_float16", f"auto: GPU has {mib} MiB, under {SMALL_GPU_MIB}"
    return "float16", f"auto: GPU has {mib} MiB"


def _cuda_device_count() -> int:
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 1     # unknown: let the real load decide


# Classic Whisper hallucinations on silence / noise.
_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks", "thanks.", "thank you very much", "thank you so much",
    "thanks for watching", "thank you for watching", "thanks for watching!", "thank you for watching!",
    "please subscribe", "like and subscribe", "bye", "bye.", "bye bye", "goodbye", "you", "you.",
    "i'm sorry", "so", "okay", "ok", "oh", "uh", "um", "hmm", "mm-hmm", "the end", "...", ".", "?", "!",
    "subtitles by the amara.org community", "transcribed by", "www.mooji.org", "ご視聴ありがとうございました",
}
_ALWAYS_DROP_SUBSTR = ("amara.org", "thanks for watching", "thank you for watching", "subscribe to",
                       "subtitles by", "captions by", "transcription by", "www.", ".com/")


def _norm(t: str) -> str:
    return re.sub(r"[^\w' ]+", "", t.lower()).strip()


@dataclass
class STTResult:
    text: str = ""
    duration_s: float = 0.0
    speech_s: float = 0.0
    ms: int = 0
    language: str = ""
    dropped: str = ""            # reason if the transcript was discarded
    avg_logprob: float = 0.0
    segments: list = field(default_factory=list)
    engine: str = ""             # "voz" when the Voz engine produced the text (Whisper fallback leaves it empty)


class ModelUnloaded(RuntimeError):
    """transcribe() was called while the model is unloaded (game mode)."""


class SpeechUnavailable(RuntimeError):
    """Voz is down and no Whisper model is on disk to take over. The message is shown to the user; the next
    dictation tries to start Voz again."""


ENGINES = ("voz", "whisper")
DEFAULT_ENGINE = "voz"


def engine_of(cfg) -> str:
    """stt.engine: "voz" (default, Node sidecar, see voz.py) or "whisper"."""
    try:
        v = str((cfg.get("stt", {}) or {}).get("engine", DEFAULT_ENGINE) or DEFAULT_ENGINE).strip().lower()
    except Exception:
        return DEFAULT_ENGINE
    return v if v in ENGINES else DEFAULT_ENGINE


def whisper_model_for(cfg) -> str:
    """The Whisper model a load would use now: stt.model, or stt.cpu_fallback_model when it asks for the GPU and
    there is no CUDA device (the same rule as Transcriber.load)."""
    st = cfg.get("stt", {}) or {}
    name = str(st.get("model", "large-v3-turbo") or "large-v3-turbo")
    if str(st.get("device", "cuda") or "cuda") == "cuda" and _cuda_device_count() == 0:
        return str(st.get("cpu_fallback_model", "small.en") or "small.en")
    return name


def whisper_on_disk(name: str) -> bool:
    """A local folder, or a Hugging Face repo already in the cache (never downloads)."""
    if os.path.isdir(name):
        return True
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_REPOS.get(name, name), local_files_only=True, allow_patterns=WHISPER_FILES)
        return True
    except Exception:
        return False


class Transcriber:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.device = "?"
        self.compute = "?"
        self.model_name = "?"
        self.ready = False
        self.error: Optional[str] = None
        self.load_ms = 0
        self.on_stage = None        # optional callback(text): "Downloading speech model ..." / "Loading speech model ..."
        self.engine = "whisper"     # what is loaded now: "whisper" or "voz" (self.model is then the VozClient)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _patch_dynamic_padding(min_frames: int = 1000) -> None:
        """Whisper pads every window to 30 s (3000 frames), so a 3 s dictation costs as much as 30 s.
        Pad to the next 2.5 s bucket instead, with a floor of 10 s (shorter floors cause repeated text)."""
        import faster_whisper.transcribe as ft
        if getattr(ft, "_lf_patched", False):
            return
        orig = ft.pad_or_trim

        def dyn(arr, length=3000, *, axis=-1):
            n = arr.shape[axis]
            if length != 3000 or getattr(_pad, "full", False):
                return orig(arr, length, axis=axis)
            tgt = min(3000, max(min_frames, int(np.ceil(n / 250.0)) * 250))
            return orig(arr, tgt, axis=axis)

        ft.pad_or_trim = dyn
        ft._lf_patched = True

    def _resolve(self, name: str, local_only: bool = False) -> tuple[str, bool]:
        """(path or repo id, on disk). ``local_only``: raise instead of handing faster-whisper a repo to download
        (fallbacks never download)."""
        if os.path.isdir(name):
            return name, True
        repo = MODEL_REPOS.get(name, name)
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(repo, local_files_only=True, allow_patterns=WHISPER_FILES), True
        except Exception:
            if local_only:
                raise FileNotFoundError(f"Whisper model {name} is not downloaded") from None
            return repo, False   # let faster-whisper download it

    def _stage(self, text: str) -> None:
        cb = self.on_stage
        if cb is not None:
            try:
                cb(text)
            except Exception:
                log.debug("on_stage callback failed", exc_info=True)

    def _resolve_staged(self, name: str, local_only: bool = False) -> str:
        """_resolve + tell the UI whether this is a (possibly long, first run) download or a load from disk."""
        path, local = self._resolve(name, local_only)
        log.info("speech model %s: %s", name, "loading from disk" if local else "not cached - downloading")
        self._stage("Loading speech model..." if local else "Downloading speech model (first start only)...")
        return path

    def _install(self, model, device: str, compute: str, name: str, engine: str = "whisper") -> None:
        with self._lock:
            old, old_engine = self.model, self.engine
            self.model = model
            self.engine = engine
            self.device, self.compute, self.model_name = device, compute, name
        if old is not None and old is not model and old_engine == "voz":
            old.stop()          # switched back to Whisper: end the Voz sidecar

    def unload(self) -> None:
        """Drop the model and give its weights back to the GPU (waits for a running transcription)."""
        with self._lock:
            self.ready = False
            m, self.model = self.model, None
            engine, self.engine = self.engine, "whisper"
            self.device, self.compute, self.model_name = "unloaded", "?", "?"
            if m is not None:
                try:
                    if engine == "voz":
                        m.stop()
                    else:
                        m.model.unload_model()
                except Exception:
                    log.debug("unload_model failed", exc_info=True)
            del m
        import gc
        gc.collect()
        log.info("STT unloaded")

    def load(self, strict: bool = False, device: Optional[str] = None, compute: Optional[str] = None,
             name: Optional[str] = None, cpu_threads: Optional[int] = None, engine: Optional[str] = None,
             voz_ep: Optional[str] = None, local_only: bool = False) -> None:
        """Load the model from cfg ``stt.*`` (or the given overrides). With ``strict`` a failure raises instead of
        silently falling back.

        stt.engine "voz" (or ``engine="voz"``) starts the Voz sidecar (``voz_ep`` overrides stt.voz_ep: game mode's
        CPU variant), unless a Whisper device / compute / model is given. When Voz cannot start, a Whisper model that
        is already on disk takes over; nothing is downloaded for that. With no Whisper on disk the transcriber stays
        on a stopped Voz client: dictation then reports the Voz error and tries to start Voz again.
        ``local_only``: the Whisper load never downloads (the engine switch downloaded it before)."""
        if str(self.error or "").startswith("Voz:") and engine is None:
            self.error = None
        if (engine or engine_of(self.cfg)) == "voz" and device is None and compute is None and name is None:
            try:
                self._load_voz(voz_ep)
                return
            except Exception as e:
                if strict:
                    raise
                log.error("!!! Voz failed to start (%s: %s) - trying Whisper from disk !!!", type(e).__name__, e)
                voz_err = f"Voz: {type(e).__name__}: {e}"
            try:
                self._load_whisper(local_only=True, voz_fallback=True)
            except Exception as e2:
                log.error("no Whisper model on disk to take over from Voz (%s: %s) - Voz is tried again on the "
                          "next dictation", type(e2).__name__, e2)
                self._voz_down(voz_err, voz_ep)
                return
            self.error = voz_err
            return
        self._load_whisper(strict, device, compute, name, cpu_threads, local_only)

    def _load_whisper(self, strict: bool = False, device: Optional[str] = None, compute: Optional[str] = None,
                      name: Optional[str] = None, cpu_threads: Optional[int] = None, local_only: bool = False,
                      voz_fallback: bool = False) -> None:
        add_cuda_dll_dirs()
        from faster_whisper import WhisperModel
        self._patch_dynamic_padding()
        st = self.cfg.get("stt", {})
        t0 = time.perf_counter()
        name = name or st.get("model", "large-v3-turbo")
        device = device or st.get("device", "cuda")
        compute = compute or st.get("compute_type", "auto")
        try:
            if device == "cuda" and _cuda_device_count() == 0:
                # skip straight to the CPU model instead of downloading the big GPU model just to fail on it
                raise RuntimeError("no CUDA device available")
            compute, why = resolve_compute_type(compute, device)
            if why:
                log.info("speech model compute type %s (%s)", compute, why)
            path = self._resolve_staged(name, local_only)
            self._drop_voz()
            extra = {"cpu_threads": int(cpu_threads)} if cpu_threads else {}
            model = WhisperModel(path, device=device, compute_type=compute, **extra)
            self._warmup(model)
            self._install(model, device, compute, name)
        except Exception as e:
            if strict:
                raise
            fb = st.get("cpu_fallback_model", "small.en")
            log.error("!!! GPU/primary STT load FAILED (%s: %s) - falling back to CPU int8 %s !!!",
                      type(e).__name__, e, fb)
            if not str(self.error or "").startswith("Voz:"):      # keep why Voz is not in use
                self.error = f"{type(e).__name__}: {e}"
            # a fallback for Voz never downloads; Whisper's own GPU -> CPU fallback fetches small.en as before
            path = self._resolve_staged(fb, local_only or voz_fallback)
            self._drop_voz()
            model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=8)
            self._warmup(model)
            self._install(model, "cpu", "int8", fb)
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        self.ready = True
        log.info("STT ready: model=%s device=%s compute=%s load=%d ms", self.model_name, self.device,
                 self.compute, self.load_ms)

    def _drop_voz(self) -> None:
        """End a Voz sidecar before Whisper loads (a Voz on DirectML must not share the GPU with it). Called only once
        the Whisper model is known to be on disk (or about to download), so a missing model keeps the Voz client."""
        if self.model is not None and self.engine == "voz":
            self.unload()

    def _voz_stage_cb(self):
        """on_download callback for a Voz start: percent on the loading pill and tray while the bundle downloads.
        The SDK may only report whole files (fraction 1), so the percent shows only when it reports less."""
        last = [-1]

        def on_download(frac: float) -> None:
            if 0.0 < frac < 1.0:
                pct = int(frac * 100)
                if pct != last[0]:
                    last[0] = pct
                    self._stage(f"Downloading Voz model... {pct}%")
        return on_download

    def _load_voz(self, ep_override: Optional[str] = None) -> None:
        from . import voz
        t0 = time.perf_counter()
        st = self.cfg.get("stt", {})
        ep = str(ep_override or st.get("voz_ep", "auto") or "auto")
        if self.engine == "voz" and self.model is not None and self.model.alive() and self.model.ep_wanted == ep:
            client = self.model                 # already running (e.g. a reload for an unrelated stt key)
        else:
            if voz.bundle_cached():
                self._stage("Loading Voz model...")
            else:
                self._stage(f"Downloading Voz model (first start only, about {voz.BUNDLE_SIZE_MB} MB)...")
            if self.model is not None:
                self.unload()       # unload first: Whisper and Voz on DirectML together can push Voz onto the CPU
            client = voz.VozClient(ep=ep, on_download=self._voz_stage_cb())
            client.start()
        self._install(client, f"voz-{client.ep}", client.ep, voz.MODEL_NAME, engine="voz")
        self.error = None
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        self.ready = True
        log.info("STT ready: engine=voz ep=%s load=%d ms", client.ep, self.load_ms)

    def _voz_down(self, err: str, ep_override: Optional[str] = None) -> None:
        """Voz could not start and there is no Whisper model on disk: keep a stopped Voz client "ready" so the next
        dictation tries to start it again (and reports this error if it still fails) instead of waiting for a model
        that never loads."""
        from . import voz
        if self.model is not None:
            self.unload()
        ep = str(ep_override or self.cfg.get("stt", {}).get("voz_ep", "auto") or "auto")
        client = voz.VozClient(ep=ep, on_download=self._voz_stage_cb())
        self._install(client, "voz-?", "?", voz.MODEL_NAME, engine="voz")
        self.error = err
        self.ready = True

    def _voz_failed(self, e: Exception) -> None:
        """The Voz server died during a request, hung, or could not be (re)started: switch to Whisper for the rest
        of the session when its model is on disk (the lock is held, so the next request already uses it). A crash
        during a request is not retried on Voz (the same audio would likely crash it again). A later stt config
        change or game exit tries Voz again. Without a Whisper model on disk this raises SpeechUnavailable and the
        next request tries Voz again."""
        log.error("!!! Voz stopped working (%s: %s) - switching to Whisper !!!", type(e).__name__, e)
        err = f"Voz: {type(e).__name__}: {e}"
        # game mode's CPU Voz: whatever takes over stays on the CPU (the GPU belongs to the game)
        cpu = getattr(self.model, "ep_wanted", "") == "cpu"
        kw = dict(device="cpu", compute="int8", name=self.cfg.get("stt", {}).get("cpu_fallback_model", "small.en"),
                  cpu_threads=4) if cpu else {}
        self.ready = False
        try:
            self._load_whisper(local_only=True, voz_fallback=True, **kw)
        except Exception as e2:
            # stay "ready" with the dead Voz client so the next dictation tries a Voz restart instead of every
            # dictation being dropped as "not ready"
            log.error("no Whisper model on disk to take over (%s: %s)", type(e2).__name__, e2)
            if self.model is None or self.engine != "voz":     # Whisper got as far as ending the Voz client
                self._voz_down(err, "cpu" if cpu else None)
            self.ready = True
            self.error = err
            raise SpeechUnavailable(f"Voz speech engine failed: {e}") from e
        self.error = err

    def _transcribe_voz(self, audio: np.ndarray) -> STTResult:
        res = STTResult(duration_s=len(audio) / 16000.0, speech_s=len(audio) / 16000.0)
        t0 = time.perf_counter()
        r = self.model.transcribe(audio)
        res.ms = int((time.perf_counter() - t0) * 1000)
        if str(self.error or "").startswith("Voz:"):        # it started again after a failure
            self.error = None
            self.device, self.compute = f"voz-{self.model.ep}", self.model.ep
        text = " ".join(str(r.get("text") or "").split())
        if not _norm(text):
            res.dropped = "no speech (voz)"
            return res
        res.text = text
        res.segments = [(text, 0.0, 0.0)]
        res.engine = "voz"
        return res

    def _warmup(self, model) -> None:
        t = time.perf_counter()
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(16000 * 2) * 0.01).astype(np.float32)
        for _ in range(2):
            segs, _ = model.transcribe(audio, beam_size=1, vad_filter=False, language="en",
                                       without_timestamps=True)
            list(segs)
        log.info("STT warm-up took %d ms", (time.perf_counter() - t) * 1000)

    # ------------------------------------------------------------------ transcription
    def transcribe(self, audio: np.ndarray, hotwords: list[str] | None = None,
                   initial_prompt: str | None = None) -> STTResult:
        """Transcribe 16 kHz mono float32. ``initial_prompt`` (the tail of the previous text) gives continuity
        when a long dictation is transcribed in chunks. Serialized: safe to call from several threads."""
        with self._lock:
            return self._transcribe(audio, hotwords, initial_prompt)

    def _transcribe(self, audio: np.ndarray, hotwords: list[str] | None, initial_prompt: str | None) -> STTResult:
        st = self.cfg.get("stt", {})
        if self.model is None:
            raise ModelUnloaded("speech model is unloaded (game mode)")
        if self.engine == "voz":
            try:
                return self._transcribe_voz(audio)      # Voz has no hotwords, prompt or language option
            except Exception as e:
                if self.model.alive():               # this one request failed; the server is fine: say why
                    raise SpeechUnavailable(str(e) or "Voz transcription failed") from e
                self._voz_failed(e)                     # then transcribe this audio with Whisper below
        res = STTResult(duration_s=len(audio) / 16000.0)
        t0 = time.perf_counter()
        lang = st.get("language", "en")
        lang = None if lang in ("auto", "", None) else lang
        if self.model_name.endswith(".en"):
            lang = "en"
        long_clip = res.duration_s > TIMESTAMPS_ABOVE_S
        kwargs = dict(
            beam_size=int(st.get("beam_size", 1)), language=lang, vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=350, speech_pad_ms=200, threshold=0.45),
            condition_on_previous_text=False, temperature=_TEMPERATURES,
            no_speech_threshold=float(st.get("no_speech_threshold", 0.6)),
            log_prob_threshold=float(st.get("log_prob_threshold", -1.0)),
            compression_ratio_threshold=2.4, without_timestamps=not long_clip,
        )
        if hotwords:
            hw = ", ".join(hotwords)
            kwargs["hotwords"] = hw
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        _pad.full = long_clip
        try:
            segs_iter, info = self.model.transcribe(audio, **kwargs)
            segs = list(segs_iter)          # windows are padded while this runs (the generator is lazy)
        finally:
            _pad.full = False
        res.language = info.language
        res.speech_s = float(getattr(info, "duration_after_vad", res.duration_s))
        res.ms = int((time.perf_counter() - t0) * 1000)
        if long_clip:
            log.info("stt: long clip %.1fs (%.1fs speech) decoded with timestamps: %d segments, %d words, %d ms",
                     res.duration_s, res.speech_s, len(segs), sum(len(s.text.split()) for s in segs), res.ms)
        if not segs:
            res.dropped = "no speech (VAD)"
            return res
        res.segments = [(s.text, s.avg_logprob, s.no_speech_prob) for s in segs]
        parts = [s.text.strip() for s in segs]
        raw_text = " ".join(parts).strip()
        text = raw_text
        if len(parts) > 1:
            text = " ".join(self._collapse_repeat(part, whole_transcript=False) for part in parts).strip()
        res.avg_logprob = float(np.mean([s.avg_logprob for s in segs]))
        max_nsp = max(s.no_speech_prob for s in segs)
        text = self._collapse_repeat(text)
        res.text = text
        reason = self._hallucination_reason(text, res, max_nsp, raw_text=raw_text)
        if reason:
            res.dropped = reason            # never the text itself: it ends up in the log
            logsetup.text("stt: dropped (%s): %r", reason, text[:40])
            res.text = ""
        return res

    def transcribe_segments(self, audio: np.ndarray, offset_s: float = 0.0,
                            language: str | None = None) -> list[tuple[float, float, str]]:
        """Timestamped transcription of one chunk (<= ~30 s) of 16 kHz mono float32 for file / meeting jobs.

        Returns [(start_s, end_s, text)] with ``offset_s`` added. Same lock as dictation, so a running chunk
        delays a dictation by at most one chunk. VAD drops silence and per-segment checks filter silence
        hallucinations and collapse longer decoder loops while keeping short, confident repetitions.
        Raises ModelUnloaded while the model is unloaded (game mode) so the caller can wait and retry."""
        with self._lock:
            if self.model is None:
                raise ModelUnloaded("speech model is unloaded (game mode)")
            st = self.cfg.get("stt", {})
            lang = language or st.get("language", "en")
            lang = None if lang in ("auto", "", None) else lang
            if self.model_name.endswith(".en"):
                lang = "en"
            audio = np.asarray(audio, dtype=np.float32)
            if audio.size < 1600:       # < 0.1 s
                return []
            if self.engine == "voz":
                from .voz import words_to_segments
                try:
                    return words_to_segments(self.model.transcribe(audio).get("words"), offset_s)
                except Exception as e:
                    if self.model.alive():
                        raise
                    self._voz_failed(e)
            segs_iter, info = self.model.transcribe(
                audio, beam_size=int(st.get("beam_size", 1)), language=lang, vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200, threshold=0.45),
                condition_on_previous_text=False, temperature=_TEMPERATURES,
                no_speech_threshold=float(st.get("no_speech_threshold", 0.6)),
                log_prob_threshold=float(st.get("log_prob_threshold", -1.0)),
                compression_ratio_threshold=2.4, without_timestamps=False,
            )
            out: list[tuple[float, float, str]] = []
            for s in segs_iter:
                text = (s.text or "").strip()
                n = _norm(text)
                if not n:
                    continue
                # silence/noise hallucinations: the phrase alone is not enough, the decoder must also be unsure
                unsure = s.no_speech_prob > 0.2 or s.avg_logprob < -0.7
                low = text.lower()
                if unsure and (n in _HALLUCINATIONS or low in _HALLUCINATIONS
                               or (any(x in low for x in _ALWAYS_DROP_SUBSTR) and s.end - s.start < 8)):
                    continue
                words = n.split()
                if len(set(words)) <= 2 and (len(words) >= 12 or (unsure and len(words) >= 6)):   # decoder loop
                    continue
                text = self._collapse_repeat(text, whole_transcript=False)
                out.append((round(float(s.start) + offset_s, 3), round(float(s.end) + offset_s, 3), text))
            return out

    @staticmethod
    def _collapse_repeat(text: str, *, whole_transcript: bool = True) -> str:
        """Keep the first copy of a decoder loop, including loops within longer text."""
        words = text.split()
        original_count = len(words)
        while True:
            normalized = [word.lower().strip(".,!?;:\"'()[]{}-…–—") for word in words]
            normalized = [word if any(c.isalnum() for c in word) else "" for word in normalized]
            n = len(words)
            if whole_transcript and all(normalized):
                # Two copies of a longer phrase are enough when they make up the entire dictation.
                for size in range(1, n // 2 + 1):
                    copies, remainder = divmod(n, size)
                    min_copies = (4, 3)[size - 1] if size <= 2 else 2
                    if not remainder and copies >= min_copies and normalized == normalized[:size] * copies:
                        words = words[:size]
                        break
                if len(words) < n:
                    continue

            kept = []
            start = 0
            while start < n:
                for size in range(1, min(24, (n - start) // 3) + 1):
                    phrase = normalized[start:start + size]
                    copies = 4 if size == 1 else 3
                    end = start + size * copies
                    if not all(phrase) or normalized[start + size:end] != phrase * (copies - 1):
                        continue
                    while normalized[end:end + size] == phrase:
                        end += size

                    # Keep phrases such as "on and on and on" and short counts in timestamped speech.
                    if size == 2 and phrase[1] == "and" and end < n and normalized[end] == phrase[0]:
                        end += 1
                        kept.extend(words[start:end])
                    elif not whole_transcript and size == 2 and start == 0 and end == n == 6:
                        kept.extend(words[start:end])
                    else:
                        kept.extend(words[start:start + size])
                        if size > 1 and 0 < n - end < size and normalized[end:] == phrase[:n - end]:
                            end = n
                    start = end
                    break
                else:
                    kept.append(words[start])
                    start += 1
            if len(kept) == n:
                return text if n == original_count else " ".join(kept)
            words = kept

    @staticmethod
    def _hallucination_reason(text: str, res: STTResult, max_nsp: float, *, raw_text: str) -> str:
        n = _norm(text)
        if not n:
            return "empty"
        low = text.lower()
        if any(s in low for s in _ALWAYS_DROP_SUBSTR) and res.speech_s < 6:
            return "hallucination substring"
        known_hallucination = n in _HALLUCINATIONS or low.strip() in _HALLUCINATIONS
        unsure = max_nsp > 0.2 or res.avg_logprob < -0.7
        if known_hallucination:
            # a genuine one-word "thank you" is plausible; only drop when the audio looks like noise
            if res.speech_s < 1.5 and unsure:
                return "hallucination blacklist"
            if res.speech_s < 0.7:
                return "hallucination blacklist/very short"
        words = n.split()
        if len(words) >= 6 and len(set(words)) <= 2:
            return "repetition loop"
        if raw_text != text:
            # Collapse can hide the length of a noise loop even when Whisper is confident.
            raw_words = _norm(raw_text).split()
            if len(raw_words) >= 12 and len(set(raw_words)) == 1:
                return "repetition loop"
            if (unsure or known_hallucination) and len(raw_words) >= 6 and len(set(raw_words)) <= 2:
                return "repetition loop"
        return ""
