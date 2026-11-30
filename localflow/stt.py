"""Speech-to-text kept warm on the GPU: Parakeet TDT 0.6B v3 (ONNX Runtime, localflow.parakeet) or faster-whisper
(CTranslate2, with hallucination filtering). ``stt.engine`` picks one; Transcriber has the same interface for both."""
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

from . import parakeet

log = logging.getLogger(__name__)

# Blackwell (sm_120) has no precompiled CTranslate2 kernels in some wheels; the driver JIT-compiles PTX
# the first time (~30 s) and caches it. Make sure that cache is big enough to never be evicted.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))
os.environ.setdefault("CUDA_CACHE_DISABLE", "0")

# A single 0.0 leaves the compression ratio check with no retry. Clean decodes still stop at 0.0.
_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

MODEL_REPOS = {
    "large-v3-turbo": "h2oai/faster-whisper-large-v3-turbo",
    "turbo": "h2oai/faster-whisper-large-v3-turbo",
    "small.en": "Systran/faster-whisper-small.en",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v3": "Systran/faster-whisper-large-v3",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "tiny.en": "Systran/faster-whisper-tiny.en",
}
ENGINES = ("parakeet", "whisper")


def configured_engine(cfg) -> str:
    """``stt.engine`` of a Config or a plain dict ("whisper" when it names none: dicts built by hand, old callers)."""
    st = cfg.get("stt", {}) or {}
    engine = str(st.get("engine") or "whisper").lower()
    return engine if engine in ENGINES else "whisper"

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


class ModelUnloaded(RuntimeError):
    """transcribe() was called while the model is unloaded (game mode)."""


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
        self.engine = ""            # engine of the loaded model: "parakeet" | "whisper" ("" = nothing loaded)
        self.on_stage = None        # optional callback(text): "Downloading speech model ..." / "Loading speech model ..."
        self.cancel = threading.Event()     # set on quit: stops a first-start Parakeet download
        self.parakeet_loader = None         # tests: fake onnx-asr loader (see parakeet.ParakeetEngine)
        self._lock = threading.RLock()

    @property
    def display_name(self) -> str:
        """Model name for the tray and the pill."""
        return parakeet.PARAKEET_LABEL if self.engine == "parakeet" else self.model_name

    def loaded_matches(self, cfg) -> bool:
        """The ready model is the one ``cfg`` asks for (engine, and the Whisper model for Whisper)."""
        engine = configured_engine(cfg)
        if not self.ready or self.engine != engine:
            return False
        return engine == "parakeet" or self.model_name == (cfg.get("stt", {}) or {}).get("model", "large-v3-turbo")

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
            if length != 3000:
                return orig(arr, length, axis=axis)
            tgt = min(3000, max(min_frames, int(np.ceil(n / 250.0)) * 250))
            return orig(arr, tgt, axis=axis)

        ft.pad_or_trim = dyn
        ft._lf_patched = True

    def _resolve(self, name: str) -> tuple[str, bool]:
        if os.path.isdir(name):
            return name, True
        repo = MODEL_REPOS.get(name, name)
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(repo, local_files_only=True), True
        except Exception:
            return repo, False   # let faster-whisper download it

    def _stage(self, text: str) -> None:
        cb = self.on_stage
        if cb is not None:
            try:
                cb(text)
            except Exception:
                log.debug("on_stage callback failed", exc_info=True)

    def _resolve_staged(self, name: str) -> str:
        """_resolve + tell the UI whether this is a (possibly long, first run) download or a load from disk."""
        path, local = self._resolve(name)
        log.info("speech model %s: %s", name, "loading from disk" if local else "not cached - downloading")
        if not local:
            try:        # LocalFlow fetches it: a later switch to Parakeet may remove it (localflow.sttmodels)
                from .sttmodels import ensure_whisper_recorded
                ensure_whisper_recorded(name)
            except Exception:
                log.debug("speech model manifest update failed", exc_info=True)
        self._stage("Loading speech model..." if local else "Downloading speech model (first start only)...")
        return path

    def _install(self, model, device: str, compute: str, name: str, engine: str = "whisper") -> None:
        """Swap in a loaded model (the previous one served until now) and free the previous one."""
        with self._lock:
            old, old_engine = self.model, self.engine
            self.model = model
            self.device, self.compute, self.model_name = device, compute, name
            self.engine = engine
        if old is not None and old is not model:
            self._release(old, old_engine)

    @staticmethod
    def _release(m, engine: str) -> None:
        try:
            if engine == "parakeet":
                m.close()
            elif engine == "whisper" or hasattr(m, "model"):
                m.model.unload_model()
        except Exception:
            log.debug("releasing the previous speech model failed", exc_info=True)

    def unload(self) -> None:
        """Drop the model and give its weights back to the GPU (waits for a running transcription)."""
        with self._lock:
            self.ready = False
            m, self.model = self.model, None
            engine, self.engine = self.engine, ""
            self.device, self.compute, self.model_name = "unloaded", "?", "?"
            if m is not None:
                self._release(m, engine)
            del m
        import gc
        gc.collect()
        log.info("STT unloaded")

    def load(self, strict: bool = False, device: Optional[str] = None, compute: Optional[str] = None,
             name: Optional[str] = None, cpu_threads: Optional[int] = None, engine: Optional[str] = None) -> None:
        """Load the model from cfg ``stt.*`` (or the given overrides) while the current one keeps serving; it is
        swapped out only once the new one works. ``engine`` overrides ``stt.engine``; ``name`` and ``compute`` are
        Whisper settings. With ``strict`` a failure raises instead of falling back to the CPU: for Whisper the
        small CPU model, for Parakeet the same model on the CPU provider. Parakeet never falls back to Whisper."""
        if (engine or configured_engine(self.cfg)) == "parakeet":
            self._load_parakeet(strict, device, cpu_threads)
            return
        add_cuda_dll_dirs()
        from faster_whisper import WhisperModel
        self._patch_dynamic_padding()
        st = self.cfg.get("stt", {})
        t0 = time.perf_counter()
        name = name or st.get("model", "large-v3-turbo")
        device = device or st.get("device", "cuda")
        compute = compute or st.get("compute_type", "float16")
        try:
            if device == "cuda" and _cuda_device_count() == 0:
                # skip straight to the CPU model instead of downloading the big GPU model just to fail on it
                raise RuntimeError("no CUDA device available")
            path = self._resolve_staged(name)
            extra = {"cpu_threads": int(cpu_threads)} if cpu_threads else {}
            model = WhisperModel(path, device=device, compute_type=compute, **extra)
            self._warmup(model)
            self._install(model, device, compute, name, "whisper")
        except Exception as e:
            if strict:
                raise
            log.error("!!! GPU/primary STT load FAILED (%s: %s) - falling back to CPU int8 %s !!!",
                      type(e).__name__, e, st.get("cpu_fallback_model", "small.en"))
            self.error = f"{type(e).__name__}: {e}"
            fb = st.get("cpu_fallback_model", "small.en")
            path = self._resolve_staged(fb)
            model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=8)
            self._warmup(model)
            self._install(model, "cpu", "int8", fb, "whisper")
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        self.ready = True
        log.info("STT ready: model=%s device=%s compute=%s load=%d ms", self.model_name, self.device,
                 self.compute, self.load_ms)

    # ------------------------------------------------------------------ Parakeet
    def _ensure_parakeet_files(self) -> None:
        """Download the Parakeet files on the first start (resumable, checked). Never anything else."""
        if parakeet.files_present():
            return
        from .sttmodels import download_parakeet, fmt_size
        log.info("speech model %s: not on disk - downloading", parakeet.PARAKEET_MODEL)
        base = "Downloading speech model (first start only)..."
        self._stage(base)
        last = [-1]

        def prog(done: int, total: int) -> None:
            pct = int(done * 100 / total) if total else 100
            if pct != last[0]:
                last[0] = pct
                self._stage(f"{base} {pct}% ({fmt_size(done)} / {fmt_size(total)})")
        download_parakeet(prog, self.cancel)

    def _load_parakeet(self, strict: bool, device: Optional[str], cpu_threads: Optional[int]) -> None:
        st = self.cfg.get("stt", {}) or {}
        t0 = time.perf_counter()
        self.error = None
        want = device or st.get("device", "cuda")
        want = "cpu" if want == "cpu" else "cuda"
        self._ensure_parakeet_files()
        attempts = [want] if (strict or want == "cpu") else ["cuda", "cpu"]
        if want == "cuda" and _cuda_device_count() == 0:
            if strict:
                raise RuntimeError("no CUDA device available")
            log.warning("Parakeet: no CUDA device - loading it on the CPU")
            self.error = "RuntimeError: no CUDA device available"
            attempts = ["cpu"]
        self._stage("Loading speech model...")
        for i, dev in enumerate(attempts):
            try:
                threads = cpu_threads or (8 if dev == "cpu" else 0)
                eng = parakeet.ParakeetEngine(parakeet.model_dir(), device=dev, cpu_threads=threads,
                                              loader=self.parakeet_loader).load()
                self._warmup_parakeet(eng)
                self._install(eng, eng.device, parakeet.QUANTIZATION, parakeet.PARAKEET_MODEL, "parakeet")
                break
            except Exception as e:
                if i == len(attempts) - 1:
                    raise
                self.error = f"{type(e).__name__}: {e}"
                log.error("!!! Parakeet on the GPU FAILED (%s) - loading it on the CPU !!!", self.error)
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        self.ready = True
        log.info("STT ready: model=%s device=%s compute=%s load=%d ms", self.model_name, self.device,
                 self.compute, self.load_ms)

    @staticmethod
    def _warmup_parakeet(eng) -> None:
        t = time.perf_counter()
        rng = np.random.default_rng(0)
        eng.transcribe((rng.standard_normal(16000) * 0.01).astype(np.float32))
        log.info("STT warm-up took %d ms", (time.perf_counter() - t) * 1000)

    def _transcribe_parakeet(self, audio: np.ndarray) -> STTResult:
        """Speech windows (Silero) of at most parakeet.MAX_WINDOW_S, each decoded, texts joined. Language, hotwords
        and prompt are Whisper settings and do not apply; neither do Whisper's hallucination guards."""
        audio = np.asarray(audio, dtype=np.float32)
        res = STTResult(duration_s=len(audio) / 16000.0)
        t0 = time.perf_counter()
        regions = parakeet.speech_regions(audio)
        res.speech_s = sum(b - a for a, b in regions) / 16000.0
        parts = []
        for a, b in parakeet.speech_windows(regions):
            text = self.model.transcribe(audio[a:b]).strip()
            if text:
                parts.append(text)
        res.segments = [(p, 0.0, 0.0) for p in parts]
        res.text = " ".join(parts).strip()
        if not res.text:
            res.dropped = "empty" if regions else "no speech (VAD)"
        res.ms = int((time.perf_counter() - t0) * 1000)
        return res

    def _parakeet_segments(self, audio: np.ndarray, offset_s: float) -> list[tuple[float, float, str]]:
        out: list[tuple[float, float, str]] = []
        for a, b in parakeet.speech_windows(parakeet.speech_regions(audio, min_silence_ms=500)):
            text, tokens, times = self.model.transcribe_timestamped(audio[a:b])
            if not text:
                continue
            base = offset_s + a / 16000.0
            dur = (b - a) / 16000.0
            for lo, hi, words in parakeet.sentence_segments(tokens, times, dur) or [(0.0, dur, text)]:
                out.append((round(base + lo, 3), round(base + hi, 3), words))
        return out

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
        if self.engine == "parakeet":
            return self._transcribe_parakeet(audio)
        res = STTResult(duration_s=len(audio) / 16000.0)
        t0 = time.perf_counter()
        lang = st.get("language", "en")
        lang = None if lang in ("auto", "", None) else lang
        if self.model_name.endswith(".en"):
            lang = "en"
        kwargs = dict(
            beam_size=int(st.get("beam_size", 1)), language=lang, vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=350, speech_pad_ms=200, threshold=0.45),
            condition_on_previous_text=False, temperature=_TEMPERATURES,
            no_speech_threshold=float(st.get("no_speech_threshold", 0.6)),
            log_prob_threshold=float(st.get("log_prob_threshold", -1.0)),
            compression_ratio_threshold=2.4, without_timestamps=True,
        )
        if hotwords:
            hw = ", ".join(hotwords)
            kwargs["hotwords"] = hw
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        segs_iter, info = self.model.transcribe(audio, **kwargs)
        segs = list(segs_iter)
        res.language = info.language
        res.speech_s = float(getattr(info, "duration_after_vad", res.duration_s))
        res.ms = int((time.perf_counter() - t0) * 1000)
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
            res.dropped = reason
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
            if self.engine == "parakeet":       # picks the language itself
                return self._parakeet_segments(audio, offset_s)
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
            return f"hallucination substring ({text[:40]!r})"
        known_hallucination = n in _HALLUCINATIONS or low.strip() in _HALLUCINATIONS
        unsure = max_nsp > 0.2 or res.avg_logprob < -0.7
        if known_hallucination:
            # a genuine one-word "thank you" is plausible; only drop when the audio looks like noise
            if res.speech_s < 1.5 and unsure:
                return f"hallucination blacklist ({text[:40]!r})"
            if res.speech_s < 0.7:
                return f"hallucination blacklist/very short ({text[:40]!r})"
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
