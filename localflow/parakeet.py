"""NVIDIA Parakeet TDT 0.6B v3 in the main environment: ONNX Runtime through onnx-asr, in this process.

The weights are the ONNX export ``istupakov/parakeet-tdt-0.6b-v3-onnx`` (licence CC BY 4.0, like NVIDIA's original),
pinned to one revision and checked by size and SHA-256 when downloaded (``localflow.sttmodels``). LocalFlow keeps
them in its own models folder, never in the shared Hugging Face cache.

int8 weights on both providers: one set of files (about 670 MB) serves the GPU (CUDA execution provider) and the CPU
(no NVIDIA GPU, or game mode ``while_active: cpu``), so only one speech model is ever on disk. fp32 would be 2.5 GB
and a second copy for the CPU. ``FILES_FP32`` stays here for ``scripts/bench_stt.py``.

The model takes at most about 25 s per call (``MAX_WINDOW_S``). Longer audio is split into speech windows with the
Silero VAD that ships with faster-whisper and the texts are joined. Token timestamps give sentence segments for
meetings and audio files. Parakeet picks the language itself (25 European languages, ``LANGUAGES``); Whisper's
language, hotwords and prompt settings do not apply to it.
"""
from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

from .modeldl import ModelInfo
from .paths import MODELS_DIR

log = logging.getLogger(__name__)

PARAKEET_MODEL = "parakeet-tdt-0.6b-v3"         # Transcriber.model_name while Parakeet is loaded
PARAKEET_LABEL = "Parakeet TDT 0.6B v3"
ONNX_ASR_NAME = "nemo-parakeet-tdt-0.6b-v3"      # onnx-asr's name for this model
REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
REVISION = "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce"   # 2026-02-17
LICENSE = "CC BY 4.0"
QUANTIZATION = "int8"
MODEL_DIR_NAME = "parakeet-tdt-0.6b-v3-int8"     # folder in models/
SAMPLE_RATE = 16000
MAX_WINDOW_S = 25
MAX_SAMPLES = MAX_WINDOW_S * SAMPLE_RATE

# the 25 languages on the model card (ISO 639-1)
LANGUAGES = {
    "bg": "Bulgarian", "hr": "Croatian", "cs": "Czech", "da": "Danish", "nl": "Dutch", "en": "English",
    "et": "Estonian", "fi": "Finnish", "fr": "French", "de": "German", "el": "Greek", "hu": "Hungarian",
    "it": "Italian", "lv": "Latvian", "lt": "Lithuanian", "mt": "Maltese", "pl": "Polish", "pt": "Portuguese",
    "ro": "Romanian", "sk": "Slovak", "sl": "Slovenian", "es": "Spanish", "sv": "Swedish", "ru": "Russian",
    "uk": "Ukrainian",
}


def _hf(name: str, size: int, sha256: str) -> ModelInfo:
    return ModelInfo(name, f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", size, sha256)


FILES: tuple[ModelInfo, ...] = (
    _hf("encoder-model.int8.onnx", 652183999, "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09"),
    _hf("decoder_joint-model.int8.onnx", 18202004, "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70"),
    _hf("vocab.txt", 93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    _hf("config.json", 97, "666903c76b9798caf2c210afd4f6cd60b08a8dbf9800ec8d7a3bc0d2148ac466"),
)
# full precision, only for the benchmark (scripts/bench_stt.py --parakeet-precision fp32); about 2.5 GB
FILES_FP32: tuple[ModelInfo, ...] = (
    _hf("encoder-model.onnx", 41770866, "98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1"),
    _hf("encoder-model.onnx.data", 2435420160, "9a22d372c51455c34f13405da2520baefb7125bd16981397561423ed32d24f36"),
    _hf("decoder_joint-model.onnx", 72520893, "e978ddf6688527182c10fde2eb4b83068421648985ef23f7a86be732be8706c1"),
    FILES[2], FILES[3],
)
DOWNLOAD_SIZE = sum(f.size for f in FILES)


def model_dir(models_dir: Optional[Path] = None) -> Path:
    return Path(models_dir if models_dir is not None else MODELS_DIR) / MODEL_DIR_NAME


def files_present(directory: Optional[Path] = None, files=FILES) -> bool:
    """Every model file is there with its pinned size (the hash was checked when it was downloaded)."""
    d = Path(directory) if directory is not None else model_dir()
    try:
        return all((d / f.name).is_file() and (d / f.name).stat().st_size == f.size for f in files)
    except OSError:
        return False


def missing_bytes(directory: Optional[Path] = None, files=FILES) -> int:
    d = Path(directory) if directory is not None else model_dir()
    n = 0
    for f in files:
        p = d / f.name
        try:
            if p.is_file() and p.stat().st_size == f.size:
                continue
        except OSError:
            pass
        n += f.size
    return n


def language_code(lang) -> str:
    return str(lang or "").strip().lower().replace("_", "-").split("-")[0]


def supports_language(lang) -> bool:
    """True for "" / "auto" (Parakeet detects the language) and for its 25 languages."""
    code = language_code(lang)
    return code in ("", "auto") or code in LANGUAGES


# ----------------------------------------------------------------------------- speech windows
def speech_regions(audio: np.ndarray, min_silence_ms: int = 350) -> list[tuple[int, int]]:
    """Silero speech regions (sample offsets), each at most MAX_WINDOW_S long."""
    if audio.size < SAMPLE_RATE // 10:
        return []
    from faster_whisper.vad import get_speech_timestamps
    return [(int(p["start"]), int(p["end"])) for p in get_speech_timestamps(
        audio, threshold=0.45, min_silence_duration_ms=min_silence_ms, speech_pad_ms=200,
        max_speech_duration_s=MAX_WINDOW_S)]


def speech_windows(regions: list[tuple[int, int]], max_samples: int = MAX_SAMPLES) -> Iterator[tuple[int, int]]:
    """Join neighbouring speech regions into windows of at most ``max_samples`` (pauses inside a window stay, so the
    model keeps its context). Cuts always fall between two regions."""
    if not regions:
        return
    start, end = regions[0]
    for nxt_start, nxt_end in regions[1:]:
        if nxt_end - start > max_samples:
            yield start, end
            start = nxt_start
        end = nxt_end
    yield start, end


_SENTENCE_END = re.compile(r"[.!?…][\"'’”)\]]*$")


def sentence_segments(tokens, timestamps, duration: float) -> list[tuple[float, float, str]]:
    """Group decoded tokens (strings, a leading space starts a word) with their start times into timed sentences.
    A token ends where the next one starts; the last one ends at ``duration`` (at most 1.5 s after it starts)."""
    tokens = list(tokens or [])
    times = [float(t) for t in (timestamps or [])]
    if not tokens or len(times) != len(tokens):
        return []
    out: list[tuple[float, float, str]] = []
    text, start, end = "", 0.0, 0.0
    for i, tok in enumerate(tokens):
        t0 = min(duration, max(0.0, times[i]))
        t1 = times[i + 1] if i + 1 < len(tokens) else min(duration, t0 + 1.5)
        t1 = min(duration, max(t0, t1))
        if text and tok[:1].isspace() and _SENTENCE_END.search(text.rstrip()):
            if text.strip():
                out.append((start, end, " ".join(text.split())))
            text = ""
        if not text.strip():
            start = t0
        text += tok
        end = t1
    if text.strip():
        out.append((start, end, " ".join(text.split())))
    return out


# ----------------------------------------------------------------------------- engine
def prepare_cuda() -> None:
    """Make the CUDA 12 / cuDNN 9 DLLs of the nvidia-*-cu12 pip packages loadable for ONNX Runtime: the same files
    ctranslate2 uses (stt.add_cuda_dll_dirs), preloaded by full path so the loader reuses them by name."""
    from .stt import add_cuda_dll_dirs
    add_cuda_dll_dirs()
    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
    except Exception:
        log.warning("ONNX Runtime could not preload the CUDA DLLs", exc_info=True)


def _onnx_asr_loader(directory: Path, providers: list, sess_options, quantization: Optional[str]):
    import onnx_asr
    return onnx_asr.load_model(ONNX_ASR_NAME, path=str(directory), quantization=quantization,
                               sess_options=sess_options, providers=providers,
                               resampler_config={"providers": ["CPUExecutionProvider"]})


def _session_providers(model) -> list[str]:
    """Execution providers the encoder session really runs on ([] if unknown)."""
    asr = getattr(model, "asr", None)
    enc = getattr(asr, "_encoder", None)
    try:
        return list(enc.get_providers()) if enc is not None else []
    except Exception:
        return []


class ParakeetEngine:
    """One loaded Parakeet model (two ONNX Runtime sessions). Not thread-safe: Transcriber serializes calls."""

    def __init__(self, directory: Optional[Path] = None, device: str = "cuda", cpu_threads: int = 0,
                 quantization: Optional[str] = QUANTIZATION, loader: Optional[Callable] = None):
        self.directory = Path(directory) if directory is not None else model_dir()
        self.device = "cuda" if device == "cuda" else "cpu"
        self.cpu_threads = int(cpu_threads or 0)
        self.quantization = quantization
        self._loader = loader
        self.model = None
        self._timestamped = None

    def load(self) -> "ParakeetEngine":
        loader = self._loader
        sess_options = None
        if loader is None:                  # the real runtime (tests pass a fake loader)
            loader = _onnx_asr_loader
            if self.device == "cuda":
                prepare_cuda()
            import onnxruntime as ort
            if self.device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("this ONNX Runtime has no CUDA execution provider (is the CPU-only onnxruntime "
                                   "package installed over onnxruntime-gpu?)")
            sess_options = ort.SessionOptions()
            sess_options.log_severity_level = 3
            if self.cpu_threads:
                sess_options.intra_op_num_threads = self.cpu_threads
        if self.device == "cuda":
            providers = [("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested",
                                                    "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        model = loader(self.directory, providers, sess_options, self.quantization)
        running = _session_providers(model)
        if self.device == "cuda" and running and running[0] != "CUDAExecutionProvider":
            # ONNX Runtime silently drops a provider it can't start: say where the model really runs
            log.warning("Parakeet: CUDA execution provider did not start (running on %s)", running)
            self.device = "cpu"
        self.model = model
        self._timestamped = None
        return self

    def transcribe(self, audio: np.ndarray) -> str:
        if self.model is None:
            raise RuntimeError("Parakeet model is not loaded")
        return str(self.model.recognize(np.ascontiguousarray(audio, dtype=np.float32), sample_rate=SAMPLE_RATE)
                   or "").strip()

    def transcribe_timestamped(self, audio: np.ndarray) -> tuple[str, list, list]:
        """(text, tokens, token start times in seconds)."""
        if self.model is None:
            raise RuntimeError("Parakeet model is not loaded")
        if self._timestamped is None:
            self._timestamped = self.model.with_timestamps()
        r = self._timestamped.recognize(np.ascontiguousarray(audio, dtype=np.float32), sample_rate=SAMPLE_RATE)
        return (str(getattr(r, "text", "") or "").strip(), list(getattr(r, "tokens", None) or []),
                list(getattr(r, "timestamps", None) or []))

    def close(self) -> None:
        """Drop both sessions: their CUDA memory arenas go with them."""
        self.model = None
        self._timestamped = None
        gc.collect()
