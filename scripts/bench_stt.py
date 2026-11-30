"""Speech model benchmark: Parakeet TDT 0.6B v3 (ONNX Runtime) against Whisper (faster-whisper) on the same audio.

Run it on the PC to test (NVIDIA GPU), from the LocalFlow folder, with LocalFlow quit (it holds GPU memory):

    .venv\\Scripts\\python.exe scripts\\bench_stt.py talk1.wav talk2.flac --dict dict.json

Audio: any files soundfile can read (wav, flac, ogg, mp3 with a recent libsndfile); they are mixed down to mono 16 kHz.
The files are joined into one track and cut into a 3 s, a 15 s and a 90 s clip (the track repeats when it is shorter).

Per engine it prints: load time, GPU memory after loading (nvidia-smi or pynvml; "n/a" without them), seconds of audio
per second of compute for each clip (best of --runs, after one warm-up), and the transcripts of the clips and of
every file. Engines load one after the other in this process, through LocalFlow's own Transcriber (same speech
windows, same settings as dictation).

Dictionary case (optional, ``--dict``): a JSON file

    {"words": ["Kubernetes", "Jacob", "Postgres"],
     "clips": {"dict1.wav": ["Kubernetes", "Jacob"], "dict2.wav": ["Postgres"]}}

``words`` is the dictionary (Whisper gets them as hotwords, as in the app); ``clips`` names audio files (given on the
command line too) and the dictionary words spoken in each. Each engine is scored as "dictionary words spelled right"
without and with the sounds-like step (localflow/soundslike.py; the app runs it on Parakeet only). Without
``clips`` the words of every file are counted. Without ``--dict`` the dictionary of your config.json is used, if any.

Options:
    --engines parakeet,whisper   which engines, in this order (default both)
    --whisper-model NAME         default large-v3-turbo
    --device cuda|cpu            default cuda
    --language CODE              Whisper's language (default en; Parakeet detects it)
    --parakeet-precision int8|fp32   int8 is what LocalFlow ships; fp32 downloads 2.5 GB more into
                                 models/parakeet-tdt-0.6b-v3-fp32 for a comparison
    --runs N                     timed runs per clip (default 3)
    --json FILE                  also write the results as JSON

Models that are not on disk are downloaded first (Parakeet into models/, Whisper into the Hugging Face cache).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

SR = 16000
CLIPS = (("short", 3), ("medium", 15), ("long", 90))


# ----------------------------------------------------------------------------- audio
def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr)
        mono = resample_poly(mono, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def make_clips(track: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for name, secs in CLIPS:
        n = secs * SR
        reps = int(np.ceil(n / max(1, len(track))))
        out[name] = np.tile(track, reps)[:n].copy()
    return out


# ----------------------------------------------------------------------------- GPU memory
def gpu_memory_mb() -> dict:
    """{"process": MB used by this process or None, "total_used": MB used on GPU 0 or None, "source": ...}."""
    pid = os.getpid()
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        used = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
        proc = None
        try:
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                if p.pid == pid and p.usedGpuMemory:
                    proc = p.usedGpuMemory / 2**20
        except Exception:
            pass
        return {"process": proc, "total_used": used, "source": "pynvml"}
    except Exception:
        pass
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        used = float(q.stdout.strip().splitlines()[0]) if q.returncode == 0 and q.stdout.strip() else None
        proc = None
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        for line in a.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] == str(pid):
                proc = float(parts[1])
        if used is not None:
            return {"process": proc, "total_used": used, "source": "nvidia-smi"}
    except Exception:
        pass
    return {"process": None, "total_used": None, "source": "n/a"}


def fmt_mem(before: dict, after: dict) -> str:
    if after["source"] == "n/a":
        return "n/a"
    if after["process"] is not None:
        return f"{after['process']:.0f} MB (this process, {after['source']})"
    if after["total_used"] is not None and before["total_used"] is not None:
        return f"+{after['total_used'] - before['total_used']:.0f} MB (GPU total, {after['source']})"
    return "n/a"


# ----------------------------------------------------------------------------- engines
def make_transcriber(engine: str, args):
    from localflow.stt import Transcriber
    cfg = {"stt": {"engine": engine, "model": args.whisper_model, "device": args.device,
                   "compute_type": "float16" if args.device == "cuda" else "int8", "language": args.language,
                   "beam_size": 1, "cpu_fallback_model": "small.en"}}
    t = Transcriber(cfg)
    t.on_stage = lambda text: print(f"    {text}", flush=True)
    return t


def load_engine(engine: str, args):
    """(transcriber, load seconds). Strict: a GPU failure is reported, not hidden by a CPU fallback."""
    t = make_transcriber(engine, args)
    from localflow import parakeet, sttmodels
    if engine == "parakeet":
        files = parakeet.FILES if args.parakeet_precision == "int8" else parakeet.FILES_FP32
        d = parakeet.model_dir() if args.parakeet_precision == "int8" else \
            parakeet.model_dir().with_name("parakeet-tdt-0.6b-v3-fp32")
        if not parakeet.files_present(d, files):
            size = sttmodels.fmt_size(parakeet.missing_bytes(d, files))
            print(f"    downloading Parakeet {args.parakeet_precision} ({size})", flush=True)
            sttmodels.download_parakeet(lambda done, total: None, directory=d, files=files)
        t0 = time.perf_counter()
        eng = parakeet.ParakeetEngine(d, device=args.device,
                                      quantization=parakeet.QUANTIZATION if args.parakeet_precision == "int8" else None)
        eng.load()
        t._warmup_parakeet(eng)
        t._install(eng, eng.device, args.parakeet_precision, parakeet.PARAKEET_MODEL, "parakeet")
        t.ready = True
        return t, time.perf_counter() - t0
    if not sttmodels.whisper_cached(args.whisper_model):
        print(f"    downloading Whisper {args.whisper_model}", flush=True)
        sttmodels.download_whisper(args.whisper_model)
    t0 = time.perf_counter()
    t.load(strict=True, engine="whisper")
    return t, time.perf_counter() - t0


def count_words(text: str, words: list[str]) -> int:
    """How many of ``words`` appear in ``text`` spelled exactly (case-sensitive, whole words)."""
    n = 0
    for w in words:
        if re.search(r"(?<![\w])" + re.escape(w) + r"(?![\w])", text):
            n += 1
    return n


def bench_engine(engine: str, args, clips: dict, files: list[tuple[Path, np.ndarray]], dic: dict) -> dict:
    from localflow import soundslike
    print(f"\n=== {engine} ===", flush=True)
    before = gpu_memory_mb()
    res: dict = {"engine": engine}
    try:
        t, load_s = load_engine(engine, args)
    except Exception as e:
        print(f"  LOAD FAILED: {type(e).__name__}: {e}")
        res["error"] = f"{type(e).__name__}: {e}"
        return res
    after = gpu_memory_mb()
    res.update(model=t.display_name, device=t.device, load_s=round(load_s, 2), vram=fmt_mem(before, after))
    print(f"  model {t.display_name} on {t.device} ({t.compute}), loaded in {load_s:.1f} s, GPU memory {res['vram']}")
    hot = dic.get("words") or None
    res["clips"] = {}
    for name, audio in clips.items():
        t.transcribe(audio, hotwords=hot)              # warm-up for this length
        times, text = [], ""
        for _ in range(max(1, args.runs)):
            t0 = time.perf_counter()
            r = t.transcribe(audio, hotwords=hot)
            times.append(time.perf_counter() - t0)
            text = r.text
        best = min(times)
        speed = (len(audio) / SR) / best if best > 0 else float("inf")
        res["clips"][name] = {"audio_s": len(audio) / SR, "compute_s": round(best, 3), "x_realtime": round(speed, 1),
                              "text": text}
        print(f"  {name:6s} {len(audio) / SR:5.0f} s audio: {best * 1000:7.0f} ms  -> {speed:6.1f} s audio / s")
        print(f"         {text}")
    res["files"] = {}
    for path, audio in files:
        r = t.transcribe(audio, hotwords=hot)
        res["files"][path.name] = r.text
        print(f"  [{path.name}] {r.text}")
    words = dic.get("words") or []
    if words:
        expect = dic.get("clips") or {}
        total = right = right_fixed = 0
        for path, _audio in files:
            text = res["files"][path.name]
            want = expect.get(path.name) if expect else words
            if not want:
                continue
            fixed = soundslike.correct(text, words)
            total += len(want)
            right += count_words(text, want)
            right_fixed += count_words(fixed, want)
            if fixed != text:
                print(f"  sounds-like [{path.name}] {fixed}")
        res["dictionary"] = {"expected": total, "right": right, "right_with_soundslike": right_fixed}
        print(f"  dictionary words spelled right: {right}/{total} without the sounds-like step, "
              f"{right_fixed}/{total} with it" + ("  (the app uses it on Parakeet only)" if engine == "whisper" else ""))
    t.unload()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("audio", nargs="+", type=Path)
    ap.add_argument("--dict", type=Path, help="dictionary case JSON (see the top of this file)")
    ap.add_argument("--engines", default="parakeet,whisper")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--language", default="en")
    ap.add_argument("--parakeet-precision", default="int8", choices=("int8", "fp32"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)

    import logging
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    files = [(p, load_audio(p)) for p in args.audio]
    track = np.concatenate([a for _p, a in files])
    clips = make_clips(track)
    dic: dict = {}
    if args.dict:
        dic = json.loads(args.dict.read_text(encoding="utf-8"))
    else:
        try:
            from localflow.paths import CONFIG_PATH
            words = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("dictionary", {}).get("words", [])
            dic = {"words": [str(w) for w in words if str(w).strip()]}
        except Exception:
            dic = {}
    print(f"{len(files)} file(s), {len(track) / SR:.1f} s of audio; dictionary: {len(dic.get('words') or [])} words")
    used = gpu_memory_mb()["total_used"]
    print("GPU memory in use before loading: " + ("n/a" if used is None else f"{used:.0f} MB"))
    results = []
    for engine in [e.strip() for e in args.engines.split(",") if e.strip()]:
        if engine not in ("parakeet", "whisper"):
            print(f"unknown engine {engine!r}")
            return 2
        results.append(bench_engine(engine, args, clips, files, dic))
    print("\n=== summary ===")
    for r in results:
        if "error" in r:
            print(f"  {r['engine']:8s} failed: {r['error']}")
            continue
        speeds = "  ".join(f"{n} {c['x_realtime']}x" for n, c in r["clips"].items())
        d = r.get("dictionary")
        dtxt = f"  dictionary {d['right']}/{d['expected']} -> {d['right_with_soundslike']}/{d['expected']}" if d else ""
        print(f"  {r['engine']:8s} load {r['load_s']} s  GPU {r['vram']}  {speeds}{dtxt}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"results written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
