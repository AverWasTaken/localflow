"""Headless Whisper vs Voz benchmark over the test WAVs (no GUI, no hotkey, no llama-server).

    set LOCALFLOW_HOME=C:\\Users\\Jacob\\localflow-voz-data
    .venv\\Scripts\\python.exe scripts\\bench_voz.py [--engines whisper,voz-dml,voz-cpu] [--out tests/bench_out/bench-results.txt]

Each engine goes through Transcriber.transcribe() (the dictation path) with Jacob's speech settings (large-v3-turbo,
cuda, compute auto, en, beam 1). One warm-up clip per engine, then every clip once; latency is wall time per call.
WER is against tests/audio/*.txt and tests/bench_audio/*.txt (bench_corr: the literal words, .raw.txt).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if not os.environ.get("LOCALFLOW_HOME"):
    os.environ["LOCALFLOW_HOME"] = str(ROOT.parent / "localflow-voz-data")   # never the real %APPDATA%\LocalFlow
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from localflow.stt import Transcriber  # noqa: E402

STT = {"model": "large-v3-turbo", "device": "cuda", "compute_type": "auto", "language": "en", "beam_size": 1,
       "cpu_fallback_model": "small.en", "no_speech_threshold": 0.6, "log_prob_threshold": -1.0}


class Cfg(dict):
    """Enough of Config for Transcriber: .get("stt", {})."""


def load_wav(p: Path) -> np.ndarray:
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def reference(p: Path) -> str | None:
    for cand in (p.with_suffix(".raw.txt"), p.with_suffix(".txt")):
        if cand.is_file():
            return cand.read_text(encoding="utf-8-sig").strip()
    return None


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def edits(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[len(hyp)]


def clips() -> list[Path]:
    out = sorted((ROOT / "tests" / "audio").glob("*.wav")) + sorted((ROOT / "tests" / "bench_audio").glob("*.wav"))
    return [p for p in out if p.is_file()]


def make(engine: str) -> Transcriber:
    st = dict(STT)
    if engine.startswith("voz"):
        st["engine"] = "voz"
        st["voz_ep"] = engine.split("-", 1)[1] if "-" in engine else "auto"
    else:
        st["engine"] = "whisper"            # Voz is the default engine: Whisper runs must ask for it
    t = Transcriber(Cfg(stt=st))
    t0 = time.perf_counter()
    t.load(strict=True)
    print(f"[{engine}] loaded in {time.perf_counter() - t0:.1f}s: engine={t.engine} model={t.model_name} "
          f"device={t.device} compute={t.compute}", flush=True)
    return t


def run(engine: str, files: list[Path]) -> dict:
    t = make(engine)
    t0 = time.perf_counter()
    t.transcribe(load_wav(files[0]))            # warm-up (not counted)
    warm = time.perf_counter() - t0
    rows = {}
    for p in files:
        a = load_wav(p)
        t0 = time.perf_counter()
        r = t.transcribe(a)
        ms = (time.perf_counter() - t0) * 1000
        rows[p.name] = {"text": r.text, "ms": ms, "dur": len(a) / 16000, "dropped": r.dropped}
        print(f"[{engine}] {p.name:22s} {ms:8.0f} ms  {r.text[:90]!r}", flush=True)
    info = {"device": t.device, "compute": t.compute, "model": t.model_name, "load_ms": t.load_ms,
            "warmup_s": warm}
    t.unload()
    return {"rows": rows, "info": info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="whisper,voz-dml,voz-cpu")
    ap.add_argument("--out", default=str(ROOT / "tests" / "bench_out" / "bench-results.txt"))
    args = ap.parse_args()
    files = clips()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    results = {}
    for e in engines:
        try:
            results[e] = run(e, files)
        except Exception as ex:
            print(f"[{e}] FAILED: {type(ex).__name__}: {ex}", flush=True)
            results[e] = {"error": f"{type(ex).__name__}: {ex}"}

    L = []
    L.append(f"LocalFlow STT bench  {time.strftime('%Y-%m-%d %H:%M')}  ({len(files)} clips, SAPI-synthesised speech)")
    L.append("latency = warm wall time of Transcriber.transcribe() per clip; RTF = latency / audio length")
    for e in engines:
        r = results[e]
        if "error" in r:
            L.append(f"  {e}: FAILED {r['error']}")
        else:
            i = r["info"]
            L.append(f"  {e}: model={i['model']} device={i['device']} compute={i['compute']} "
                     f"load={i['load_ms'] / 1000:.1f}s warm-up clip={i['warmup_s']:.2f}s")
    L.append("")
    ok = [e for e in engines if "rows" in results[e]]
    tot = {e: {"ms": 0.0, "err": 0, "n": 0} for e in ok}
    tot_dur = 0.0
    for p in files:
        ref = reference(p)
        rw = words(ref) if ref else None
        dur = len(load_wav(p)) / 16000
        tot_dur += dur
        L.append(f"== {p.parent.name}/{p.name}  ({dur:.1f}s)")
        if ref:
            L.append(f"   ref      : {ref}")
        for e in ok:
            row = results[e]["rows"][p.name]
            tot[e]["ms"] += row["ms"]
            w = ""
            if rw:
                n = edits(rw, words(row["text"]))
                tot[e]["err"] += n
                tot[e]["n"] += len(rw)
                w = f" WER {100 * n / max(1, len(rw)):5.1f}%"
            drop = f" [dropped: {row['dropped']}]" if row["dropped"] else ""
            L.append(f"   {e:9s}: {row['ms']:7.0f} ms RTF {row['ms'] / 1000 / dur:.3f}{w} | {row['text']}{drop}")
        L.append("")
    L.append(f"TOTALS over {len(files)} clips, {tot_dur:.1f}s of audio")
    for e in ok:
        t = tot[e]
        wer = f"{100 * t['err'] / max(1, t['n']):.1f}% ({t['err']}/{t['n']} words)" if t["n"] else "n/a"
        L.append(f"   {e:9s}: {t['ms']:8.0f} ms total, RTF {t['ms'] / 1000 / tot_dur:.3f}, "
                 f"{tot_dur / max(1e-9, t['ms'] / 1000):.0f}x real time, WER {wer}")
    text = "\n".join(L) + "\n"
    print("\n" + text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
