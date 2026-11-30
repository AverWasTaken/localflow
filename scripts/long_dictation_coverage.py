"""Coverage check for long dictations: does the end of a 30-90 s dictation make it into the text?

Builds clips with known text from LibriSpeech (public-domain LibriVox readings, CC BY 4.0 transcripts) and runs
them through the app's own release path, Pipeline.process(), with AI cleanup off. Streaming mode feeds the audio
to a StreamSession in real time (20 ms chunks on a wall-clock schedule), like the microphone would.

Coverage = share of the reference words found in the output (word alignment), counted separately for the
first and the second half of the clip by time. A second half far below the first half is lost speech.

    python scripts/long_dictation_coverage.py make --librispeech <LibriSpeech/test-clean> --out <clips dir>
    python scripts/long_dictation_coverage.py run --clips <clips dir> [--model large-v3-turbo --device cuda
        --compute float16] [--modes single stream] [--speed 1.0] [--only 32 38] [--words LocalFlow] [--json out.json]

Nothing is typed or pasted; no LLM server is started.
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SR = 16000


# ----------------------------------------------------------------------------- clips
def _read_audio(p: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(p), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, (p, sr)
    return x


def make_clips(libri: Path, out: Path, lengths: list[float], seed: int = 1) -> None:
    """Concatenate consecutive utterances of one chapter (one reader) with natural gaps (0.3-0.9 s, and one
    1.6 s thinking pause per 20 s) and cut at the utterance boundary closest to each target length."""
    out.mkdir(parents=True, exist_ok=True)
    chapters = []
    for trans in sorted(libri.glob("*/*/*.trans.txt")):
        rows = [ln.split(" ", 1) for ln in trans.read_text().splitlines() if ln.strip()]
        chapters.append((trans.parent, rows))
    rng = random.Random(seed)
    for target in lengths:
        for variant, gap_lo, gap_hi in (("natural", 0.3, 0.9), ("dense", 0.12, 0.2)):
            # pick the chapter whose utterances get closest to the target (different chapters per length)
            best = None
            for d, rows in chapters:
                t, k = 0.0, 0
                for uid, _ in rows:
                    t += len(_read_audio(d / f"{uid}.flac")) / SR + (gap_lo + gap_hi) / 2
                    k += 1
                    if t >= target:
                        break
                if t >= target - 1.0 and (best is None or abs(t - target) < best[0]):
                    best = (abs(t - target), d, rows[:k])
            if best is None:
                print(f"no chapter long enough for {target}s")
                continue
            _, d, rows = best
            pieces, utts, t, since_pause = [], [], 0.0, 0.0
            for uid, text in rows:
                a = _read_audio(d / f"{uid}.flac")
                if pieces:
                    gap = rng.uniform(gap_lo, gap_hi)
                    if variant == "natural" and since_pause >= 20.0:
                        gap, since_pause = 1.6, 0.0
                    pieces.append(np.zeros(int(gap * SR), np.float32))
                    t += gap
                utts.append({"start": round(t, 3), "end": round(t + len(a) / SR, 3), "text": text.strip().lower()})
                pieces.append(a)
                t += len(a) / SR
                since_pause += len(a) / SR
            audio = np.concatenate(pieces + [np.zeros(int(0.4 * SR), np.float32)])
            name = f"ls_{variant}_{int(round(target)):03d}s"
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
            with wave.open(str(out / f"{name}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm.tobytes())
            meta = {"source": f"LibriSpeech test-clean {d.parent.name}/{d.name}", "duration_s": len(audio) / SR,
                    "utterances": utts}
            (out / f"{name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            print(f"{name}: {len(audio) / SR:.1f}s, {len(utts)} utterances, "
                  f"{sum(len(u['text'].split()) for u in utts)} words ({meta['source']})")


def load_clip(wav: Path) -> tuple[np.ndarray, dict]:
    with wave.open(str(wav), "rb") as w:
        assert w.getframerate() == SR
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return audio, json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- coverage
def ref_words(meta: dict) -> list[tuple[str, float]]:
    """(word, approximate time) for every reference word, time interpolated inside its utterance."""
    from localflow import textproc
    out = []
    for u in meta["utterances"]:
        ws = textproc.norm_words(u["text"])
        for i, wd in enumerate(ws):
            out.append((wd, u["start"] + (u["end"] - u["start"]) * (i + 0.5) / max(1, len(ws))))
    return out


def coverage(meta: dict, hyp: str) -> tuple[float, float, float]:
    """(first half, second half, whole) share of reference words matched in ``hyp``."""
    from localflow import textproc
    ref = ref_words(meta)
    h = textproc.norm_words(hyp)
    sm = difflib.SequenceMatcher(None, [w for w, _ in ref], h, autojunk=False)
    hit = np.zeros(len(ref), bool)
    for blk in sm.get_matching_blocks():
        hit[blk.a:blk.a + blk.size] = True
    mid = meta["duration_s"] / 2
    first = np.array([t < mid for _, t in ref])
    f = hit[first].mean() if first.any() else 1.0
    s = hit[~first].mean() if (~first).any() else 1.0
    return float(f), float(s), float(hit.mean()) if len(hit) else 1.0


# ----------------------------------------------------------------------------- run
def feed_real_time(sess, audio: np.ndarray, speed: float) -> None:
    chunk = 320
    t0 = time.perf_counter()
    for k in range(0, len(audio), chunk):
        due = t0 + (k / SR) / speed
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        sess.feed(audio[k:k + chunk])


def run(a) -> None:
    import logging
    logging.basicConfig(level=logging.WARNING, format="    %(name)s: %(message)s")
    if a.verbose:
        logging.getLogger("localflow").setLevel(logging.INFO)
    from localflow import styles
    from localflow.cleanup import Cleaner
    from localflow.config import Config
    from localflow.pipeline import Pipeline
    from localflow.streaming import StreamSession
    from localflow.stt import Transcriber

    cfg = Config(path=Path(tempfile.mkdtemp()) / "cfg.json")
    cfg.set("cleanup.enabled", False, save=False)
    cfg.set("history.enabled", False, save=False)
    if a.words:
        cfg.set("dictionary.words", list(a.words), save=False)     # sent to Whisper as hotwords
    stt = Transcriber(cfg)
    extra = {"cpu_threads": a.cpu_threads} if a.device == "cpu" else {}
    stt.load(strict=True, device=a.device, compute=a.compute, name=a.model, **extra)
    cleaner = Cleaner(cfg)
    pipe = Pipeline(cfg, stt, cleaner, None, lambda *x, **k: {})
    ctx = styles.StyleContext(style="neutral", app="coverage")

    clips = sorted(Path(a.clips).glob("*.wav"))
    if a.only:
        clips = [c for c in clips if any(c.stem.endswith(f"{int(s):03d}s") for s in a.only)]
    if a.variant:
        clips = [c for c in clips if f"_{a.variant}_" in c.stem]
    rows = []
    for wav in clips:
        audio, meta = load_clip(wav)
        for mode in a.modes:
            cfg.set("streaming.enabled", mode == "stream", save=False)
            t_rel = None
            if mode == "stream":
                sess = StreamSession(cfg, stt, cleaner, ctx, SR)
                sess.start()
                feed_real_time(sess, audio, a.speed)
                t_rel = time.perf_counter()
                r = pipe.process(audio, t_release=t_rel, insert=False, style_ctx=ctx, session=sess)
            else:
                t_rel = time.perf_counter()
                r = pipe.process(audio, t_release=t_rel, insert=False, style_ctx=ctx)
            f, s, w = coverage(meta, r.get("text") or "")
            row = dict(clip=wav.stem, dur=round(len(audio) / SR, 1), mode=mode, model=stt.model_name,
                       device=stt.device, first=round(f, 3), second=round(s, 3), whole=round(w, 3),
                       segments=r.get("segments"), streamed=r.get("streamed"), status=r["status"],
                       reason=r.get("reason", ""), total_ms=r.get("total_ms"),
                       ref_words=len(ref_words(meta)), out_words=len((r.get("text") or "").split()))
            if a.show_text:
                row["text"] = r.get("text", "")
            rows.append(row)
            print(f"{wav.stem:20s} {row['dur']:5.1f}s {mode:6s} {stt.model_name}/{stt.device}: "
                  f"first {f:.0%} second {s:.0%} whole {w:.0%} | segs {row['segments']} streamed={row['streamed']} "
                  f"| {row['out_words']}/{row['ref_words']} words | {r['status']} {row['reason']}", flush=True)
            if a.show_text:
                print("      " + (r.get("text") or ""), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--librispeech", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--lengths", type=float, nargs="*", default=[20, 32, 38, 45, 60, 90])
    r = sub.add_parser("run")
    r.add_argument("--clips", required=True)
    r.add_argument("--model", default="large-v3-turbo")
    r.add_argument("--device", default="cuda")
    r.add_argument("--compute", default="float16")
    r.add_argument("--cpu-threads", type=int, default=8)
    r.add_argument("--modes", nargs="*", default=["single", "stream"])
    r.add_argument("--speed", type=float, default=1.0, help="streaming feed speed (1.0 = real time)")
    r.add_argument("--only", type=float, nargs="*", help="clip lengths to run (e.g. 32 38)")
    r.add_argument("--variant", choices=["natural", "dense"])
    r.add_argument("--words", nargs="*", help="dictionary words (Whisper hotwords)")
    r.add_argument("--json", default="")
    r.add_argument("--show-text", action="store_true")
    r.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make":
        make_clips(Path(a.librispeech), Path(a.out), a.lengths)
    else:
        run(a)


if __name__ == "__main__":
    main()
