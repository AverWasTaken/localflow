"""Measure mis-heard phrase repair in the cleanup step (tests/fixtures/mishear_eval.json).

The speech model sometimes swaps in a similar-sounding phrase that makes no sense ("some rude despair for the OS" for
"some room to spare for the OS"). This script asks the running cleanup model to clean every fixture case with the
app's own request building (Cleaner.cleanup_request) and post-processing (Cleaner.clean(): guard, keep_words, style
pass), once per prompt variant, and scores:
  - mishear cases: fixed = the intended phrase is in the output and the mis-heard one is gone
  - control cases: wrongly changed = an intended unusual phrase (name, slang, jargon, quote, pun...) is gone
  - app regression: the built-in few-shot pairs and per-style examples (exact match after whitespace) and the
    predicates of tests/test_cleanup.py
  - prompt tokens and server time per request

It never starts or stops a llama-server: it only sends requests, one at a time, to the server at --url.

    python scripts/eval_mishear.py run --url http://127.0.0.1:8765 --variants base a b c --out runs.jsonl
    python scripts/eval_mishear.py score runs.jsonl
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from localflow import cleanup as C, styles, textproc  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "mishear_eval.json"
MODEL = "models/LFM3-1.7B-LocalFlow-r1e3-Q8_0.gguf"     # only the file name matters (compact prompt + stops)

# ----------------------------------------------------------------------------- prompt variants
RULE_A = ("9. If a phrase doesn't make sense in context, it probably isn't what the speaker said: write the "
          "similar-sounding words they most likely said.")
RULE_B = ("9. Speech recognition sometimes hears a phrase as similar-sounding words that make no sense where they "
          "stand. Replace such a phrase only when it is clearly nonsense in its sentence and one similar-sounding "
          "phrase obviously fits there (\"wreck a nice beach\" in a sentence about voice typing -> \"recognize "
          "speech\"). Otherwise keep the speaker's words exactly: names, slang, jargon, product and code names, "
          "quotes, jokes, puns and deliberately odd phrases stay as they are.")
SHOTS = [
    ("I have to leave early today for a parent teacher conference at my son's cool.",
     "I have to leave early today for a parent teacher conference at my son's school."),
    ("let's back up the database before the upgrade in case we need to role back",
     "Let's back up the database before the upgrade in case we need to roll back."),
    ("our new intern Jim Shoe plays bass in a band called spare parts",
     "Our new intern Jim Shoe plays bass in a band called Spare Parts."),
]
HEADER_RULE = ("[mishearing: if a phrase is clearly nonsense in its sentence and one similar-sounding phrase obviously "
               "fits, write that phrase; otherwise keep every word, including names, slang, jargon and odd phrases]")

# rule: appended to SYSTEM_PROMPT; shots: user/assistant pairs after the system message; header: a line put before
# the transcript; styles: only these styles get the change (None = all)
VARIANTS: dict[str, dict] = {
    "base": {},
    "a": {"rule": RULE_A},
    "b": {"rule": RULE_B},
    "c": {"rule": RULE_B, "shots": SHOTS},
    "d": {"header": HEADER_RULE, "styles": {"professional", "email"}},
}


def apply_variant(name: str):
    """Patch localflow.cleanup for variant ``name``; returns a function that undoes it."""
    v = VARIANTS[name]
    orig_prompt, orig_build = C.SYSTEM_PROMPT, C.build_messages
    rule, shots, header, only = v.get("rule"), v.get("shots") or [], v.get("header"), v.get("styles")
    if rule and not only:
        C.SYSTEM_PROMPT = orig_prompt + "\n" + rule

    def build(raw, sd, vocab, context="", mode="full", corrections=None):
        msgs = orig_build(raw, sd, vocab, context, mode, corrections=corrections)
        if only is not None and sd.get("name") not in only:
            return msgs
        if rule and only:
            msgs[0] = {"role": "system", "content": orig_prompt + "\n" + rule}
        if shots:
            extra = []
            for u, a in shots:
                extra += [{"role": "user", "content": C.wrap(u, "")}, {"role": "assistant", "content": a}]
            msgs[1:1] = extra
        if header:
            last = msgs[-1]["content"]
            msgs[-1] = {"role": "user", "content": header + "\n" + last}
        return msgs

    C.build_messages = build

    def undo():
        C.SYSTEM_PROMPT, C.build_messages = orig_prompt, orig_build
    return undo


# ----------------------------------------------------------------------------- replay
def replay_final(cl, cfg, raw: str, style: str, llm: str) -> str:
    """What Cleaner.clean() returns for model output ``llm`` (guard, keep_words, style pass, regex fallback)."""
    sd = styles.get_style(cfg, style)
    abbr = cfg.get("abbreviations", styles.DEFAULT_ABBREVIATIONS)
    if llm and not cl._sane(raw, llm, sd):
        out, why = cl._keep_words(raw, llm, sd, [])
        if not why:
            return textproc.apply_style(out, sd, abbr, [])
    return textproc.regex_clean(raw, sd, abbr, [], post=True)


# ----------------------------------------------------------------------------- scoring helpers
def toks(s: str) -> list[str]:
    s = (s or "").lower().replace("’", "'").replace("'", "")
    return re.sub(r"[^a-z0-9]+", " ", s).split()


def has(text: str, phrase: str) -> bool:
    """``phrase`` occurs in ``text`` as whole words (case, punctuation and apostrophes ignored), or written as one
    word / split differently ("next js" ~ "nextjs", "skull and crossbones" ~ "skull and cross bones")."""
    t, p = toks(text), toks(phrase)
    if not p:
        return True
    n = len(p)
    if any(t[i:i + n] == p for i in range(len(t) - n + 1)):
        return True
    joined = "".join(p)
    for i in range(len(t)):
        acc = ""
        for j in range(i, min(len(t), i + 6)):
            acc += t[j]
            if acc == joined:
                return True
            if len(acc) >= len(joined):
                break
    return False


def mishear_fixed(text: str, case: dict) -> bool:
    return any(has(text, r) for r in case["right"]) and not has(text, case["wrong"])


def control_changed(text: str, case: dict) -> list[str]:
    return [k for k in case["keep"] if not has(text, k)]


def ws(s: str) -> str:
    return " ".join((s or "").split())


# ----------------------------------------------------------------------------- items
def load_items(sets: list[str]) -> list[dict]:
    items: list[dict] = []
    if "fixture" in sets:
        for c in json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]:
            items.append({"set": c["kind"], **c})
    if "app" in sets:
        for i, (u, a) in enumerate(C.FEWSHOT):
            items.append({"set": "app", "id": f"fewshot{i:02d}", "style": "neutral", "raw": u, "expect": a})
        for st, exs in styles.DEFAULT_EXAMPLES.items():
            for i, (u, a) in enumerate(exs):
                items.append({"set": "app", "id": f"{st}{i:02d}", "style": st, "raw": u, "expect": a})
        sys.path.insert(0, str(ROOT / "tests"))
        import test_cleanup as T  # noqa: E402
        for i, (raw, st, _ok, desc) in enumerate(T.CASES):
            items.append({"set": "app", "id": f"tc{i:02d}", "style": st, "raw": raw, "desc": desc})
    return items


def app_check(item: dict, final: str) -> bool:
    if "expect" in item:
        return ws(final) == ws(item["expect"])
    sys.path.insert(0, str(ROOT / "tests"))
    import test_cleanup as T  # noqa: E402
    return bool(T.CASES[int(item["id"][2:])][2](final))


# ----------------------------------------------------------------------------- run
def make_cleaner(url: str, sound_alike: bool = False):
    from localflow.config import Config
    m = re.match(r"https?://127\.0\.0\.1:(\d+)/?$", url)
    if not m:
        raise SystemExit("--url must be http://127.0.0.1:<port>")
    cfg = Config(path=Path(tempfile.mkdtemp()) / "cfg.json")
    cfg.set("cleanup.model_path", MODEL, save=False)
    cfg.set("cleanup.port", int(m.group(1)), save=False)
    # keep_words as released before the sound-alike rule unless asked (score --soundalike replays with it on)
    cfg.set("cleanup.keep_words_sound_alike", bool(sound_alike), save=False)
    cl = C.Cleaner(cfg)

    def no_start(*_a, **_k):
        raise RuntimeError("eval_mishear never starts a llama-server")
    cl.server.start = no_start
    cl._recover = lambda _proc: None
    cl.server.ready = True
    assert cl._prompt_mode() == "compact" and cl.reasoning_budget() == 0
    last: dict = {}
    post = cl.http.post

    def capture(*a, **k):
        r = post(*a, **k)
        try:
            last["json"] = r.json()
        except ValueError:
            last["json"] = {}
        return r
    cl.http.post = capture
    return cl, cfg, last


def run(a) -> int:
    cl, cfg, last = make_cleaner(a.url, sound_alike=a.soundalike)
    items = load_items(a.sets)
    if a.only:
        items = [it for it in items if it["id"] in set(a.only)]
    abbr = cfg.get("abbreviations", styles.DEFAULT_ABBREVIATIONS)
    with open(a.out, "a", encoding="utf-8") as f:
        for name in a.variants:
            undo = apply_variant(name)
            try:
                for n, it in enumerate(items, 1):
                    sd = styles.get_style(cfg, it["style"])
                    last.clear()
                    t0 = time.perf_counter()
                    final, info = cl.clean(it["raw"], it["style"], [])
                    wall = (time.perf_counter() - t0) * 1000
                    j = last.get("json") or {}
                    msg = ((j.get("choices") or [{}])[0].get("message") or {})
                    llm = C.strip_think(msg.get("content") or "").strip()
                    why = cl._sane(it["raw"], llm, sd) if llm else "no llm output"
                    # what the user would get with keep_words off (guard still on)
                    nokw = (textproc.apply_style(llm, sd, abbr, []) if not why
                            else textproc.regex_clean(it["raw"], sd, abbr, [], post=True))
                    usage, tim = j.get("usage") or {}, j.get("timings") or {}
                    rec = {"variant": name, "set": it["set"], "id": it["id"], "style": it["style"], "llm": llm,
                           "final": final, "final_nokw": nokw, "llm_used": info.get("llm"), "reason": info.get("reason"),
                           "prompt_tokens": usage.get("prompt_tokens"), "cache_n": tim.get("cache_n"),
                           "prompt_ms": tim.get("prompt_ms"), "predicted_ms": tim.get("predicted_ms"),
                           "wall_ms": round(wall)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    if n % 25 == 0 or n == len(items):
                        print(f"{name}: {n}/{len(items)}", flush=True)
                    time.sleep(a.sleep)
            finally:
                undo()
    return 0


# ----------------------------------------------------------------------------- score
def score(a) -> int:
    rows = [json.loads(l) for l in open(a.runs, encoding="utf-8") if l.strip()]
    cases = {c["id"]: c for c in json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]}
    app_items = {it["id"]: it for it in load_items(["app"])} if any(r["set"] == "app" for r in rows) else {}
    by: dict = {}
    for r in rows:
        by.setdefault(r["variant"], {})[(r["set"], r["id"])] = r     # a later row (re-run) wins
    if a.soundalike:
        # same model outputs, keep_words with sound-alike swaps allowed (variant name + "+sa")
        cl, cfg, _last = make_cleaner("http://127.0.0.1:1", sound_alike=True)
        raws = {(c["kind"], c["id"]): c for c in cases.values()}
        raws.update({("app", k): v for k, v in app_items.items()})
        for v in list(by):
            by[v + "+sa"] = {k: dict(r, final=replay_final(cl, cfg, raws[k]["raw"], r["style"], r["llm"]))
                             for k, r in by[v].items()}
    names = [v for v in VARIANTS if v in by] + [v for v in by if v not in VARIANTS]
    print("| variant | mis-hearings fixed (final) | fixed by the model before keep_words | fixed with keep_words off "
          "| controls wrongly changed (final) | controls changed by the model | app regression pass "
          "| guard/fallback | avg prompt tokens | avg server ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    detail = {}
    for v in names:
        rs = by[v]
        mh = [r for (s, _), r in rs.items() if s == "mishear"]
        ct = [r for (s, _), r in rs.items() if s == "control"]
        ap = [r for (s, _), r in rs.items() if s == "app"]
        fx = [r["id"] for r in mh if mishear_fixed(r["final"], cases[r["id"]])]
        fx_llm = [r["id"] for r in mh if mishear_fixed(r["llm"], cases[r["id"]])]
        fx_nokw = [r["id"] for r in mh if mishear_fixed(r["final_nokw"], cases[r["id"]])]
        ch = [r["id"] for r in ct if control_changed(r["final"], cases[r["id"]])]
        ch_llm = [r["id"] for r in ct if control_changed(r["llm"], cases[r["id"]])]
        ap_ok = [r["id"] for r in ap if app_check(app_items[r["id"]], r["final"])]
        fb = sum(1 for r in rs.values() if not r["llm_used"])
        pt = [r["prompt_tokens"] for r in rs.values() if r.get("prompt_tokens")]
        ms = [(r.get("prompt_ms") or 0) + (r.get("predicted_ms") or 0) for r in rs.values() if r.get("prompt_tokens")]
        detail[v] = {"fixed": fx, "fixed_llm": fx_llm, "fixed_nokw": fx_nokw, "changed": ch, "changed_llm": ch_llm,
                     "app_ok": ap_ok}
        print(f"| {v} | {len(fx)}/{len(mh)} | {len(fx_llm)}/{len(mh)} | {len(fx_nokw)}/{len(mh)} | {len(ch)}/{len(ct)} "
              f"| {len(ch_llm)}/{len(ct)} | {len(ap_ok)}/{len(ap)} | {fb}/{len(rs)} "
              f"| {sum(pt) / max(1, len(pt)):.0f} | {sum(ms) / max(1, len(ms)):.0f} |")
    print()
    owner = [cid for cid, c in cases.items() if c.get("area") == "owner"]
    for v in names:
        for cid in owner:
            r = by[v].get(("mishear", cid))
            if r:
                print(f"owner example, {v}: model {r['llm']!r}\n    final {r['final']!r} ({r['reason'] or 'llm'})")
    if a.details:
        print()
        for v in names:
            d = detail[v]
            print(f"## {v}")
            print("fixed by model:", " ".join(sorted(d["fixed_llm"])))
            print("fixed final:", " ".join(sorted(d["fixed"])))
            for cid in sorted(set(d["changed"]) | set(d["changed_llm"])):
                r = by[v][("control", cid)]
                print(f"  CHANGED {cid}: lost {control_changed(r['llm'], cases[cid])} | model {r['llm']!r} | final "
                      f"{r['final']!r}")
            if "base" in detail and v != "base":
                lost = set(detail["base"]["app_ok"]) - set(d["app_ok"])
                won = set(d["app_ok"]) - set(detail["base"]["app_ok"])
                print("  app regression vs base: newly failing", sorted(lost), "newly passing", sorted(won))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8765")
    r.add_argument("--variants", nargs="+", default=["base"], choices=sorted(VARIANTS))
    r.add_argument("--sets", nargs="+", default=["fixture", "app"], choices=["fixture", "app"])
    r.add_argument("--only", nargs="+", help="only these item ids")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--sleep", type=float, default=0.1, help="pause between requests (s)")
    r.add_argument("--soundalike", action="store_true", help="record finals with cleanup.keep_words_sound_alike on")
    s = sub.add_parser("score")
    s.add_argument("runs", type=Path)
    s.add_argument("--details", action="store_true")
    s.add_argument("--soundalike", action="store_true",
                   help="also score each variant with cleanup.keep_words_sound_alike on (same model outputs)")
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    raise SystemExit(main())
