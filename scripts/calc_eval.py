"""Measure the calculator with the real local model: which of the questions in tests/calc_questions.py reach it,
and how many come back with the right number.

It talks to an llama-server that is ALREADY running (LocalFlow's own, on cleanup.port); it never starts, stops or
reconfigures one, and it reads the config from a temporary copy so the real file is never written. Questions go
the way app._run_command sends them with web search off and nothing selected: a question (or, on a version that
has it, pycalc.calc_question) to the answer card, anything else to the typed-command path.

   .venv\\Scripts\\python.exe scripts\\calc_eval.py [--config %APPDATA%\\LocalFlow\\config.json] [--port 8765]
                                                  [--json out.json] [--only calc|not|live]

Works on older versions too (no calc_question / on_status), so the same script measures before and after.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from localflow import ask, cleanup, pycalc  # noqa: E402
from localflow.config import Config  # noqa: E402
from tests import calc_questions as cq  # noqa: E402
try:
    from tests import unit_questions as uq  # noqa: E402
except ImportError:
    uq = None

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def correct(answer: str, spec) -> bool:
    exp = cq.expected(spec)
    low = (answer or "").lower()
    nums = []
    for m in _NUM_RE.findall((answer or "").replace("$", "")):
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            pass
    for e in exp:
        if isinstance(e, str):
            if e.lower() in low:
                return True
        elif any(abs(n - e) <= max(0.011, abs(e) * 0.005) for n in nums):
            return True
    return False


def make_cleaner(config_path: Path, port: int | None) -> cleanup.Cleaner:
    tmp = Path(tempfile.mkdtemp(prefix="lf-calc-eval-")) / "config.json"
    if config_path.is_file():
        shutil.copyfile(config_path, tmp)
    cfg = Config(path=tmp)
    if port:
        cfg.set("cleanup.port", port, save=False)
    c = cleanup.Cleaner(cfg)
    c.server.ready = True       # use the server that is already running; never start one
    c.server.proc = None
    return c


def ask_one(c: cleanup.Cleaner, text: str) -> dict:
    statuses: list[str] = []
    calc_q = getattr(pycalc, "calc_question", None)
    units = getattr(pycalc, "units", None)
    conv = units.convert(text) if units else None
    bare = getattr(pycalc, "bare_conversion", None)
    card = ask.is_question(text) or bool(calc_q and calc_q(text)) or bool(conv and not conv.typed) or \
        bool(bare and bare(text)) or bool(units and units.talk(text) == units.WHOLE)
    kw = {}
    t0 = time.perf_counter()
    if card:
        q = ask.question_text(text)
        quick = ask.quick_answer(q, datetime.now())
        if quick:
            return {"route": "quick", "answer": quick, "info": {}, "statuses": [], "ms": 0}
        if "on_status" in inspect.signature(c.answer).parameters:
            kw["on_status"] = statuses.append
        ans, info = c.answer(q, "", "calc-eval", **kw)
        route = "card"
    else:
        if units and not conv and units.talk(text) == units.HALF:
            return {"route": "again", "answer": "", "info": {}, "statuses": [], "ms": 0}
        if conv:
            return {"route": "exact", "answer": conv.answer, "info": {}, "statuses": [], "ms": 0}
        if "on_status" in inspect.signature(c.command).parameters:
            kw["on_status"] = statuses.append
        ans, info = c.command(text, "", "calc-eval", **kw)
        route = "typed"
    info = {k: v for k, v in info.items() if k != "code"}
    return {"route": route, "answer": ans, "info": info, "statuses": statuses,
            "ms": int((time.perf_counter() - t0) * 1000)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.environ.get("APPDATA", ""), "LocalFlow", "config.json"))
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--only", choices=("calc", "fresh", "units", "not", "live"), default="")
    a = ap.parse_args()
    c = make_cleaner(Path(a.config), a.port or None)
    print(f"server {c.server.base_url}  version {getattr(sys.modules['localflow'], '__version__', '?')}  "
          f"python {'yes' if pycalc.available() else 'NO'}")
    sets = [("calc", [(q, e) for q, e in cq.CALC]), ("fresh", list(getattr(cq, "CALC_FRESH", []))),
            ("units", list(uq.UNITS) if uq else []), ("not", [(q, None) for q in cq.NOT_CALC]),
            ("live", [(q, None) for q in cq.LIVE])]
    rows = []
    for kind, items in sets:
        if a.only and kind != a.only:
            continue
        for q, spec in items:
            r = ask_one(c, q)
            info = r["info"]
            r.update(kind=kind, question=q)
            r["computed"] = r["route"] in ("quick", "exact") or bool(info.get("python"))
            r["correct"] = correct(r["answer"], spec) if spec is not None else None
            rows.append(r)
            mark = "ok " if r["correct"] else ("-- " if r["correct"] is None else "BAD")
            print(f"{mark} {kind:4} {r['route']:5} {'calc' if r['computed'] else '    '} "
                  f"{info.get('calc', ''):8} {r['ms']:5d} ms  {q[:60]!r:64} -> {(r['answer'] or info.get('reason', ''))[:70]!r}")
    for kind in ("calc", "fresh", "units"):
        calc = [r for r in rows if r["kind"] == kind]
        if not calc:
            continue
        print(f"\n{kind} questions: {len(calc)}  computed (script or exact): {sum(r['computed'] for r in calc)}  "
              f"correct: {sum(bool(r['correct']) for r in calc)}  "
              f"correct and computed: {sum(bool(r['correct']) and r['computed'] for r in calc)}")
        print(f"  failed (error shown): {sum(1 for r in calc if r['info'].get('calc') == 'failed' or not r['answer'])}"
              f"  declined (model answered): {sum(1 for r in calc if r['info'].get('calc') == 'declined')}"
              f"  running status shown: {sum(1 for r in calc if getattr(pycalc, 'STATUS_RUNNING', '?') in r['statuses'])}")
    dec = [r["ms"] for r in rows if r["info"].get("calc") == "declined"]
    if dec:
        print(f"declined: {len(dec)}, whole answer took {min(dec)}-{max(dec)} ms")
    other = [r for r in rows if r["kind"] in ("not", "live")]
    if other:
        print(f"not-calc + live: {len(other)}  computed by the calculator: {sum(r['computed'] for r in other)}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
