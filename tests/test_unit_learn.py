"""Offline tests for learning from the user's edits (learn.py): word tokens, finding the pasted text, which edits
count as a mishearing fix, the stable-read rule, one watch driven by a fake text reader and clock, the learner thread,
the config store (Config.mutate), and how learned fixes reach the cleanup prompt, keep_words and Whisper.
No Windows, no UIA, no GPU.

   .venv\\Scripts\\python.exe -m unittest tests.test_unit_learn
"""
import json
import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from localflow import cleanup, learn, styles
from localflow import config as config_mod
from localflow.config import Config
from localflow.learn import EditLearner, Watch, extract_corrections, locate, tokens, window_tokens


def cfg_tmp() -> Config:
    return Config(path=Path(tempfile.mkdtemp()) / "c.json")


def learned(before_text: str, pasted: str, after_text: str):
    """Pairs learned when ``pasted`` (inside before_text) turns into after_text."""
    base = tokens(before_text)
    span = locate(base, len(base), pasted)
    assert span is not None, "pasted text not found"
    return extract_corrections(base, span, tokens(after_text))


class Tokens(unittest.TestCase):
    def test_normalize(self):
        toks = tokens("Hi Jon,​ how’s\r\nit going?")
        self.assertEqual([t.key for t in toks], ["Hi", "Jon", "how's", "it", "going"])
        self.assertEqual([t.start for t in toks], [True, False, False, True, False])

    def test_sentence_start_and_punctuation(self):
        toks = tokens("ok. so - the end! Next", at_start=False)
        self.assertEqual([t.key for t in toks], ["ok", "so", "the", "end", "Next"])
        self.assertEqual([t.start for t in toks], [False, True, False, False, True])

    def test_window_edges(self):
        # the read stopped inside "Kubernetes" (before) and inside "tomorrow" (after): both cut words are dropped
        toks, n = window_tokens("ernetes is up and Jon", " said tomor", 21, 11)
        self.assertEqual([t.key for t in toks], ["is", "up", "and", "Jon", "said"])
        self.assertEqual(n, 4)
        self.assertFalse(toks[0].start)
        toks, n = window_tokens("Jon said", "", 100, 100)
        self.assertTrue(toks[0].start)          # whole box read: the first word starts a sentence
        self.assertEqual(n, 2)

    def test_locate(self):
        toks = tokens("Jon said hi. Later Jon said hi again")
        self.assertEqual(locate(toks, len(toks), "Jon said hi"), (4, 7))       # nearest the caret (end)
        self.assertEqual(locate(toks, 3, "jon said hi."), (0, 3))               # case / punctuation ignored
        self.assertIsNone(locate(toks, 3, "John said"))
        self.assertIsNone(locate(toks, 3, "  "))


class Corrections(unittest.TestCase):
    def test_misheard_name(self):
        pairs, skipped = learned("Dear team, Jon will join the call today.", "Jon will join the call today.",
                                 "Dear team, John will join the call today.")
        self.assertEqual(pairs, [("Jon", "John")])
        self.assertFalse(skipped)

    def test_sound_alike_phrase(self):
        self.assertEqual(learned("we use pie torch for the model training", "we use pie torch for the model training",
                                 "we use PyTorch for the model training")[0], [("pie torch", "PyTorch")])

    def test_case_only(self):
        self.assertEqual(learned("I bought an iphone yesterday", "I bought an iphone yesterday",
                                 "I bought an iPhone yesterday")[0], [("iphone", "iPhone")])
        # a first capital at a sentence start is not a preference
        pairs, skipped = learned("ok. Apple pie is good", "Apple pie is good", "ok. apple pie is good")
        self.assertEqual(pairs, [])
        self.assertEqual(skipped["sentence start"], 1)
        # but a change past the first letter is
        self.assertEqual(learned("Iphone sales are up", "Iphone sales are up", "iPhone sales are up")[0],
                         [("Iphone", "iPhone")])

    def test_content_edits_not_learned(self):
        cases = [
            ("meet at 3 pm today please", "meet at 4 pm today please", "digits"),
            ("their car is red and fast", "there car is red and fast", "grammar"),
            ("send the file to me now", "send the files to me now", "grammar"),
            ("I saw them at the shop", "I saw then at the shop", "common word"),
            ("send it to Jon today please", "send it to Jonathan today please", "contains"),
            ("my cat is very sleepy today", "my dog is very sleepy today", "not similar"),
            ("please talk to jon soon", "please talk to j<o>n soon", "symbols"),
            ("please email me the notes", "please e-mail me the notes", "punctuation"),
        ]
        for before, after, why in cases:
            pairs, skipped = learned(before, before, after)
            self.assertEqual(pairs, [], (before, after))
            self.assertEqual(skipped[why], 1, (before, after, dict(skipped)))

    def test_punctuation_only_is_no_edit(self):
        self.assertEqual(learned("Hello Jon how are you", "Hello Jon how are you", "Hello, Jon, how are you?"),
                         ([], {}))
        # a new sentence start: its capital is not learned
        self.assertEqual(learned("Hello Jon how are you", "Hello Jon how are you", "Hello, Jon! How are you?"),
                         ([], {"sentence start": 1}))
        self.assertEqual(learned("we met at the cafe today", "we met at the cafe today",
                                 "we met at the café; today")[0], [("cafe", "café")])

    def test_rewrite_not_learned(self):
        pairs, skipped = learned("Jon said the meeting moved to Friday", "Jon said the meeting moved to Friday",
                                 "John told us the meeting is on Friday")
        self.assertEqual(pairs, [])
        self.assertEqual(skipped["rewrite"], 1)
        # deleting the dictation (undo, a sent message that clears the box)
        self.assertEqual(learned("Jon said hello there", "Jon said hello there", ""), ([], {"rewrite": 1}))

    def test_many_fixes_not_learned(self):
        text = "aa bb cc dd ee ff gg hh ii jj kk ll mm nn oo"
        after = "ab bb cd dd ef ff gh hh ij jj kk ll mm nn oo"
        self.assertEqual(learned(text, text, after)[1]["rewrite"], 1)

    def test_edits_outside_dictation_ignored(self):
        before = "Jon wrote this earlier. Kubernetes is down again today"
        pairs, _ = learned(before, "Kubernetes is down again today",
                           "John wrote this earlier. Kubernetes is down again today and more typed after")
        self.assertEqual(pairs, [])
        # fix a word, then keep typing after the dictation
        pairs, _ = learned("Notes: Jon is out sick today", "Jon is out sick today",
                           "Notes: John is out sick today. I will cover for him")
        self.assertEqual(pairs, [("Jon", "John")])

    def test_one_letter_more_or_less(self):
        for f, t in (("Sara", "Sarah"), ("Anne", "Ann"), ("Mat", "Matt"), ("post gress", "Postgres")):
            self.assertEqual(learned(f"I met {f} at the office", f"I met {f} at the office",
                                     f"I met {t} at the office")[0], [(f, t)])
        # but not a grammar ending: tense, comparative, negation
        for f, t, why in (("update", "updated", "contains"), ("move", "moved", "contains"),
                          ("late", "later", "contains"), ("released", "release", "contains"),
                          ("won", "won't", "grammar")):
            pairs, skipped = learned(f"we {f} it today ok", f"we {f} it today ok", f"we {t} it today ok")
            self.assertEqual(pairs, [], (f, t))
            self.assertEqual(skipped[why], 1, (f, t, dict(skipped)))

    def test_short_dictation(self):
        self.assertEqual(learned("Hi Jon", "Jon", "Hi John")[0], [("Jon", "John")])


class FakeReader:
    """Stands in for autocomplete.UiaReader: returns the scripted box states in turn (the last one repeats)."""

    def __init__(self, states, el_id=(1, 2), **fld):
        self.states = list(states)
        self.el_id, self.fld = el_id, fld
        self.before_chars = self.after_chars = 0
        self.reads = 0

    def read(self, hwnd):
        st = self.states[min(self.reads, len(self.states) - 1)]
        self.reads += 1
        if st is None:
            return None, "no focus"
        if isinstance(st, Exception):
            raise st
        el_id = self.el_id
        if isinstance(st, tuple) and len(st) == 3:
            st, el_id = st[:2], st[2]
        before, after = st if isinstance(st, tuple) else (st, "")
        f = dict(before=before, after=after, el_id=el_id, password=False, editable=True, multiline=True)
        f.update(self.fld)
        return SimpleNamespace(**f), ""


def run_watch(states, pasted, fg=None, watch_s=20.0, max_read_ms=150, read_ms=lambda i: 0, grace=False, **fld):
    """Drive one Watch with a fake clock (``read_ms(i)``: how long read i takes): returns (watch, reader)."""
    r = FakeReader(states, **fld)
    w = Watch(pasted, 100, "app.exe", 0.0, watch_s, max_read_ms, settle_s=0.3)
    w.grace = grace
    now, i = w.next_t, 0
    while True:
        h = fg(i) if fg else 100
        if not w.step(r, h, now, timer=iter([0.0, read_ms(i) / 1000.0]).__next__):
            break
        now += 1.0
        i += 1
    return w, r


PASTED = "Jon will send the notes today."
BEFORE = "Hi all, " + PASTED
FIXED = "Hi all, John will send the notes today."


class OneWatch(unittest.TestCase):
    def test_learns_after_stable_edit(self):
        w, r = run_watch([BEFORE, BEFORE, FIXED], PASTED)
        self.assertEqual(w.ended, "time up")
        self.assertEqual(w.result()[0], [("Jon", "John")])
        self.assertEqual(r.before_chars, len(PASTED) + learn.WINDOW_PAD)

    def test_mid_typing_never_learned(self):
        half = "Hi all, Joh will send the notes today."
        # "Joh" read once, then the user left the window: no two equal reads after the edit
        w, _ = run_watch([BEFORE, half, FIXED], PASTED, fg=lambda i: 100 if i < 3 else 7)
        self.assertEqual(w.ended, "left the window")
        pairs, skipped = w.result()
        self.assertEqual(pairs, [])
        # "Joh" then "John" twice: John is learned, never "Joh"
        w, _ = run_watch([BEFORE, half, FIXED, FIXED], PASTED, fg=lambda i: 100 if i < 4 else 7)
        self.assertEqual(w.result()[0], [("Jon", "John")])
        # still changing at the end: the newest stable state wins (here: the first fix)
        w, _ = run_watch([BEFORE, FIXED, FIXED, "Hi all, John will send the notes tod"], PASTED,
                         fg=lambda i: 100 if i < 4 else 7)
        self.assertEqual(w.result()[0], [("Jon", "John")])
        w, _ = run_watch([BEFORE, half], PASTED, fg=lambda i: 100 if i < 2 else 7)
        self.assertEqual(w.result(), ([], {"still editing": 1}))

    def test_caret_moves_keep_it_stable(self):
        # the window is caret-relative: the same text read with the caret elsewhere is the same state
        w, _ = run_watch([BEFORE, ("Hi all, John", " will send the notes today."), FIXED], PASTED,
                         fg=lambda i: 100 if i < 3 else 7)
        self.assertEqual(w.result()[0], [("Jon", "John")])

    def test_focus_moved(self):
        w, _ = run_watch([BEFORE, FIXED, (FIXED, "", (9, 9))], PASTED)
        self.assertEqual(w.ended, "focus moved")
        self.assertEqual(w.result()[0], [])         # one read after the fix, then focus moved: not stable

    def test_left_before_baseline(self):
        w, _ = run_watch([BEFORE], PASTED, fg=lambda i: 7)
        self.assertEqual(w.ended, "left the window")
        self.assertEqual(w.reads, 0)

    def test_baseline_problems(self):
        for kw, why in ((dict(password=True), "password"), (dict(editable=False), "read-only"),
                        (dict(multiline=False), "single-line")):
            w, _ = run_watch([BEFORE], PASTED, **kw)
            self.assertEqual(w.ended, why)
            self.assertEqual(w.result(), ([], {}))
        w, _ = run_watch(["something else entirely"], PASTED)
        self.assertEqual(w.ended, "not found")
        w, _ = run_watch([None], PASTED)
        self.assertEqual(w.ended, "no focus")

    def test_slow_read(self):
        w, _ = run_watch([BEFORE, FIXED, FIXED], PASTED, read_ms=lambda i: 400)
        self.assertEqual(w.ended, "slow read")
        self.assertEqual((w.reads, w.result()), (1, ([], {})))
        # a slow read later stops the watch, but a fix already read twice the same way is kept
        w, _ = run_watch([BEFORE, FIXED, FIXED, FIXED], PASTED, read_ms=lambda i: 400 if i == 3 else 20)
        self.assertEqual((w.ended, w.read_ms), ("slow read", 400))
        self.assertEqual(w.result()[0], [("Jon", "John")])
        # a fresh reader's first read may be slow
        w, _ = run_watch([BEFORE, FIXED, FIXED], PASTED, read_ms=lambda i: 400 if i == 0 else 20, grace=True)
        self.assertEqual(w.ended, "time up")
        self.assertEqual(w.result()[0], [("Jon", "John")])

    def test_fix_then_sent_or_cleared(self):
        # chat: fix the word, press Enter: the box empties (or holds the next message); the fix still counts
        for after in ("", "ok next message here"):
            w, _ = run_watch([BEFORE, FIXED, FIXED, after], PASTED)
            self.assertEqual(w.result()[0], [("Jon", "John")], after)
        # sent right away: the fix was read only once, then the dictation was gone
        for states in ([BEFORE, FIXED, ""], [BEFORE, BEFORE, FIXED, "ok next message"]):
            w, _ = run_watch(states, PASTED)
            self.assertEqual(w.result()[0], [("Jon", "John")], states)
        # read once and then changed again (still typing), not sent: nothing
        w, _ = run_watch([BEFORE, "Hi all, Joh will send the notes today.", FIXED], PASTED,
                         fg=lambda i: 100 if i < 3 else 7)
        self.assertEqual(w.result(), ([], {"still editing": 1}))
        # a sent message without a fix, or the fix undone: nothing
        w, _ = run_watch([BEFORE, BEFORE, ""], PASTED)
        self.assertEqual(w.result(), ([], {"rewrite": 1}))
        w, _ = run_watch([BEFORE, FIXED, FIXED, BEFORE], PASTED)
        self.assertEqual(w.result(), ([], {}))

    def test_changed_reads_come_sooner(self):
        r = FakeReader([BEFORE, FIXED, FIXED])
        w = Watch(PASTED, 100, "app.exe", 0.0, 20.0, 150, settle_s=0.0)
        flags = []
        for i in range(3):
            w.step(r, 100, float(i), timer=iter([0.0, 0.0]).__next__)
            flags.append(w.changed)
        self.assertEqual(flags, [False, True, False])

    def test_no_edit(self):
        w, _ = run_watch([BEFORE], PASTED)
        self.assertEqual(w.result(), ([], {}))
        self.assertEqual(w.reads, 21)               # baseline + one read a second for 20 s


class Store(unittest.TestCase):
    NOW = "2026-11-30T10:00:00"

    def test_merge(self):
        e = learn.merge([], [("Jon", "John")], self.NOW)
        self.assertEqual(e, [{"from": "Jon", "to": "John", "count": 1, "last": self.NOW}])
        e = learn.merge(e, [("Jon", "John"), ("teh", "Teh")], "2026-11-30T11:00:00")
        self.assertEqual([(x["from"], x["count"]) for x in e], [("Jon", 2), ("teh", 1)])
        e = learn.merge(e, [("Jon", "Joan")], "2026-11-30T12:00:00")       # a new fix for a known word
        self.assertEqual(e[0]["to"] if e[0]["from"] == "Jon" else e[1]["to"], "Joan")
        self.assertEqual(next(x for x in e if x["from"] == "Jon")["count"], 1)
        e = learn.merge(e, [("Joan", "Jon")], "2026-11-30T13:00:00")       # undone: forgotten
        self.assertEqual([x["from"] for x in e], ["teh"])

    def test_rank_and_cap(self):
        e = [{"from": f"w{i}", "to": f"W{i}x", "count": i % 3 + 1, "last": f"2026-11-{10 + i}"} for i in range(10)]
        e.append({"from": "bad"})                                           # hand-edited junk is dropped
        e.append("junk")
        out = learn.merge(e, [], self.NOW, cap=4)
        self.assertEqual([x["from"] for x in out], ["w8", "w5", "w2", "w7"])

    def test_store_through_config(self):
        cfg = cfg_tmp()
        seen = []
        cfg.on_change(lambda old, new: seen.append(new["learning"]["corrections"]))
        learn.store(cfg, [("Jon", "John")], self.NOW)
        self.assertEqual(len(seen), 1)
        on_disk = json.loads(cfg.path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["learning"]["corrections"][0]["to"], "John")
        # Settings saving the switch keeps the list (deep merge; lists are only written by learn.py)
        cfg.update({"learning": {"enabled": False}})
        self.assertEqual(len(cfg.get("learning.corrections")), 1)
        self.assertEqual(learn.prompt_pairs(cfg), [])                       # off: not used either
        cfg.update({"learning": {"enabled": True}})
        self.assertEqual(learn.prompt_pairs(cfg), [("Jon", "John")])
        learn.store(cfg, [("Kubernets", "Kubernetes")], self.NOW)
        learn.remove(cfg, [("Jon", "John")])
        self.assertEqual([e["from"] for e in learn.stored(cfg)], ["Kubernets"])
        learn.clear(cfg)
        self.assertEqual(learn.stored(cfg), [])

    def test_prompt_pairs_and_words(self):
        cfg = cfg_tmp()
        cfg.set("learning.corrections", [
            {"from": "Jon", "to": "John", "count": 3, "last": "b"},
            {"from": "jon", "to": "John", "count": 1, "last": "a"},
            {"from": "pie torch", "to": "PyTorch", "count": 2, "last": "c"}], save=False)
        self.assertEqual(learn.prompt_pairs(cfg), [("Jon", "John"), ("pie torch", "PyTorch"), ("jon", "John")])
        self.assertEqual(learn.learned_words(cfg), ["John", "PyTorch"])
        self.assertEqual(learn.hotwords(cfg, ["pytorch", "Alex"]), ["pytorch", "Alex", "John"])
        cfg.set("learning.max_prompt", 1, save=False)
        self.assertEqual(learn.prompt_pairs(cfg), [("Jon", "John")])
        cfg.set("learning.max_prompt", "junk", save=False)
        self.assertEqual(len(learn.prompt_pairs(cfg)), 3)


class ConfigMutate(unittest.TestCase):
    def test_mutate(self):
        cfg = cfg_tmp()
        calls = []
        cfg.on_change(lambda o, n: calls.append(1))
        before = cfg.get("learning.corrections")
        self.assertEqual(cfg.mutate(lambda d: d["learning"]["corrections"].append({"from": "a", "to": "b"}) or 5), 5)
        self.assertEqual(before, [])                    # the list handed out earlier was not changed in place
        self.assertEqual(cfg.get("learning.corrections"), [{"from": "a", "to": "b"}])
        self.assertEqual(calls, [1])
        cfg.mutate(lambda d: None)                      # no change: no save, no callback
        self.assertEqual(calls, [1])

        def boom(d):
            d["learning"]["corrections"] = []
            raise ValueError
        with self.assertRaises(ValueError):
            cfg.mutate(boom)
        self.assertEqual(len(cfg.get("learning.corrections")), 1)

    def test_concurrent_writers(self):
        cfg = cfg_tmp()

        def add(i):
            learn.store(cfg, [(f"w{i}", f"W{i}x")])
        ts = [threading.Thread(target=add, args=(i,)) for i in range(20)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(learn.stored(cfg)), 20)

    def test_new_section(self):
        self.assertIn("learning", config_mod.PERSISTED_KEYS)
        self.assertTrue(cfg_tmp().get("learning.enabled"))


class Prompt(unittest.TestCase):
    def sd(self):
        return styles.get_style(cfg_tmp(), "neutral")

    def test_full_mode(self):
        plain = cleanup.build_messages("hi jon", self.sd(), ["Alex"])
        self.assertEqual(plain[0]["content"], cleanup.SYSTEM_PROMPT)        # unchanged without corrections
        self.assertNotIn("[corrections", plain[-1]["content"])
        msgs = cleanup.build_messages("hi jon", self.sd(), ["Alex"], corrections=[("Jon", "John"), ("a b", "AB")])
        self.assertEqual(msgs[0]["content"], cleanup.SYSTEM_PROMPT + cleanup.CORRECTIONS_RULE)
        self.assertTrue(msgs[0]["content"].startswith(cleanup.SYSTEM_PROMPT))
        last = msgs[-1]["content"]
        self.assertIn("[vocabulary: Alex]\n[corrections: Jon -> John; a b -> AB]\n<transcript>hi jon", last)
        for m in msgs[1:-1]:                                                # few-shots untouched
            self.assertNotIn("corrections", m["content"])

    def test_compact_mode(self):
        msgs = cleanup.build_messages("hi jon", self.sd(), ["Alex", "john"], mode="compact",
                                      corrections=[("Jon", "John"), ("pie torch", "PyTorch")])
        self.assertEqual(msgs[0]["content"], cleanup.SYSTEM_PROMPT)
        self.assertIn("[vocabulary: Alex, john, PyTorch]\n<transcript>", msgs[-1]["content"])
        self.assertNotIn("[corrections", msgs[-1]["content"])
        many = [f"w{i}" for i in range(39)]
        last = cleanup.build_messages("x", self.sd(), many, mode="compact",
                                      corrections=[("a", "Learned1"), ("b", "Learned2")])[-1]["content"]
        self.assertIn("w38, Learned1]", last)                               # 40 cap, user words first
        self.assertNotIn("Learned2", last)

    def make_cleaner(self, reply, corrections=()):
        cfg = cfg_tmp()
        cfg.set("cleanup.model_path", "models/LFM3-1.7B-Q8_0.gguf", save=False)
        cfg.set("learning.corrections", [{"from": f, "to": t, "count": 1, "last": "x"} for f, t in corrections],
                save=False)
        c = cleanup.Cleaner(cfg)
        c.server.ready = True
        c.server.proc = None
        self.bodies = []

        def post(url, json=None, timeout=None):
            self.bodies.append(json)
            return SimpleNamespace(raise_for_status=lambda: None,
                                   json=lambda: {"choices": [{"message": {"content": reply},
                                                              "finish_reason": "stop"}]})
        c.http = SimpleNamespace(post=post)
        return c

    def test_cleaner_uses_learned(self):
        raw = "we moved the cluster to cooper netties last week"
        out = "We moved the cluster to Kubernetes last week."
        c = self.make_cleaner(out)
        text, info = c.clean(raw, "neutral", [])
        self.assertIn("cooper netties", text.lower())                       # keep_words puts the spoken words back
        c = self.make_cleaner(out, [("cooper netties", "Kubernetes")])
        text, info = c.clean(raw, "neutral", [])
        self.assertEqual(text, out)                                         # a learned word counts as vocabulary
        msgs = self.bodies[-1]["messages"]
        self.assertTrue(msgs[0]["content"].endswith(cleanup.CORRECTIONS_RULE))
        self.assertIn("[corrections: cooper netties -> Kubernetes]", msgs[-1]["content"])
        c.cfg.set("learning.enabled", False, save=False)
        c.clean(raw, "neutral", [])
        self.assertEqual(self.bodies[-1]["messages"][0]["content"], cleanup.SYSTEM_PROMPT)


class Thread(unittest.TestCase):
    def make(self, states, **kw):
        cfg = cfg_tmp()
        cfg.set("learning.watch_s", 0.2, save=False)
        self.reader = FakeReader(states)
        opts = dict(reader_factory=lambda: self.reader, fg_hwnd=lambda: 100, excluded=lambda e, t, c: "",
                    poll_s=0.02, settle_s=0.0, quick_poll_s=0.01)
        opts.update(kw)
        return cfg, EditLearner(cfg, **opts)

    def wait_for(self, cond, timeout=3.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False

    def test_end_to_end_without_text_in_log(self):
        cfg, lr = self.make([BEFORE, BEFORE, FIXED])
        with self.assertLogs("localflow.learn", level="INFO") as logs:
            lr.watch(PASTED, 100, "notepad.exe", "Secret plans - Notepad")
            self.assertTrue(self.wait_for(lambda: learn.stored(cfg)))
            self.assertTrue(self.wait_for(lambda: any("learned 1" in m for m in logs.output)))
        lr.stop()
        self.assertEqual(learn.prompt_pairs(cfg), [("Jon", "John")])
        joined = "\n".join(logs.output)
        for word in ("Jon", "John", "notes", "Secret", "Hi all"):
            self.assertNotIn(word, joined)

    def test_cancel_finishes_with_what_was_read(self):
        cfg, lr = self.make([BEFORE, FIXED, FIXED, FIXED])
        cfg.set("learning.watch_s", 30, save=False)
        lr.watch(PASTED, 100)
        self.assertTrue(self.wait_for(lambda: self.reader.reads >= 3))
        # the next recording: what the user dictates over the old text afterwards is never read
        self.reader.states = ["Hi all, Bob will send the notes today."]
        lr.cancel()
        lr.stop()
        self.assertEqual([e["to"] for e in learn.stored(cfg)], ["John"])

    def test_new_watch_finishes_the_old_one(self):
        cfg, lr = self.make([BEFORE, FIXED, FIXED])
        cfg.set("learning.watch_s", 30, save=False)
        lr.watch(PASTED, 100)
        self.assertTrue(self.wait_for(lambda: self.reader.reads >= 3))
        lr.watch("another dictation", 100)
        self.assertTrue(self.wait_for(lambda: learn.stored(cfg)))
        lr.stop()

    def test_skips(self):
        for kw, setup in ((dict(inert=True), None), ({}, "off"),
                          (dict(excluded=lambda e, t, c: "excluded app"), None)):
            cfg, lr = self.make([BEFORE], **kw)
            if setup == "off":
                cfg.set("learning.enabled", False, save=False)
            lr.watch(PASTED, 100)
            lr.watch("   ", 100)
            self.assertIsNone(lr._thread)
        cfg, lr = self.make([BEFORE])
        lr.watch(PASTED, 0)                                                # no window
        self.assertIsNone(lr._thread)

    def test_reader_unavailable(self):
        def boom():
            raise OSError("no UIA")
        cfg, lr = self.make([BEFORE], reader_factory=boom)
        logging.disable(logging.CRITICAL)
        try:
            lr.watch(PASTED, 100)
            self.assertTrue(self.wait_for(lambda: lr.broken))
        finally:
            logging.disable(logging.NOTSET)
        lr.watch(PASTED, 100)                                              # no more watches this run
        self.assertTrue(self.wait_for(lambda: not lr._thread.is_alive()))

    def test_reader_error_mid_watch(self):
        cfg, lr = self.make([BEFORE, FIXED, FIXED, RuntimeError("COM")])
        cfg.set("learning.watch_s", 30, save=False)
        with self.assertLogs("localflow.learn", level="INFO") as logs:
            lr.watch(PASTED, 100)
            self.assertTrue(self.wait_for(lambda: any("error (RuntimeError)" in m for m in logs.output)))
        lr.stop()
        self.assertEqual([e["to"] for e in learn.stored(cfg)], ["John"])   # the reads before the error count


if __name__ == "__main__":
    unittest.main()
