"""keep_words keeps a mishearing the cleanup model repaired (cleanup.keep_words_sound_alike) and the mishearing
evaluation fixture (tests/fixtures/mishear_eval.json, scripts/eval_mishear.py). No llama-server is started.

   .venv\\Scripts\\python.exe -m unittest tests.test_unit_mishear -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from localflow import keepwords, styles  # noqa: E402
from localflow.cleanup import Cleaner  # noqa: E402
from localflow.config import Config, DEFAULTS  # noqa: E402
import eval_mishear as E  # noqa: E402

ABBR = styles.DEFAULT_ABBREVIATIONS


def fix(raw, out, sound_alike=True, word_map=None):
    return keepwords.repair(raw, out, [], ABBR, word_map or {}, (), sound_alike=sound_alike)[0]


class SoundSkeleton(unittest.TestCase):
    def test_homophones_match(self):
        for a, b in [("weak", "week"), ("desert", "dessert"), ("sync", "sink"), ("through", "threw"),
                     ("pie torch", "pytorch"), ("post grass", "postgres"), ("rush our", "rush hour"),
                     ("next jazz", "next js"), ("in tiers", "in tears")]:
            self.assertEqual(keepwords.sound_skeleton(a.split()), keepwords.sound_skeleton(b.split()), (a, b))

    def test_different_sounds_differ(self):
        for a, b in [("pitch yaw", "yapac"), ("pitch", "yapac"), ("yaw is", "voice are"), ("unhelped", "helpers"),
                     ("rude despair", "room to spare"), ("thai tanic", "thai titanic"), ("jib", "jig"),
                     ("kiss this guy", "kiss the sky")]:
            self.assertNotEqual(keepwords.sound_skeleton(a.split()), keepwords.sound_skeleton(b.split()), (a, b))

    def test_limits(self):
        self.assertFalse(keepwords._sounds_alike(["yaw"], ["you"]))             # empty skeleton
        self.assertFalse(keepwords._sounds_alike(["of"], ["off"]))              # one sound is too little
        self.assertFalse(keepwords._sounds_alike(["144", "hurts"], ["144", "hertz"]))   # digits
        self.assertFalse(keepwords._sounds_alike("a b c d".split(), "a b c d".split()))  # 4+ words a side
        self.assertTrue(keepwords._sounds_alike(["weak"], ["week"]))


class KeepsRepairedMishearings(unittest.TestCase):
    def test_kept(self):
        for raw, out in [
            ("I'll reschedule my dentist appointment for next weak.", "I'll reschedule my dentist appointment for next week."),
            ("can you bring a desert to the potluck", "Can you bring a dessert to the potluck?"),
            ("I installed pie torch with CUDA support", "I installed PyTorch with CUDA support."),
            ("the plumber is fixing the leak under the kitchen sync", "The plumber is fixing the leak under the kitchen sink."),
        ]:
            self.assertEqual(fix(raw, out), out)

    def test_put_back_when_switched_off(self):
        self.assertEqual(fix("see you next weak", "See you next week.", sound_alike=False), "See you next weak.")

    def test_other_swaps_still_put_back(self):
        self.assertEqual(fix("I meant unhelped technicians", "I meant helpers."), "I meant unhelped technicians.")
        self.assertEqual(fix("your pitch and your yaw is all good", "Your pitch and your voice are all good."),
                         "Your pitch and your yaw is all good.")
        self.assertEqual(fix("we need some room to spare", "We need some rude despair."), "We need some room to spare.")


class NamesAndDictionaryProtected(unittest.TestCase):
    """The sound-alike rule never swaps away a dictionary word or a name, even when the model's word sounds the same."""

    def test_dictionary_word(self):
        out = keepwords.repair("call Dawn tomorrow", "Call down tomorrow.", ["Dawn"], ABBR, {}, ())[0]
        self.assertEqual(out, "Call Dawn tomorrow.")

    def test_name_mid_sentence(self):
        self.assertEqual(fix("ask Ryan about it", "Ask rain about it."), "Ask Ryan about it.")
        self.assertEqual(fix("tell Ken the build failed", "Tell can the build failed."), "Tell Ken the build failed.")

    def test_name_with_accent(self):
        self.assertEqual(fix("say hi to Renée for me", "Say hi to Rainy for me."), "Say hi to Renée for me.")

    def test_name_after_honorific(self):
        self.assertEqual(fix("the plumber Mr. Leek will come by Tuesday", "The plumber Mr. Leak will come by Tuesday."),
                         "The plumber Mr. Leek will come by Tuesday.")
        self.assertEqual(fix("send it to Mr. Wright", "Send it to Mr. Right."), "Send it to Mr. Wright.")

    def test_settings_word(self):
        out = keepwords.repair("ping Payne about the logs", "Ping pain about the logs.", [], ABBR, {},
                               ["replace payne with Payne Industries"])[0]
        self.assertEqual(out, "Ping Payne about the logs.")

    def test_sentence_start_capital_is_not_a_name(self):
        self.assertEqual(fix("Next weak works for me", "Next week works for me."), "Next week works for me.")


class Setting(unittest.TestCase):
    RAW = "I'll reschedule my dentist appointment for next weak so we can meet"
    OUT = "I'll reschedule my dentist appointment for next week so we can meet."

    def clean(self, value=None):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "cfg.json")
        if value is not None:
            cfg.set("cleanup.keep_words_sound_alike", value, save=False)
        cl = Cleaner(cfg)
        cl.server.ready = True
        cl._llm = lambda *a, **k: self.OUT
        return cl.clean(self.RAW, "neutral")[0]

    def test_default_on(self):
        self.assertIs(DEFAULTS["cleanup"]["keep_words_sound_alike"], True)
        self.assertEqual(self.clean(), self.OUT)

    def test_off(self):
        self.assertIn("next weak", self.clean(False))


class Fixture(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads(E.FIXTURE.read_text(encoding="utf-8"))["cases"]

    def test_well_formed(self):
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(ids), len(set(ids)))
        kinds = {c["kind"] for c in self.cases}
        self.assertEqual(kinds, {"mishear", "control"})
        self.assertGreaterEqual(sum(c["kind"] == "mishear" for c in self.cases), 60)
        self.assertGreaterEqual(sum(c["kind"] == "control" for c in self.cases), 60)
        for c in self.cases:
            self.assertIn(c["style"], styles.DEFAULT_STYLES, c["id"])
            if c["kind"] == "mishear":
                self.assertTrue(E.has(c["raw"], c["wrong"]), c["id"])
                self.assertFalse(E.mishear_fixed(c["raw"], c), c["id"])
            else:
                self.assertEqual(E.control_changed(c["raw"], c), [], c["id"])

    def test_owner_example_present(self):
        owner = [c for c in self.cases if c.get("area") == "owner"]
        self.assertEqual(len(owner), 1)
        self.assertIn("rude despair", owner[0]["raw"])

    def test_scoring(self):
        case = {"wrong": "next jazz", "right": ["next js", "nextjs"]}
        self.assertTrue(E.mishear_fixed("Built with Next.js.", case))
        self.assertFalse(E.mishear_fixed("Built with next jazz.", case))
        self.assertEqual(E.control_changed("It's giving.", {"keep": ["its giving"]}), [])
        self.assertEqual(E.control_changed("It gives.", {"keep": ["its giving"]}), ["its giving"])
        self.assertFalse(E.has("on sunday", "sun"))

    def test_variants_patch_and_restore(self):
        from localflow import cleanup as C
        before = C.SYSTEM_PROMPT
        undo = E.apply_variant("c")
        try:
            msgs = C.build_messages("hello there friend", styles.get_style(Config(path=Path(tempfile.mkdtemp()) / "c.json"), "neutral"), [], mode="compact")
            self.assertIn(E.RULE_B, msgs[0]["content"])
            self.assertEqual(len(msgs), 2 + 2 * len(E.SHOTS))
        finally:
            undo()
        self.assertEqual(C.SYSTEM_PROMPT, before)


if __name__ == "__main__":
    unittest.main()
