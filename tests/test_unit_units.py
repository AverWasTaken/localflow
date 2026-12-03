"""Offline tests for the exact unit conversions (localflow/units.py) and how a spoken one is routed."""
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import ask, cleanup, pycalc, units  # noqa: E402
from localflow.config import Config  # noqa: E402
from scripts import calc_eval  # noqa: E402
from tests import unit_questions as uq  # noqa: E402

MODEL_ONLY = {q for q, _ in uq.UNITS[-4:]}


class Convert(unittest.TestCase):
    def test_spoken_forms(self):
        for text, spec in uq.UNITS:
            if text in MODEL_ONLY:
                self.assertIsNone(units.convert(text), text)
                continue
            with self.subTest(text):
                c = units.convert(text)
                self.assertIsNotNone(c, text)
                self.assertTrue(calc_eval.correct(c.answer, spec), (text, c))

    def test_anything_in_doubt_is_left_alone(self):
        for text in uq.NOT_EXACT:
            with self.subTest(text):
                self.assertIsNone(units.convert(text))

    def test_the_reports(self):
        c = units.convert("9'3' in inches in inches.")
        self.assertEqual((c.answer, c.shown, c.typed), ("111 inches", "111 inches (9 ft 3 in)", False))
        self.assertEqual(units.convert("What is 10 foot 3 inches in inches?").shown, "123 inches")

    def test_only_convert_is_typed(self):
        self.assertTrue(units.convert("convert 10 km to miles").typed)
        self.assertTrue(units.convert("please convert 9'3\" to inches").typed)
        self.assertFalse(units.convert("10 km to miles").typed)

    def test_every_feet_and_inches_length(self):
        """Brute force against plain arithmetic: every writing of every length from 1'0" to 12'11"."""
        ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
        for ft in range(1, 13):
            for inch in range(0, 12):
                want = ft * 12 + inch
                for q in (f"{ft}'{inch}\"", f"{ft}'{inch}'", f"{ft}'{inch}''", f"{ft}'{inch}", f"{ft} foot {inch}",
                          f"{ft} ft {inch} in", f"{ft} feet {inch} inches", f"{ft} feet and {inch} inches",
                          f"{ones[ft]} foot {ones[inch]}", f"{ones[ft]}-foot-{ones[inch]}"):
                    for tail in (" in inches", " to inches", " in inches in inches"):
                        for lead in ("", "what is ", "What's "):
                            c = units.convert(lead + q + tail)
                            self.assertIsNotNone(c, lead + q + tail)
                            self.assertEqual(c.answer, "1 inch" if want == 1 else f"{want} inches", lead + q + tail)

    def test_agrees_with_the_calculators_convert(self):
        ns = {"_F": Fraction, "_re": __import__("re"), "_dt": __import__("datetime")}
        exec(pycalc.HELPERS, ns)
        names = [n for n in units._TABLE if not n.endswith(".")]
        n = 0
        for a in names:
            for b in names:
                if units._TABLE[a][0] != units._TABLE[b][0] or units._TABLE[a][1] == units._TABLE[b][1]:
                    continue
                c = units.convert(f"7 {a} in {b}")
                if c is None:           # too small to show, or ounces (mass) against a volume
                    continue
                try:
                    want = ns["convert"](7, a.replace(" an ", " per "), b.replace(" an ", " per "))
                except ValueError:
                    continue
                got = float(c.answer.split()[0].replace(",", ""))
                self.assertAlmostEqual(got, want, delta=max(0.00501, abs(want) * 0.0051), msg=f"{a} -> {b}")
                n += 1
        self.assertGreater(n, 500)

    def test_numbers(self):
        for s, want in (("nine", 9), ("twenty three", 23), ("one hundred fifty two", 152), ("two thousand", 2000),
                        ("one point five", Fraction(3, 2)), ("3 1/2", Fraction(7, 2)), ("1,250", 1250), ("half a", Fraction(1, 2)),
                        ("2 and a half", Fraction(5, 2)), ("minus 4", -4)):
            self.assertEqual(units._number(s), want, s)
        for s in ("nine three", "twenty twelve", "one fifty", "thousand", "hundred five", "1,5", "", "five hundred hundred"):
            self.assertIsNone(units._number(s), s)

    def test_spell_lengths(self):
        self.assertEqual(units.spell_lengths("what is 9'3\" plus 2'6'"), "what is 9 feet 3 inches plus 2 feet 6 inches")
        for s in ("40°26'46\" north", "it's 5'30\" long", "the '90s", "don't", "", "he said 'no'"):
            self.assertEqual(units.spell_lengths(s), s)


class Routing(unittest.TestCase):
    def test_conversions_go_to_the_card_however_they_are_said(self):
        for text, _ in uq.UNITS:
            if text.lower().startswith("convert") or text in MODEL_ONLY:
                continue
            c = units.convert(text)
            self.assertTrue(ask.is_question(text) or (c and not c.typed), text)
            self.assertEqual(ask.quick_answer(ask.question_text(text)), c.shown)

    def test_marks_reach_the_calculator(self):
        for text in ("what is 9'3\" plus 2'6\" in inches", "half of 9'3\" in inches"):
            self.assertTrue(pycalc.looks_like_calc(text), text)

    def test_slips_show_how_they_were_read(self):
        for t, want in (("9 for 3 inches in inches", "111 inches (9 ft 3 in)"), ("9 foot 3 and inches", "111 inches (9 ft 3 in)"),
                        ("7.5 feet and inches", "90 inches (7.5 feet)")):
            self.assertEqual(units.convert(t).shown, want)

    def test_talk(self):
        for s in ("9 foot 3 inches", "Nine for three inches.", "9 3 inches", "9'3\" inches", "What is 9 foot 3"):
            self.assertEqual(units.talk(s), units.HALF, s)
        for s in ("one eighty cm in feet", "two twenty pounds in kilos", "20 degrees in f", "half of 9'3\" in inches",
                  "72 degrees, in celsius", "3 inches in inches"):
            self.assertIsNone(units.convert(s))
            self.assertEqual(units.talk(s), units.WHOLE, s)
        for s in ("write 9 foot 3", "inches to centimeters", "make it 5 feet", "in five", "5", "remind me in 5 minutes",
                  "Put 3 inches in inches", "a list of 5 cups", "for a", "", "I ran 5 miles"):
            self.assertEqual(units.talk(s), "", s)

    def test_review_findings(self):
        for s, want in (("9 foot 3, in inches", "111 inches"), ("6'2\", in cm", "187.96 cm"), ("180 cm, in feet", "5.91 feet"),
                        ("9'-3\" to cm", "281.94 cm"), ("nine foot three and a half in inches", "111.5 inches"),
                        ("five foot eleven and three quarters in inches", "71.75 inches"),
                        ("a hundred miles in km", "160.93 km")):
            c = units.convert(s)
            self.assertEqual(c and c.answer, want, s)
        self.assertIsNone(units.convert("1 3/0 cups in ml"))

    def test_bare_conversion(self):
        for t in ("3 gigabytes in megabytes", "5 stones in pounds", "2 tons to kilograms"):
            self.assertTrue(pycalc.bare_conversion(t), t)
        for t in ("convert 3 gigabytes to megabytes", "write 5 miles in kilometers", "a 10 mile hike", "make this 5 feet",
                  "say it is 5 miles in total", "remind me in 5 minutes"):
            self.assertFalse(pycalc.bare_conversion(t), t)

    def test_calculator_gets_the_length_in_words(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = cleanup.Cleaner(Config(path=Path(tmp.name) / "config.json"))
        with mock.patch.object(c, "calc_request", return_value=(None, 1.0, "no")) as m:
            c._calc("what is 9'3\" plus 2'6\" in inches", {})
            self.assertEqual(m.call_args[0][0], "what is 9 feet 3 inches plus 2 feet 6 inches in inches")


if __name__ == "__main__":
    unittest.main(verbosity=2)
