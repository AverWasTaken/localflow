"""Spoken unit conversions worked out exactly, without the model ("what is 9 foot 3 in inches", "9'3\" to cm").

Whisper writes the same spoken length many ways (9'3", 9'3', 9 foot 3, 9 ft 3 in, nine foot three) and drops or repeats
small words when someone talks fast, so a conversion does not need a question word here. The rule that keeps this safe:
the WHOLE sentence has to fit one of a few shapes with known units of the same kind. One word left over, an ambiguous
unit (ton, m, kb, degrees with no scale) or a number that could be read two ways gives None and the normal path answers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

F = Fraction

# name -> (kind, factor to the base unit, singular, plural). Only units with one meaning: no "ton", "m", "kb", "cal".
_TABLE: dict[str, tuple] = {}


def _add(kind: str, factor, one: str, many: str, *names: str) -> None:
    for n in {one, many, *names}:
        _TABLE[n] = (kind, F(str(factor)), one, many)


_add("length", "0.001", "millimeter", "millimeters", "mm", "millimetre", "millimetres")
_add("length", "0.01", "cm", "cm", "centimeter", "centimeters", "centimetre", "centimetres", "cms")
_add("length", "1", "meter", "meters", "metre", "metres")
_add("length", "1000", "km", "km", "kms", "kilometer", "kilometers", "kilometre", "kilometres")
_add("length", "0.0254", "inch", "inches", "in", "in.")
_add("length", "0.3048", "foot", "feet", "ft", "ft.")
_add("length", "0.9144", "yard", "yards", "yd", "yds")
_add("length", "1609.344", "mile", "miles", "mi")
_add("length", "1852", "nautical mile", "nautical miles")
_add("mass", "0.001", "mg", "mg", "milligram", "milligrams")
_add("mass", "1", "gram", "grams", "gramme", "grammes")
_add("mass", "1000", "kg", "kg", "kgs", "kilogram", "kilograms", "kilo", "kilos")
_add("mass", "28.349523125", "ounce", "ounces", "oz")
_add("mass", "453.59237", "pound", "pounds", "lb", "lbs")
_add("volume", "0.001", "ml", "ml", "milliliter", "milliliters", "millilitre", "millilitres")
_add("volume", "1", "liter", "liters", "litre", "litres")
_add("volume", "0.00492892159375", "teaspoon", "teaspoons", "tsp")
_add("volume", "0.01478676478125", "tablespoon", "tablespoons", "tbsp")
_add("volume", "0.0295735295625", "fluid ounce", "fluid ounces", "fl oz")
_add("volume", "0.2365882365", "cup", "cups")
_add("volume", "0.473176473", "pint", "pints")
_add("volume", "0.946352946", "quart", "quarts")
_add("volume", "3.785411784", "gallon", "gallons", "gal")
_add("speed", "0.44704", "mph", "mph", "mile per hour", "miles per hour", "miles an hour")
_add("speed", F(5, 18), "km/h", "km/h", "kph", "kmh", "kilometers per hour", "kilometres per hour",
     "kilometers an hour", "kilometres an hour")
_add("speed", F(1852, 3600), "knot", "knots")
_add("area", "0.09290304", "square foot", "square feet", "sq ft", "sqft")
_add("area", "1", "square meter", "square meters", "square metre", "square metres", "sq m")
_add("area", "4046.8564224", "acre", "acres")
_add("area", "10000", "hectare", "hectares")
_add("time", "1", "second", "seconds", "secs")
_add("time", "60", "minute", "minutes", "mins")
_add("time", "3600", "hour", "hours", "hrs")
_add("time", "86400", "day", "days")
_add("time", "604800", "week", "weeks")

_TEMPS = {"c": "C", "celsius": "C", "centigrade": "C", "f": "F", "fahrenheit": "F", "k": "K", "kelvin": "K"}
_LONG_TEMPS = r"celsius|centigrade|fahrenheit|kelvin"
_TEMP = r"(?:°\s?|degrees? |deg )?(?:" + _LONG_TEMPS + r"|[cf](?![\w'/]))"
_UNIT = "(?:" + "|".join(sorted((re.escape(n) for n in _TABLE), key=len, reverse=True)) + r")(?![\w/])"

_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_WORD = r"(?:" + "|".join(sorted([*_ONES, *_TENS, "hundred", "thousand"], key=len, reverse=True)) + r")"
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?![\d,.]*\d)"
_SMALL_FRAC = r"[1-9]\d?/[1-9]\d?"
_AND = r"(?: and (?:an? (?:half|quarter)|three quarters))?"
_WORDS = r"(?:a (?=hundred|thousand))?" + _WORD + r"(?: (?:and )?" + _WORD + r")*(?: point(?: (?:" + "|".join(list(_ONES)[:10]) + r"))+)?"
_NUM = (r"(?:(?:minus |negative |-)?(?:(?:\d+ " + _SMALL_FRAC + r"|" + _SMALL_FRAC + r"|" + _DIGITS + r"|" + _WORDS
        + r")" + _AND + r")|half an?|an?|\d+ \d/\d)")
_SMALL = r"(?:\d{1,2}(?:\.\d+)?(?: " + _SMALL_FRAC + r")?|" + _WORD + r")" + _AND       # bare inches
_SEP = r"(?:in terms of|converted to|converted into|expressed in|into|to|in|as|is how many|equals how many|how many)"

_FOOT = r"(?:foot|feet|ft\.?)"
_INCH = r"(?:inch(?:es)?|in\.?)"
# the marks Whisper writes: 9'3", 9'3', 9'3'', 9'3. The second mark is often the wrong one, the first one never is
_LEN = (r"(?:(?P<ft>" + _NUM + r") ?(?:" + _FOOT + r"|')(?:,? (?:and )?|(?<=')\s?)"
        r"(?P<in>" + _SMALL + r")(?P<mark>\s?(?:''|\"|'|" + _INCH + r")(?![\w]))?(?: " + _INCH + r"(?= (?:in|to|into|as) )"
        r")?)")
_LBOZ = r"(?:(?P<lb>" + _NUM + r") ?(?:pounds?|lbs?)(?:,? and|,)? (?P<oz>" + _SMALL + r") ?(?:ounces?|oz))"
_BARE_PAIR = r"(?:(?P<bft>" + _WORD + r"|\d{1,2})(?: |, )(?P<bin>" + _WORD + r"|\d{1,2}))"
_ONE = r"(?:(?P<n>" + _NUM + r") ?(?P<u>" + _UNIT + r"|\"|'))"
_TQ = r"(?:(?P<tn>" + _NUM + r") ?(?P<tu>" + _TEMP + r"))"
_QTY = r"(?:" + _LEN + r"|" + _LBOZ + r"|" + _TQ + r"|" + _ONE + r")"
_DST = r"(?P<dst>feet and inches|foot and inches|ft and in|" + _UNIT + r"|" + _TEMP + r")"
_AGAIN = r"(?: (?:in|to|into) (?P=dst))*"       # "in inches in inches": fast speech, or the unit and then the target

_SHAPES = tuple(re.compile(s) for s in (
    _QTY + r" ?" + _SEP + r" " + _DST + _AGAIN,
    r"how many " + _DST + r" (?:is|are|are in|is in|are there in|is there in|in|does|equals?|make|makes|would) (?:it )?"
    + _QTY,
))
# slips of fast speech, seen from the real speech model: "9 for 3 inches in inches", "7.5 feet and inches". Nothing else
# can be meant (the whole sentence is this), but the answer shows how it was read
_SLIP_SHAPES = tuple(re.compile(s) for s in (
    r"(?P<ft>" + _WORD + r"|\d{1,2}) (?:for|four|fort) (?P<in>" + _WORD + r"|\d{1,2}(?:\.\d+)?)(?P<mark>'| " + _INCH
    + r"|'')? (?:in|to|into) " + _DST + _AGAIN,
    r"how many " + _DST + r" (?:is|are in|in) (?P<ft>" + _WORD + r"|\d{1,2}) for (?P<in>" + _WORD + r"|\d{1,2})(?P<mark> "
    + _INCH + r")?",
    _QTY + r" and " + r"(?P<dst>inches|feet|cm|centimeters|centimetres|meters|metres|miles|km|kilometers)",
))
_PAIR_SHAPES = tuple(re.compile(s) for s in (
    _BARE_PAIR + r" in (?P<dst>inches|cm|centimeters|centimetres)(?: in (?P=dst))*",
))
_LEAD_RE = re.compile(r"^(?:(?:hey|ok|okay|so|um|uh|please|just|and|now)\b[\s,]*)*"
                      r"(?:(?:can|could|would|will) (?:you|u) (?:please )?)?(?:tell me |do you know |calculate )?"
                      r"(?:what's|whats|what is|what are|what was|what does|how much is|how long is|how tall is|"
                      r"what|is|was)?(?:\b|(?<![a-z]))\s*(?:the )?")
# asked to do it ("convert 10 km to miles"): those keep being typed at the cursor
_VERB_RE = re.compile(r"^(?:(?:hey|ok|okay|so|um|uh|please|just)\b[\s,]*)*(?:(?:can|could|would|will) (?:you|u) "
                      r"(?:please )?)?(?P<v>convert|change|turn|calculate)\s+(?:me )?")
_CHARS = str.maketrans({"’": "'", "‘": "'", "′": "'", "`": "'", "“": '"', "”": '"', "″": '"', "−": "-", "⁄": "/", "½": " 1/2", "¼": " 1/4",
                        "¾": " 3/4"})


@dataclass(frozen=True)
class Conversion:
    answer: str             # "111 inches"
    typed: bool             # "convert ..." asks for the result at the cursor
    reading: str = ""       # "9 ft 3 in" when the words left room for doubt ("nine three", a wrong mark)

    @property
    def shown(self) -> str:
        return f"{self.answer} ({self.reading})" if self.reading else self.answer


def _clean(text: str) -> str:
    s = (text or "").lower().translate(_CHARS)
    s = re.sub(r"[?!.,;:\s]+$", "", s)
    s = re.sub(r"(?<=[a-z0-9])-(?=[a-z])|(?<=[a-z])-(?=\d)", " ", s)      # nine-foot-three, 6-foot-2
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r",(?= (?:in|to|into|as) )", "", re.sub(r"(?<=\d')-(?=\d)", "", s))      # 9 foot 3, in inches; 9'-3"
    return re.sub(r"(?:,? please)$", "", s)


def _number(s: Optional[str]) -> Optional[Fraction]:
    """A spoken / written number, or None when it is not exactly one ("nine three", "one hundred fifty two ten")."""
    s = (s or "").strip()
    if not s:
        return None
    if s in ("a", "an"):
        return F(1)
    if s in ("half a", "half an"):
        return F(1, 2)
    sign = 1
    m = re.match(r"(?:minus |negative |-)", s)
    if m:
        sign, s = -1, s[m.end():]
    extra = F(0)
    m = re.search(r" and (?:an? (half|quarter)|three quarters)$", s)
    if m:
        extra, s = {"half": F(1, 2), "quarter": F(1, 4), None: F(3, 4)}[m.group(1)], s[:m.start()]
    m = re.fullmatch(r"(?:(\d+) )?(\d+)/(\d+)", s)
    if m and int(m.group(3)) == 0:
        return None
    if m:
        v = F(int(m.group(1) or 0)) + F(int(m.group(2)), int(m.group(3)))
    elif re.fullmatch(_DIGITS, s):
        v = F(s.replace(",", ""))
    else:
        v = _words_value(s)
    return None if v is None else sign * (v + extra)


def _words_value(s: str) -> Optional[Fraction]:
    whole, _, dec = re.sub(r"^a (?=hundred|thousand)", "one ", s).partition(" point ")
    total, cur, last = 0, 0, 10 ** 9        # last = size of the previous word, so "nine three" is not 12
    for w in [x for x in whole.split() if x != "and"]:
        if w in _ONES:
            size = 1 if _ONES[w] < 10 else 10
            if last <= size or (size == 10 and last == 10):
                return None
            cur, last = cur + _ONES[w], size
        elif w in _TENS:
            if last <= 10:
                return None
            cur, last = cur + _TENS[w], 10
        elif w == "hundred":
            if last not in (1, 10) or not 0 < cur < 20:
                return None
            cur, last = cur * 100, 100
        elif w == "thousand":
            if not cur or total:
                return None
            total, cur, last = cur * 1000, 0, 1000
        else:
            return None
    v = F(total + cur)
    if dec:
        digits = [_ONES.get(w) for w in dec.split()]
        if not digits or any(d is None or d > 9 for d in digits):
            return None
        v += F(int("".join(map(str, digits))), 10 ** len(digits))
    return v


def _fmt(v: Fraction) -> Optional[str]:
    """At most 2 decimals (3 significant digits below 1); None for a value too small to show honestly."""
    if v == 0:
        return "0"
    a = abs(v)
    if a < F(1, 10000) or a >= 10 ** 15:
        return None
    if a < 1 and a * 100 != int(a * 100):
        s = f"{float(a):.3g}"
        if "e" in s:
            return None
    else:
        q = int(a * 100 + F(1, 2))
        s = f"{q // 100}.{q % 100:02d}".rstrip("0").rstrip(".")
    whole, _, frac = s.partition(".")
    if int(whole) >= 10000:
        whole = f"{int(whole):,}"
    return ("-" if v < 0 else "") + whole + ("." + frac if frac else "")


def _temp_key(s: str) -> Optional[str]:
    return _TEMPS.get(re.sub(r"^(?:°\s?|degrees? |deg )", "", s.strip()))


def _plain(v: Fraction) -> str:
    return _fmt(v) or str(v)


def _in_unit(base: Fraction, kind: str, dst: str) -> Optional[str]:
    if dst in ("feet and inches", "foot and inches", "ft and in"):
        if kind != "length" or base < 0:
            return None
        inches = F(int(base / F("0.0254") * 100 + F(1, 2)), 100)
        ft, rest = int(inches // 12), inches % 12
        return f"{ft} ft {_plain(rest)} in"
    to = _TABLE.get(dst)
    if to is None or to[0] != kind:
        return None
    s = _fmt(base / to[1])
    return None if s is None else f"{s} {to[2] if s == '1' else to[3]}"


def _temperature(v: Fraction, src: str, dst: str) -> Optional[str]:
    if src == dst:
        return None
    c = {"C": v, "F": (v - 32) * 5 / 9, "K": v - F("273.15")}[src]
    if c < F("-273.15"):
        return None
    s = _fmt({"C": c, "F": c * 9 / 5 + 32, "K": c + F("273.15")}[dst])
    return None if s is None else s + (" K" if dst == "K" else f"°{dst}")


def _feet_inches(ft: Optional[Fraction], inch: Optional[Fraction], explicit: bool) -> Optional[Fraction]:
    """Base meters of a feet + inches length. Without a unit on the second number it has to look like inches."""
    if ft is None or inch is None or ft < 0 or inch < 0 or ft.denominator != 1 or (not explicit and inch >= 12):
        return None
    return (ft * 12 + inch) * F("0.0254")


def _read_back(g: dict) -> str:
    """The quantity of a match, spelled out."""
    if g.get("ft") or g.get("bft"):
        a, b = _number(g.get("ft") or g.get("bft")), _number(g.get("in") or g.get("bin"))
        return f"{_plain(a)} ft {_plain(b)} in"
    if g.get("n"):
        v, unit = _number(g["n"]), _TABLE[{"'": "feet", '"': "inches"}.get(g["u"], g["u"])]
        return f"{_plain(v)} {unit[2] if v == 1 else unit[3]}"
    return ""


def _solve(g: dict) -> Optional[tuple[str, str]]:
    """(answer, reading) for one match, or None."""
    dst = g["dst"]
    if g.get("ft"):
        ft, inch, mark = _number(g["ft"]), _number(g["in"]), (g.get("mark") or "").strip()
        base = _feet_inches(ft, inch, mark.startswith("in"))
        a = _in_unit(base, "length", dst) if base is not None else None
        return (a, f"{_plain(ft)} ft {_plain(inch)} in" if mark == "'" else "") if a else None
    if g.get("lb"):
        lb, oz = _number(g["lb"]), _number(g["oz"])
        if lb is None or oz is None or lb < 0:
            return None
        a = _in_unit((lb * 16 + oz) * F("28.349523125"), "mass", dst)
        return (a, "") if a else None
    if g.get("bft"):
        ft, inch = _number(g["bft"]), _number(g["bin"])
        base = _feet_inches(ft, inch, False)
        if base is None or not 0 < ft < 10 or inch == 0:       # "twenty three" is a number, "6 0" is not a length
            return None
        a = _in_unit(base, "length", dst)
        return (a, f"{_plain(ft)} ft {_plain(inch)} in") if a else None
    if g.get("tn"):
        v, src, to = _number(g["tn"]), _temp_key(g["tu"]), _temp_key(dst)
        a = _temperature(v, src, to) if v is not None and src and to and dst not in _TABLE else None
        return (a, "") if a else None
    v = _number(g["n"])
    unit = _TABLE.get({"'": "feet", '"': "inches"}.get(g["u"], g["u"]))
    if v is None or unit is None or v < 0:
        return None
    if unit[0] == "mass" and g["u"] in ("ounce", "ounces", "oz") and _TABLE.get(dst, ("",))[0] == "volume":
        return None
    a = _in_unit(v * unit[1], unit[0], dst)
    if a is None or (dst in _TABLE and _TABLE[dst][1] == unit[1] and g["u"] not in ("'", '"')):
        return None             # "9 inches in inches": not a conversion, so something was misheard
    return a, ""


def convert(text: str) -> Optional[Conversion]:
    """The exact answer when ``text`` is a unit conversion and nothing else; None for anything in doubt."""
    s = _clean(text)
    if not s or len(s) > 120:
        return None
    typed = False
    m = _VERB_RE.match(s)
    if m:
        typed, s = m.group("v") in ("convert", "change", "turn"), s[m.end():]
    else:
        s = s[_LEAD_RE.match(s).end():]
    s = re.sub(r"^(?:from |about )", "", s).strip()
    found = set()
    for rx in _SHAPES + _PAIR_SHAPES:
        m = rx.fullmatch(s)
        if m:
            got = _solve(m.groupdict())
            if got:
                found.add(got)
    if not found and not typed:
        for rx in _SLIP_SHAPES:
            m = rx.fullmatch(s)
            got = _solve(m.groupdict()) if m else None
            if got:
                found.add((got[0], got[1] or _read_back(m.groupdict())))
    if len(found) != 1:         # two readings that disagree: not ours
        return None
    answer, reading = found.pop()
    return Conversion(answer, typed, reading)


_TALK_WORDS = frozenset("what what's whats is was are how many much in to into as and for a an the of half quarter point "
                        "degrees".split()) | set(_ONES) | set(_TENS) | {"hundred", "thousand"}
_TALK_UNITS = frozenset(w for n in _TABLE for w in n.split()) | set(_TEMPS) | {"'", '"', "''"}


HALF, WHOLE = "half", "whole"
_TARGET_RE = re.compile(r".+ (?:in|to|into|as) (?:(?:degrees? )?(?:" + _UNIT + r"|" + _LONG_TEMPS + r"|[cfk]))$")


def talk(text: str) -> str:
    """Nothing but numbers, unit names and small words, so not something to write: WHOLE when it names a target unit
    ("one eighty cm in feet", a conversion convert() is not sure of: the model answers it), HALF when the rest was lost
    ("9 foot 3 inches"), "" for anything else."""
    s = _clean(text)
    spaced = re.sub(r"(\d)(?=['\"a-z])", r"\1 ", s)
    spaced = re.sub(r"(['\"])", r" \1 ", re.sub(r"(?<=[a-z])'(?=s\b)", "", spaced))
    toks = [t.strip(",.") for t in spaced.split()]
    number = any(re.fullmatch(r"[\d.,/]+", t) or t in _ONES or t in _TENS for t in toks)
    if not (number and any(t in _TALK_UNITS and t not in _TALK_WORDS for t in toks) and
            all(re.fullmatch(r"-?[\d.,/]*", t) or t in _TALK_WORDS or t in _TALK_UNITS for t in toks)):
        return ""
    return WHOLE if _TARGET_RE.fullmatch(s) else HALF


_FT_IN_RE = re.compile(r"(?<![\w.'\"°])(\d{1,3})\s?['’′]\s?(\d{1,2}(?:\.\d+)?)\s?(?:''|[\"”″]|['’′])(?![\w'’])")


def spell_lengths(text: str) -> str:
    """9'3" (and 9'3', the mark Whisper gets wrong) written out as "9 feet 3 inches": the calculator's gate only knows
    words and the model reads the marks any way it likes. Everything else is returned as it was."""
    def sub(m: re.Match) -> str:
        return m.group(0) if float(m.group(2)) >= 12 else f"{m.group(1)} feet {m.group(2)} inches"
    return _FT_IN_RE.sub(sub, text or "")
