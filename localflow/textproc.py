"""Deterministic text processing: dictionary replacements, snippets, regex cleaner, style post-pass."""
from __future__ import annotations

import re

from . import styles

# ----------------------------------------------------------------------------- dictionary / snippets
def _replacement(m: re.Match, src: str, target: str) -> str:
    """``target`` for the match ``m`` of rule ``src``: an all-lowercase target written for a lowercase rule takes the
    capital of a capitalized match ("City should ..." with city -> siti gives "Siti should ..."). A target with its
    own capitals, a rule written with a capital, and an all-caps match ("API") keep the target as written."""
    hit = m.group(0)
    if (target[:1].isalpha() and target == target.lower() and src[:1].islower()
            and hit[:1].isupper() and not (len(hit) > 1 and hit.isupper())):
        return target[:1].upper() + target[1:]
    return target


def apply_replacements(text: str, rules: dict[str, str]) -> str:
    """Whole-word, case-insensitive 'heard -> wanted' replacements (longest first)."""
    for src in sorted((s for s in rules if s.strip()), key=len, reverse=True):
        pat = r"(?<![\w])" + re.escape(src.strip()) + r"(?![\w])"
        text = re.sub(pat, lambda m, s=src.strip(), r=rules[src]: _replacement(m, s, r), text, flags=re.IGNORECASE)
    return text


def _squash(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", s.lower()).split())


def match_snippet_whole(text: str, snippets: dict[str, str]) -> str | None:
    """If the whole utterance is exactly a trigger phrase, return its expansion."""
    q = _squash(text)
    if not q:
        return None
    for trig, exp in snippets.items():
        if trig.strip() and _squash(trig) == q:
            return exp
    return None


def apply_snippets_inline(text: str, snippets: dict[str, str]) -> str:
    """Replace trigger phrases appearing inside a longer sentence."""
    for trig in sorted((t for t in snippets if t.strip()), key=len, reverse=True):
        words = [re.escape(w) for w in trig.split()]
        pat = r"(?<![\w])" + r"[\s,;:]*".join(words) + r"(?![\w])"
        exp = snippets[trig]
        text = re.sub(pat, lambda m, e=exp: e, text, flags=re.IGNORECASE)
    return text


# ----------------------------------------------------------------------------- spoken punctuation (fallback)
_SPOKEN = [
    (r"\s*\bnew paragraph\b[\s,.]*", "\n\n"),
    (r"\s*\b(?:new line|newline|next line)\b[\s,.]*", "\n"),
    (r"\s*\bquestion mark\b", "?"),
    (r"\s*\bexclamation (?:point|mark)\b", "!"),
    (r"\s*\bfull stop\b", "."),
    (r"\s*\bsemicolon\b", ";"),
    (r"\s*\bcomma\b", ","),
]
# "you know" / "i mean" are fillers, except in set phrases: "you get what I mean?", "do you know what ...", "I mean
# it", "you know how it is", "if you know", a "you know?" tag at the end
_FILLER_RE = re.compile(
    r"(?:(?<=\s)|^)(?:um+|uh+|uhm+|erm|er|ah+|hmm+|mm+"
    r"|(?<!\bwhat )(?<!\bdo )(?<!\bdid )(?<!\bdoes )(?<!\bif )(?<!\bas )(?<!\bdon't )(?<!\bdidn't )"
    r"you know(?!\s+(?:what|how|why|who|whom|where|when|which|that|about|if|whether|him|her|them|it|me|us|this|"
    r"these|those)\b)(?![\s,]*\?)"
    r"|(?<!\bwhat )i mean(?!\s+(?:it|that|to|what)\b)(?![\s,]*\?))"
    r"(?=[\s,.!?]|$)[,\s]*",
    re.IGNORECASE)
_STUTTER_RE = re.compile(r"\b(\w+)(?:[\s,]+\1\b)+", re.IGNORECASE)


# ----------------------------------------------------------------------------- spoken "slash <command>"
# "a slash report feature" -> "a /report feature": "slash" followed by a command name, after a word that comes before
# a command (a / the / just / type / run / every ...) or at the start of a sentence. "and slash or" and "document
# slash coding" (a separator between two words), "the slash command" / "a slash key" (slash as a noun) and "slash"
# at the end of a sentence stay as they are; a spoken path ("slash usr slash bin") is left to the model.
_SLASH_BEFORE = (r"a|an|the|this|that|every|each|any|some|single|whole|new|just|use|uses|used|using|type|types|"
                 r"typed|typing|run|runs|ran|running|try|tried|call|called|hit|enter|send|sent|via")
# words after "slash" that make it a separator or a noun, not a command name ("his slash her", "with slash without",
# "do slash don't", "slash fiction")
_SLASH_NOUN = (r"command|commands|key|keys|sign|symbol|character|mark|marks|separated|separator|fiction|and|or|nor|"
               r"but|to|of|in|on|at|for|with|without|between|versus|vs|is|are|was|were|be|do|does|did|don't|doesn't|"
               r"didn't|not|no|yes|then|so|the|a|an|it|its|that|this|these|those|here|there|instead|too|also|again|"
               r"first|after|before|i|me|my|you|your|he|him|his|she|her|we|us|our|they|them|their|slash")
_SLASH_CMD_RE = re.compile(
    r"(?P<lead>^|[.!?:;,(\n\"'`][ \t]*|\b(?:" + _SLASH_BEFORE + r")[ \t]+)"
    r"slash[ \t]+(?!(?:" + _SLASH_NOUN + r")(?![\w'\u2019]))(?P<cmd>[A-Za-z][\w-]+)\b(?![ \t]+slash\b)(?![/\w'\u2019]|\.\w)",
    re.IGNORECASE)


def slash_commands(text: str, raw: str = "") -> str:
    """Spoken "slash report" -> "/report" (see _SLASH_CMD_RE). With ``raw`` (the transcript the text was cleaned
    from) a trailing slash the model added to such a command ("the /report/, actually") is removed again."""
    if not text or "lash" not in text and "/" not in text:
        return text
    text = _SLASH_CMD_RE.sub(lambda m: m.group("lead") + "/" + m.group("cmd"), text)
    if raw:
        for m in re.finditer(r"\bslash\s+([A-Za-z][\w-]*)\b(?!\s+slash\b)", raw, re.IGNORECASE):
            name = re.escape(m.group(1))
            text = re.sub(r"(?<![\w/])/(" + name + r")/(?=[\s,.;:!?)\"'`]|$)", r"/\1", text, flags=re.IGNORECASE)
    return text


# ----------------------------------------------------------------------------- leftover hesitations
# after the LLM: "Um, so we ..." -> "So we ...", "we should, uh, go" -> "we should go". Whole words only ("umbrella",
# "UMKM", "uh-oh", "um's" stay); "er" only before a comma or "..." (it is a word in German and Dutch); nothing in a
# text with Portuguese / German words and little English ("um" is a word there).
_HESITATION_RE = re.compile(
    r"(?P<pre>[ \t]*,)?(?P<sp>[ \t]*)(?<![\w'\u2019-])"
    r"(?P<w>u+m+|u+h+|uhm+|h+m+|erm|er(?=[ \t]*(?:,|\.\.\.|\u2026)))(?![\w'\u2019-])"
    r"(?P<post>[ \t]*(?:\.\.\.|\u2026|[,;:\u2014-](?!\w)|[.!?](?=\s|$))?)[ \t]*", re.IGNORECASE)
_ENGLISH_HINTS = frozenset("the and are i you it that this to of they but what have just not my your with for be "
                           "i'm it's don't so we".split())
# common Portuguese / German words: with one of them and little English, "um" may be a real word ("um carro")
_UM_LANG_HINTS = frozenset("uma não nao você voce eu é isso muito também tambem então entao obrigado obrigada está "
                           "tenho com para mas que uhr ich und nicht ist das der wir sie mit auf zu es ein eine dem "
                           "wie noch bitte".split())


def _reads_english(text: str) -> bool:
    words = set(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower().replace("\u2019", "'")))
    return not (words & _UM_LANG_HINTS) or len(words & _ENGLISH_HINTS) >= 2


def strip_hesitations(text: str) -> str:
    """Remove hesitation sounds (um, uh, er, hmm) the cleanup model left in, fixing the comma and capital around
    them. "you know" / "I mean" / "like" are left alone (they can be real words). Returns ``text`` unchanged when
    nothing but hesitations would be left."""
    if not text or not _HESITATION_RE.search(text) or not _reads_english(text):
        return text

    def fix(m: re.Match) -> str:
        w = m.group("w")
        if len(w) > 1 and w.isupper():
            return m.group(0)              # an acronym: "an HMM", "UH (University of Houston)"
        before = text[:m.start()]
        after = text[m.end():]
        start = not before.strip() or before.rstrip()[-1] in ".!?\n" or before.endswith("\n")
        if not start and not m.group("pre") and not m.group("sp") and before[-1:] in "\"\u201c\u2018('`*":
            start = True                   # right after an opening quote / bracket: 'he said "Um, okay"'
        if start:
            lead = m.group("sp") if not m.group("pre") else (m.group("pre") or "") + m.group("sp")
            if w[:1].isupper():
                return lead + "\x00"      # capitalize what follows (below)
            return lead
        post = m.group("post").strip()
        if post in (".", "!", "?"):
            return post + (" " if after else "")      # "we go um. Next" -> "we go. Next"
        if not after or after[:1] in ".!?,;:)\n\"'\u201d":
            return ""                      # "we go um." -> "we go."
        if m.group("pre") and not post:
            return ", "                    # "I think, um we" -> "I think, we"
        return " "

    out = _HESITATION_RE.sub(fix, text)
    out = re.sub("\x00([\"'\u201c\u2018(*`]*)([^\\W_])", lambda m: m.group(1) + m.group(2).upper(), out).replace("\x00", "")
    out = re.sub(r"(?<=\S) {2,}(?=\S)", " ", out)
    if not text[:1].isspace():
        out = out.lstrip()                 # "Uh, uh, I think so." -> "I think so.", not " I think so."
    if not re.search(r"\w", out):
        return text
    return out


def apply_spoken_punctuation(text: str, final_period: bool = True) -> str:
    for pat, rep in _SPOKEN:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    if final_period:
        text = re.sub(r"\s*\bperiod\s*[.]?\s*$", ".", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def capitalize_sentences(text: str) -> str:
    def cap(m):
        return m.group(1) + m.group(2).upper()
    text = re.sub(r"^(\s*)([a-z])", cap, text)
    text = re.sub(r"([.!?]\s+|\n)([a-z])", cap, text)
    text = re.sub(r"\bi\b(?=['\s,.!?]|$)", "I", text)
    return text


def _style_def(style) -> dict:
    if isinstance(style, dict):
        return style
    return styles.DEFAULT_STYLES.get(styles.canon_style(style), styles.DEFAULT_STYLES[styles.NEUTRAL])


def regex_clean(text: str, style="neutral", abbr: dict | None = None, preserve: list | None = None,
                post: bool = True) -> str:
    """Deterministic fallback cleaner: fillers, stutters, spoken punctuation, capitalisation, then the
    style's deterministic pass. ``style`` is a style name or a style definition dict."""
    sd = _style_def(style)
    t = text.strip()
    t = _FILLER_RE.sub("", t)
    t = _STUTTER_RE.sub(lambda m: m.group(1), t)
    t = apply_spoken_punctuation(t)
    t = slash_commands(t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip(" ,")
    if sd.get("capitalize", True):
        t = capitalize_sentences(t)
        if t and t[-1] not in ".!?\n" and not t.endswith(("...", ":")):
            t += "."
    return apply_style(t, sd, abbr, preserve) if post else t


def apply_style(text: str, style="neutral", abbr: dict | None = None, preserve: list | None = None) -> str:
    """Final per-context tweaks (deterministic, applied after the LLM too). See styles.apply_style_def."""
    return styles.apply_style_def(text, _style_def(style), abbr, preserve)


def simple_words(s: str) -> list[str]:
    s = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", s.lower())
    return re.findall(r"[a-z]+(?:'[a-z]+)*|\d+", s)


def norm_words(s: str) -> list[str]:
    """simple_words with apostrophes dropped, so don't/dont and let's/lets compare equal."""
    return [w.replace("'", "") for w in simple_words(s.replace("\u2019", "'"))]
