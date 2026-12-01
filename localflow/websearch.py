"""Small web search for command-mode questions (command_mode.web_search): search result links + snippets, and the
readable text of the top pages.

Providers, tried in order until one returns results:
  1. a SearXNG instance (``command_mode.searxng_url``, JSON API) when configured, else one found on the user's own
     Tailscale network (tailnet.py, ``discovered``); its direct answers and infoboxes come first. The SearXNG address
     may be on your own network (it is your server). It gets a short connect timeout, and an unreachable server
     (or one that refuses JSON: HTTP 403) is skipped for a while, so the fallbacks below keep their time.
  2. DuckDuckGo's HTML endpoint (html.duckduckgo.com/html/); its bot-check page puts it on a cooldown
  3. Bing's HTML results page
  4. the Wikipedia API (article intros; always reachable, good for people / places / things)
Weather questions go to wttr.in (keyless JSON) first.

Stdlib html.parser only (no bs4/lxml). Only the search query is sent, with a generic browser User-Agent and no
cookies kept between calls. Pages are only fetched from public hosts (never localhost / the LAN, also after a
redirect). Nothing here raises: failures come back as an empty result list + an error string. No query text is
logged above DEBUG.
"""
from __future__ import annotations

import base64
import ipaddress
import logging
import re
import socket
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from typing import Callable, Optional
from urllib.parse import parse_qs, quote, urljoin, urlparse

import requests

from . import logsetup

log = logging.getLogger(__name__)

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/126.0.0.0 Safari/537.36")
HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
           "Accept-Language": "en-US,en;q=0.9"}
DDG_URL = "https://html.duckduckgo.com/html/"
BING_URL = "https://www.bing.com/search"
WIKI_API = "https://en.wikipedia.org/w/api.php"
DDG_COOLDOWN_S = 30 * 60        # after a bot-check page, skip DuckDuckGo this long
SEARXNG_CONNECT_S = 1.5         # SearXNG connect timeout (a dead server must not eat the search window)
SEARXNG_READ_MIN_S = 3.0        # its read timeout: max(this, SEARXNG_READ_SHARE x search_timeout_s), within the window
SEARXNG_READ_SHARE = 0.6
SEARXNG_COOLDOWN_S = 5 * 60     # after a connection failure, skip that SearXNG this long
SEARXNG_403_COOLDOWN_S = 30 * 60    # HTTP 403: JSON format turned off on that server
MAX_PAGE_BYTES = 800_000        # page fetch size cap
SNIPPET_CHARS = 300

_WS = re.compile(r"\s+")


@dataclass
class Result:
    title: str
    url: str
    snippet: str = ""
    text: str = ""          # readable page text (fetch_texts), "" if not fetched
    date: str = ""          # publication date when the provider gives one ("2026-11-20")
    direct: bool = False    # a SearXNG direct answer / infobox: the fact itself, always kept and listed first


@dataclass
class SearchOutcome:
    results: list[Result] = field(default_factory=list)
    provider: str = ""          # which provider answered ("" = none)
    error: str = ""             # why there are no results ("" = ok); never contains the query
    tried: list[str] = field(default_factory=list)
    relevant: bool = False      # the results share most of the query's words (False = best effort)
    query: str = ""             # the query that produced the results
    server: str = ""            # provider "searxng" found on the tailnet: its instance name ("" = otherwise)


def _clean(s: str) -> str:
    return _WS.sub(" ", unescape(s or "")).strip()


def normalize_base_url(url: str) -> str:
    """User-typed SearXNG address -> base URL: "host:8888" gets http://, a trailing "/" or "/search" is dropped."""
    u = (url or "").strip()
    if not u:
        return ""
    if not re.match(r"^[a-z][a-z0-9+.\-]*://", u, re.I):
        u = "http://" + u
    u = u.rstrip("/")
    if u.lower().endswith("/search"):
        u = u[:-len("/search")].rstrip("/")
    return u


def _http_url(u: str) -> bool:
    try:
        p = urlparse(u)
    except Exception:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc)


def _public_host(u: str) -> bool:
    """False for localhost / private / link-local addresses: a search result must never make us fetch the LAN."""
    try:
        host = (urlparse(u).hostname or "").strip("[]").lower()
    except Exception:
        return False
    if not host or host == "localhost" or host.endswith(".local") or host.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return ip.is_global and not ip.is_multicast        # not private, loopback, link-local, CGNAT (100.64/10), ...


def _resolves_public(url: str) -> bool:
    """Every address the host name resolves to is public (a public name pointing at 127.0.0.1 / the LAN is not)."""
    try:
        host = (urlparse(url).hostname or "").strip("[]")
        infos = socket.getaddrinfo(host, None)
    except Exception:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            return False
        if not ip.is_global or ip.is_multicast:
            return False
    return bool(infos)


def _dedupe(results: list[Result], n: int) -> list[Result]:
    out, seen = [], set()
    for r in results:
        key = r.url.rstrip("/")
        if not r.title or not _http_url(r.url) or key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= n:
            break
    return out


# ============================================================================ DuckDuckGo
def decode_ddg_href(href: str) -> str:
    """DuckDuckGo result links are redirects (//duckduckgo.com/l/?uddg=<url>&rut=...): the target URL."""
    h = unescape(href or "").strip()
    if h.startswith("//"):
        h = "https:" + h
    try:
        p = urlparse(h)
        if "duckduckgo.com" in p.netloc and p.path.startswith("/l/"):
            target = parse_qs(p.query).get("uddg", [""])[0]
            return target or ""
    except Exception:
        return ""
    return h


def is_ddg_block(status: int, html: str) -> bool:
    """DuckDuckGo's bot check ("Unfortunately, bots use DuckDuckGo too", served with HTTP 202) or a rate limit."""
    low = (html or "")[:20000].lower()
    return status in (202, 403, 429) or "bots use duckduckgo" in low or "anomaly.js" in low or "anomaly-modal" in low


class _DDGParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[Result] = []
        self._mode = ""         # "title" | "snippet" while inside one
        self._depth = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if self._mode:
            self._depth += 1
            return
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self.results.append(Result(title="", url=decode_ddg_href(a.get("href") or "")))
            self._mode, self._depth, self._buf = "title", 0, []
        elif "result__snippet" in cls and self.results:
            self._mode, self._depth, self._buf = "snippet", 0, []

    def handle_endtag(self, tag):
        if not self._mode:
            return
        if self._depth > 0:
            self._depth -= 1
            return
        text = _clean("".join(self._buf))
        if self._mode == "title":
            self.results[-1].title = text
        elif not self.results[-1].snippet:
            self.results[-1].snippet = text[:SNIPPET_CHARS]
        self._mode = ""

    def handle_data(self, data):
        if self._mode:
            self._buf.append(data)


def parse_ddg(html: str, n: int = 5) -> list[Result]:
    p = _DDGParser()
    try:
        p.feed(html or "")
        p.close()
    except Exception:
        log.debug("ddg parse error", exc_info=True)
    # ads point at duckduckgo.com/y.js (no uddg target) and are dropped by the URL check
    return _dedupe([r for r in p.results if "duckduckgo.com" not in urlparse(r.url).netloc], n)


# ============================================================================ Bing
def decode_bing_href(href: str) -> str:
    """Bing wraps result links (bing.com/ck/a?...&u=a1<base64url>): the target URL."""
    h = unescape(href or "").strip()
    try:
        p = urlparse(h)
        if p.netloc.endswith("bing.com") and p.path.startswith("/ck/"):
            u = parse_qs(p.query).get("u", [""])[0]
            if u.startswith("a1"):
                raw = u[2:]
                raw += "=" * (-len(raw) % 4)
                return base64.urlsafe_b64decode(raw.encode()).decode("utf-8", "replace")
            return ""
    except Exception:
        return ""
    return h


class _BingParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[Result] = []
        self._li_depth = 0          # >0 while inside <li class="b_algo">
        self._cur: Optional[Result] = None
        self._in_h2 = False
        self._title_a = False
        self._in_p = 0
        self._buf: list[str] = []
        self._pbuf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self._li_depth == 0:
            if tag == "li" and "b_algo" in (a.get("class") or "").split():
                self._li_depth = 1
                self._cur = Result(title="", url="")
            return
        if tag == "li":
            self._li_depth += 1
        if tag == "h2":
            self._in_h2 = True
        elif tag == "a" and self._in_h2 and not self._cur.url:
            self._cur.url = decode_bing_href(a.get("href") or "")
            self._title_a, self._buf = True, []
        elif tag == "p" and not self._cur.snippet:
            self._in_p, self._pbuf = 1, []
        elif self._in_p and tag not in ("br", "img", "wbr"):
            self._in_p += 1

    def handle_endtag(self, tag):
        if self._li_depth == 0:
            return
        if tag == "a" and self._title_a:
            self._cur.title = _clean("".join(self._buf))
            self._title_a = False
        elif tag == "h2":
            self._in_h2 = False
        elif self._in_p and tag not in ("br", "img", "wbr"):
            self._in_p -= 1
            if self._in_p == 0:
                snip = _clean("".join(self._pbuf))
                snip = re.sub(r"^(?:Web|\d{1,2} \w{3,9} \d{4})\s*[··-]\s*", "", snip)
                self._cur.snippet = snip[:SNIPPET_CHARS]
        if tag == "li":
            self._li_depth -= 1
            if self._li_depth == 0:
                if self._cur and self._cur.url and self._cur.title:
                    self.results.append(self._cur)
                self._cur = None

    def handle_data(self, data):
        if self._title_a:
            self._buf.append(data)
        if self._in_p:
            self._pbuf.append(data)


def parse_bing(html: str, n: int = 5) -> list[Result]:
    p = _BingParser()
    try:
        p.feed(html or "")
        p.close()
    except Exception:
        log.debug("bing parse error", exc_info=True)
    return _dedupe([r for r in p.results if "bing.com" not in urlparse(r.url).netloc], n)


# ============================================================================ Wikipedia / SearXNG (JSON)
_TAG = re.compile(r"<[^>]+>")


def parse_wikipedia(data: dict, n: int = 5, text_chars: int = 1500) -> list[Result]:
    """``generator=search`` + ``prop=extracts`` response -> results whose ``text`` is the article intro."""
    pages = ((data or {}).get("query") or {}).get("pages") or {}
    items = pages.values() if isinstance(pages, dict) else pages
    out = []
    for pg in sorted(items, key=lambda p: p.get("index", 999)):
        title = _clean(pg.get("title") or "")
        if not title:
            continue
        extract = _clean(pg.get("extract") or "")
        out.append(Result(title=f"{title} - Wikipedia",
                          url="https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                          snippet=extract[:SNIPPET_CHARS], text=extract[:text_chars]))
    return out[:n]


def _date(v) -> str:
    """SearXNG ``publishedDate`` ("2026-11-20T08:00:00", "2026-11-20 08:00:00+00:00", None) -> "2026-11-20"."""
    m = re.match(r"\s*(\d{4}-\d{2}-\d{2})", str(v or ""))
    return m.group(1) if m else ""


def _searxng_direct(data: dict, text_chars: int) -> list[Result]:
    """SearXNG ``answers[]`` and ``infoboxes[]`` (the direct fact: a calculator / currency / definition answer, a
    Wikipedia / Wikidata infobox) as results that already carry their text. Answers are plain strings in older
    SearXNG versions and objects ({"answer", "url", "engine"}) in newer ones."""
    out = []
    for a in (data or {}).get("answers") or []:
        if isinstance(a, dict):
            text, url = _clean(_TAG.sub(" ", str(a.get("answer") or a.get("content") or ""))), str(a.get("url") or "")
        else:
            text, url = _clean(_TAG.sub(" ", str(a or ""))), ""
        if text:
            out.append(Result(title="Direct answer", url=url.strip() if _http_url(url.strip()) else "",
                              snippet=text[:SNIPPET_CHARS], text=text[:text_chars], direct=True))
    for box in (data or {}).get("infoboxes") or []:
        if not isinstance(box, dict):
            continue
        title = _clean(str(box.get("infobox") or ""))
        content = _clean(_TAG.sub(" ", str(box.get("content") or "")))
        attrs = []
        for at in box.get("attributes") or []:
            if isinstance(at, dict):
                label, value = _clean(str(at.get("label") or "")), _clean(_TAG.sub(" ", str(at.get("value") or "")))
                if label and value:
                    attrs.append(f"{label}: {value}")
        text = " ".join(x for x in (content, "; ".join(attrs)) if x)
        if not (title and text):
            continue
        url = str(box.get("id") or "").strip()
        if not _http_url(url):
            url = next((str(u.get("url") or "").strip() for u in box.get("urls") or []
                        if isinstance(u, dict) and _http_url(str(u.get("url") or "").strip())), "")
        out.append(Result(title=title, url=url, snippet=text[:SNIPPET_CHARS], text=text[:text_chars], direct=True))
    return out


def parse_searxng(data: dict, n: int = 5, text_chars: int = 1500) -> list[Result]:
    """SearXNG JSON -> its direct answers and infoboxes first, then up to ``n`` web results."""
    out = []
    for r in (data or {}).get("results") or []:
        if not isinstance(r, dict):
            continue
        out.append(Result(title=_clean(r.get("title") or ""), url=(r.get("url") or "").strip(),
                          snippet=_clean(_TAG.sub(" ", r.get("content") or ""))[:SNIPPET_CHARS],
                          date=_date(r.get("publishedDate"))))
    return _searxng_direct(data, text_chars) + _dedupe(out, n)


# ============================================================================ page text
_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe", "template",
              "button", "select", "option", "canvas", "figure"}
_BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th", "dd", "dt", "article",
               "section", "main", "blockquote", "pre", "br", "table", "ul", "ol", "summary"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "wbr", "source", "area", "base", "col", "embed", "param", "track"}


class _TextParser(HTMLParser):
    """Readable text blocks of a page; scripts, styles, navigation, headers/footers and forms are dropped."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._buf: list[str] = []

    def _flush(self):
        t = _clean("".join(self._buf))
        if t:
            self.blocks.append(t)
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            if tag == "br" and not self._skip:
                self._flush()
            return
        if self._skip:
            self._skip += 1
            return
        a = dict(attrs)
        hidden = a.get("hidden") is not None or a.get("aria-hidden") == "true" or \
            "display:none" in (a.get("style") or "").replace(" ", "")
        role = (a.get("role") or "").lower()
        if tag in _SKIP_TAGS or hidden or role in ("navigation", "banner", "contentinfo", "menu", "dialog"):
            self._flush()
            self._skip = 1
            return
        if tag == "title":
            self._in_title = True
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if self._skip:
            self._skip -= 1
            return
        if tag == "title":
            self._in_title = False
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_title:
            self.title += data
            return
        self._buf.append(data)

    def close(self):
        super().close()
        self._flush()


_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("the a an of in on at to for is are was were be what whats who whos when where which how why do does "
                  "did and or with from by about today now current latest new this that it its me my i you your".split())


def _stems(text: str) -> set[str]:
    return {w[:5] for w in _WORD.findall((text or "").lower()) if w not in _STOP}


def relevant(results: list[Result], query: str, min_share: float = 0.5) -> list[Result]:
    """Results whose title / snippet / address share at least ``min_share`` of the query's significant words
    (compared on their first 5 letters, so "winner" matches "winners")."""
    qs = _stems(query)
    if not qs:
        return list(results)
    out = []
    for r in results:
        rs = _stems(f"{r.title} {r.snippet} {r.url.replace('/', ' ').replace('-', ' ').replace('_', ' ')}")
        if len(qs & rs) / len(qs) >= min_share:
            out.append(r)
    return out


def extract_text(html: str, query: str = "", keep: int = 1500) -> str:
    """Up to ``keep`` chars of a page's readable text. Short fragments (menus, buttons) are dropped; with a
    ``query`` the blocks sharing the most words with it are preferred (kept in page order)."""
    p = _TextParser()
    try:
        p.feed(html or "")
        p.close()
    except Exception:
        log.debug("page parse error", exc_info=True)
    blocks, seen = [], set()
    for b in p.blocks:
        if len(b) < 40 and not re.search(r"\d", b):
            continue
        if b in seen:
            continue
        seen.add(b)
        blocks.append(b)
    if not blocks:
        return ""
    qw = {w for w in _WORD.findall((query or "").lower()) if w not in _STOP}
    if qw:
        scored = []
        for i, b in enumerate(blocks):
            bw = set(_WORD.findall(b.lower()))
            scored.append((len(qw & bw), -i, i))
        order = sorted(scored, reverse=True)
        chosen, total = set(), 0
        for hits, _, i in order:
            if total >= keep:
                break
            if hits == 0 and total >= keep // 3:
                break
            chosen.add(i)
            total += len(blocks[i]) + 1
        blocks = [blocks[i] for i in sorted(chosen)]
    out = " ".join(blocks)
    if len(out) > keep:
        out = out[:keep].rsplit(" ", 1)[0] + " ..."
    return out


# ============================================================================ weather (wttr.in, keyless JSON)
WTTR_URL = "https://wttr.in/"
_TIME = (r"(?:today|tonight|tomorrow|now|right now|currently|later|this (?:week|weekend|morning|afternoon|evening)|"
         r"on (?:mon|tues|wednes|thurs|fri|satur|sun)day|next week)")
_KEY_RE = re.compile(r"\b(?:weather|forecast)\b|\b(?:is it|will it)\s+(?:going to\s+)?(?:rain|snow)(?:ing)?\b", re.I)
# a question made only of these words asks about the weather where the user is ("what will the weather be tomorrow")
_BARE_WORDS = frozenset("what whats what's how hows how's is are will would it be going to like the a current local "
                        "currently today tomorrow tonight now right outside here later this week weekend morning "
                        "afternoon evening next for tell me show check weather forecast rain raining snow snowing "
                        "gonna".split())
_LOC_AFTER_RE = re.compile(
    r"\b(?:in|for|at|near)\s+([a-z0-9][\w .,'\-]{1,60}?)\s*"
    r"(?:\b(?:" + _TIME[3:-1] + r"|like)\b|[?!]|\.(?=\s*$)|$)", re.I)
# "<place> weather [time]" (needs the word weather: "Germany economic forecast" is not a weather question)
_PLACE_END_RE = re.compile(r"^(.*?)\bweather(?:\s+forecast)?\s*(?:" + _TIME + r")?\s*[?.!]*$", re.I)
_HERE_RE = re.compile(r"\b(?:in my area|near me|around here|where i am|my location|my city|my town)\b", re.I)
_BARE_RE = re.compile(
    r"^(?:(?:what|how)(?:'s|s| is)?\s+)?(?:(?:tell|show) me\s+|check\s+)?(?:the\s+)?(?:current\s+|local\s+)?"
    r"(?:weather|forecast)(?:\s+(?:like|outside|" + _TIME[3:-1] + r"))*\s*[?.!]*$"
    r"|^(?:is|will) it (?:going to )?(?:rain|snow)(?:\s+" + _TIME + r")?\s*[?.!]*$", re.I)
_LOC_STOP = frozenset("what whats what's how hows how's is the a current currently today todays today's tomorrow "
                      "tomorrows tonight tell me show get check like will it be going to now right local outside "
                      "my here our".split())
# words that mark a topic, not a place ("forecast for nvidia earnings", "best weather app")
_NOT_PLACE = frozenset("earnings stock stocks market markets price prices sales revenue app apps model models report "
                       "reports season data radar api channel service station does do did affect affects work works "
                       "mean means change changes best good bad economic economy population interest rate rates "
                       "gold election elections inflation growth demand budget".split())


def _place(words: list[str]) -> Optional[str]:
    words = [w.strip(",.?!'") for w in words if w.strip(",.?!'")]
    while words and words[-1].lower() in _LOC_STOP:
        words.pop()
    if not words or len(words) > 5 or words[0].lower() in _LOC_STOP or words[0].lower().endswith("'s"):
        return None
    if any(w.lower() in _NOT_PLACE for w in words):
        return None
    return " ".join(words)[:60]


def weather_location(text: str) -> Optional[str]:
    """None unless ``text`` asks about the weather; then the place it names ("" = none named). Questions that only
    mention weather ("how does weather affect stocks", "best weather app") are not weather lookups."""
    q = _clean(text)
    key = _KEY_RE.search(q) if q else None
    if not key:
        return None
    if key.group(0).lower() == "forecast" and not re.search(r"\bweather\b", q, re.I):
        # "forecast" alone is only a weather word with nothing but filler before it ("what's the forecast for
        # Seattle"), not in "economic forecast for germany" / "sales forecast for apple"
        if any(w.lower().strip(",.?!") not in _LOC_STOP for w in q[:key.start()].split()):
            return None
    if _HERE_RE.search(q):                          # "weather near me": wttr.in uses the connection's location
        return ""
    m = _LOC_AFTER_RE.search(q, key.end())          # "weather in Paris today", "will it rain in London"
    if m:
        loc = _place(re.split(r"\s+", m.group(1).strip(" ,.'-")))
        if loc:
            return loc
        # no usable place ("forecast for tomorrow"): only a plain local-weather question may continue
        if not all(w in _BARE_WORDS for w in re.findall(r"[a-z']+", q.lower())):
            return None
    if _BARE_RE.match(q) or all(w in _BARE_WORDS for w in re.findall(r"[a-z']+", q.lower())):
        # "what's the weather like", "will it rain tomorrow", "what will the weather be tomorrow"
        return ""
    m = _PLACE_END_RE.match(q)                      # "Paris weather", "Tokyo weather tomorrow"
    if m:
        if not m.group(1).strip():
            return ""
        return _place(re.split(r"\s+", m.group(1)))
    return None


def format_wttr(data: dict) -> tuple[str, str]:
    """wttr.in ``format=j1`` JSON -> (place name, plain-text summary); ("", "") when it has no current conditions."""
    cur = ((data or {}).get("current_condition") or [None])[0]
    if not cur:
        return "", ""
    area = ((data or {}).get("nearest_area") or [{}])[0]

    def val(d, k):
        v = d.get(k)
        if isinstance(v, list):
            v = (v[0] or {}).get("value") if v else ""
        return str(v or "").strip()

    place = ", ".join(x for x in (val(area, "areaName"), val(area, "region"), val(area, "country")) if x)
    desc = val(cur, "weatherDesc")
    lines = [f"Current weather in {place or 'the requested place'}: "
             f"{desc}, {val(cur, 'temp_C')} C / {val(cur, 'temp_F')} F, feels like {val(cur, 'FeelsLikeC')} C / "
             f"{val(cur, 'FeelsLikeF')} F, humidity {val(cur, 'humidity')}%, wind {val(cur, 'windspeedKmph')} km/h "
             f"({val(cur, 'windspeedMiles')} mph) {val(cur, 'winddir16Point')}, precipitation {val(cur, 'precipMM')} mm."]
    for day in ((data or {}).get("weather") or [])[:3]:
        hourly = day.get("hourly") or []
        descs = [val(h, "weatherDesc") for h in hourly if val(h, "weatherDesc")]
        rain = max((int(h.get("chanceofrain") or 0) for h in hourly), default=0)
        common = max(set(descs), key=descs.count) if descs else ""
        lines.append(f"{day.get('date', '')}: high {day.get('maxtempC', '?')} C / {day.get('maxtempF', '?')} F, "
                     f"low {day.get('mintempC', '?')} C / {day.get('mintempF', '?')} F"
                     + (f", mostly {common.lower()}" if common else "") + f", chance of rain up to {rain}%.")
    return place, " ".join(lines)


# ============================================================================ the searcher
def _left(deadline: Optional[float]) -> float:
    return float("inf") if deadline is None else deadline - time.monotonic()


class WebSearch:
    """``search(query)`` -> SearchOutcome; ``fetch_texts(results, query)`` fills ``Result.text`` for the top pages.
    One instance is kept for the app's lifetime so the DuckDuckGo cooldown holds between questions. The HTTP session
    (``session_factory``) is only created when a search / fetch actually runs."""

    def __init__(self, searxng_url: str = "", timeout_s: float = 6.0, page_timeout_s: float = 6.0,
                 n_results: int = 5, page_chars: int = 1500, session_factory: Callable[[], requests.Session] = None,
                 host_check: Callable[[str], bool] = _resolves_public, discovered: Optional[Callable] = None,
                 on_server_down: Optional[Callable] = None):
        """``discovered`` (no ``searxng_url``): returns the tailnet.Server found on the user's tailnet, or None;
        called per search, never blocks. ``on_server_down(server)``: that server failed to connect."""
        self.searxng_url = normalize_base_url(searxng_url)
        self._discovered = discovered if not self.searxng_url else None
        self._on_server_down = on_server_down
        self._searxng_off: dict[str, float] = {}     # base URL -> monotonic time its cooldown ends
        self.timeout_s = float(timeout_s)
        self.page_timeout_s = float(page_timeout_s)
        self.n = int(n_results)
        self.page_chars = int(page_chars)
        self._session_factory = session_factory or requests.Session
        self._host_check = host_check
        self._ddg_off_until = 0.0
        self._lock = threading.Lock()

    def _session(self) -> requests.Session:
        s = self._session_factory()
        s.headers.update(HEADERS)
        return s

    # ---- providers: each returns results (possibly empty) or raises
    def _searxng_timeout(self, timeout: float) -> tuple[float, float]:
        """(connect, read) for a SearXNG request with ``timeout`` seconds left in the search window."""
        read = min(timeout, max(SEARXNG_READ_MIN_S, SEARXNG_READ_SHARE * self.timeout_s))
        return min(SEARXNG_CONNECT_S, timeout), read

    def _searxng_cool(self, base: str, seconds: float, why: str) -> None:
        with self._lock:
            self._searxng_off[base] = time.monotonic() + seconds
        log.info("web search: SearXNG %s; skipped for %d min", why, int(seconds // 60))

    def _searxng_get(self, s, base: str, q: str, timeout: float, private: bool = False):
        # the instance is the user's own server: it may be on localhost / the LAN (no public-host check here).
        # A tailnet server found by discovery (private): its checked IP literal, no proxy, no redirects.
        try:
            r = s.get(base + "/search", params={"q": q, "format": "json"}, timeout=self._searxng_timeout(timeout),
                      **({"allow_redirects": False} if private else {}))
        except (requests.ConnectionError, ConnectionError):        # refused / unreachable / connect timeout
            self._searxng_cool(base, SEARXNG_COOLDOWN_S, "unreachable")
            raise
        if r.status_code == 403:                                    # JSON format not enabled on that server
            self._searxng_cool(base, SEARXNG_403_COOLDOWN_S, "refused JSON (HTTP 403)")
        if private and 300 <= r.status_code < 400:
            raise RuntimeError(f"redirect {r.status_code}")
        r.raise_for_status()
        return parse_searxng(r.json(), self.n, self.page_chars)

    def _searxng(self, s, q, timeout):
        return self._searxng_get(s, self.searxng_url, q, timeout)

    def _tailnet_provider(self, server) -> Callable:
        def run(_s, q, timeout):
            ps = None
            try:
                ps = self._session()
                ps.trust_env = False        # straight to the tailnet IP, never through a proxy
                return self._searxng_get(ps, server.base_url, q, timeout, private=True)
            except (requests.ConnectionError, ConnectionError):
                if self._on_server_down is not None:
                    try:
                        self._on_server_down(server)
                    except Exception:
                        log.exception("web search: on_server_down failed")
                raise
            finally:
                if ps is not None:
                    try:
                        ps.close()
                    except Exception:
                        pass
        run.server = server.name
        return run

    def _searxng_ok(self, base: str) -> bool:
        with self._lock:
            return time.monotonic() >= self._searxng_off.get(base, 0.0)

    def _ddg(self, s, q, timeout):
        r = s.post(DDG_URL, data={"q": q, "kl": "us-en"}, timeout=timeout)
        if is_ddg_block(r.status_code, r.text):
            with self._lock:
                self._ddg_off_until = time.monotonic() + DDG_COOLDOWN_S
            raise RuntimeError("bot check")
        r.raise_for_status()
        return parse_ddg(r.text, self.n)

    def _bing(self, s, q, timeout):
        r = s.get(BING_URL, params={"q": q, "setlang": "en-US", "cc": "US"}, timeout=timeout)
        r.raise_for_status()
        return parse_bing(r.text, self.n)

    def _wikipedia(self, s, q, timeout):
        params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": q, "gsrlimit": 3,
                  "prop": "extracts", "exintro": 1, "explaintext": 1, "exchars": self.page_chars, "redirects": 1}
        r = s.get(WIKI_API, params=params, timeout=timeout)
        r.raise_for_status()
        return parse_wikipedia(r.json(), self.n, self.page_chars)

    def providers(self) -> list[tuple[str, Callable]]:
        out = []
        if self.searxng_url:
            if self._searxng_ok(self.searxng_url):
                out.append(("searxng", self._searxng))
        elif self._discovered is not None:
            try:
                server = self._discovered()
            except Exception:
                server = None
            if server is not None and self._searxng_ok(server.base_url):
                out.append(("searxng", self._tailnet_provider(server)))
        with self._lock:
            ddg_ok = time.monotonic() >= self._ddg_off_until
        if ddg_ok:
            out.append(("duckduckgo", self._ddg))
        out += [("bing", self._bing), ("wikipedia", self._wikipedia)]
        return out

    def search(self, query: str, cancelled: Callable[[], bool] = lambda: False,
               alternatives: tuple = (), deadline: Optional[float] = None) -> SearchOutcome:
        """``alternatives``: other wordings (e.g. the question as spoken) each provider tries before the chain moves
        on, so an off-topic first query does not drop straight to the weaker fallbacks. ``deadline``
        (time.monotonic()): no request starts after it, and each one's timeout ends at it."""
        q = _clean(query)[:200]
        queries = [q] + [a for a in (_clean(x)[:200] for x in alternatives) if a and a.lower() != q.lower()]
        out = SearchOutcome()
        if not q:
            out.error = "empty query"
            return out
        errors = []
        s = None
        try:
            for name, fn in self.providers():
                if cancelled():
                    out.error = "cancelled"
                    return out
                if _left(deadline) < 0.3:
                    errors.append("out of time")
                    break
                out.tried.append(name)
                for qi, qq in enumerate(queries):
                    if qi and (cancelled() or _left(deadline) < 0.3):
                        break
                    t0 = time.perf_counter()
                    try:
                        if s is None:
                            s = self._session()
                        res = fn(s, qq, min(self.timeout_s, _left(deadline)))
                    except Exception as e:      # provider down / bot check: skip its other wordings too
                        # the type only: a requests error message holds the URL, and so the query
                        errors.append(f"{name}: {type(e).__name__}")
                        log.debug("web search: %s failed: %s", name, type(e).__name__)
                        logsetup.text("web search: %s failed: %s", name, e)
                        break
                    ms = int((time.perf_counter() - t0) * 1000)
                    direct = [r for r in res if r.direct]
                    good = direct + relevant([r for r in res if not r.direct], qq)
                    if good:
                        log.debug("web search: %s -> %d results, %d relevant (query %d, %d ms)", name, len(res),
                                  len(good), qi + 1, ms)
                        out.results, out.provider, out.relevant, out.query = good, name, True, qq
                        out.server = getattr(fn, "server", "")
                        return out
                    if res:
                        # off-topic results (e.g. Bing matching one word): kept only as a last resort
                        log.debug("web search: %s -> %d results, none relevant (query %d, %d ms)", name, len(res),
                                  qi + 1, ms)
                        if not out.results:
                            out.results, out.provider, out.query = res, name, qq
                            out.server = getattr(fn, "server", "")
                        errors.append(f"{name}: no relevant results")
                    else:
                        errors.append(f"{name}: no results")
                        log.debug("web search: %s -> no results (query %d, %d ms)", name, qi + 1, ms)
        finally:
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        if not out.results:
            out.error = "; ".join(errors) or "no results"
        return out

    def weather(self, location: str, deadline: Optional[float] = None) -> Optional[Result]:
        """Current conditions + 3-day forecast from wttr.in for ``location`` ("" = wttr.in picks the place from the
        connection's IP address). None on any failure."""
        loc = _clean(location)[:60]
        url = WTTR_URL + quote(loc.replace(" ", "+"), safe="+,")
        s = None
        try:
            timeout = min(self.timeout_s, _left(deadline))
            if timeout < 0.3:
                return None
            s = self._session()
            r = s.get(url, params={"format": "j1"}, timeout=timeout)
            r.raise_for_status()
            place, text = format_wttr(r.json())
            if not text:
                return None
            log.debug("web search: weather lookup ok")
            return Result(title=f"Weather: {loc or place or 'your area'} (wttr.in)",
                          url="https://wttr.in/" + quote(loc.replace(" ", "+"), safe="+,"),
                          snippet=text[:SNIPPET_CHARS], text=text[:self.page_chars])
        except Exception as e:
            log.info("web search: weather lookup failed (%s)", type(e).__name__)
            return None
        finally:
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass

    # ---- page text
    def fetch_text(self, url: str, query: str = "", timeout_s: Optional[float] = None) -> str:
        """Readable text of ``url`` (html / plain text only, size-capped); "" on any failure. Only public hosts are
        fetched, and every redirect hop is checked again."""
        if not _http_url(url) or not _public_host(url):
            return ""
        timeout = self.page_timeout_s if timeout_s is None else max(0.3, min(self.page_timeout_s, timeout_s))
        s = None
        try:
            cur, r = url, None
            for _hop in range(6):       # redirects followed by hand: every hop must be a public host
                if not _http_url(cur) or not _public_host(cur) or not self._host_check(cur):
                    return ""
                if s is None:
                    s = self._session()
                r = s.get(cur, timeout=timeout, stream=True, allow_redirects=False)
                loc = r.headers.get("Location") if r.status_code in (301, 302, 303, 307, 308) else None
                if not loc:
                    break
                r.close()
                cur, r = urljoin(cur, loc), None
            if r is None:
                return ""
            with r:
                if r.status_code >= 400:
                    return ""
                ctype = (r.headers.get("Content-Type") or "").lower()
                if ctype and "html" not in ctype and not ctype.startswith("text/"):
                    return ""
                deadline = time.monotonic() + timeout
                chunks, size = [], 0
                for chunk in r.iter_content(32768):
                    chunks.append(chunk)
                    size += len(chunk)
                    if size >= MAX_PAGE_BYTES or time.monotonic() > deadline:
                        break
                raw = b"".join(chunks)
                enc = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else None
                html = raw.decode(enc or "utf-8", "replace")
            if "html" in ctype or "<html" in html[:2000].lower():
                return extract_text(html, query, self.page_chars)
            return _clean(html)[:self.page_chars]
        except Exception as e:
            log.debug("web search: page fetch failed (%s)", type(e).__name__)
            return ""
        finally:
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass

    def fetch_texts(self, results: list[Result], query: str = "", n_pages: int = 2,
                    budget_s: Optional[float] = None) -> int:
        """Read the pages of the first ``n_pages`` results that have no text yet (direct answers, infoboxes and
        Wikipedia intros already do), in parallel, with one spare in case a page fails (paywall, JS-only). Pages
        not done within ``budget_s`` are skipped (their snippets stay); they are not waited for. Returns how many
        pages were read."""
        todo = [r for r in results if not r.text and r.url]
        if n_pages <= 0 or not todo:
            return 0
        batch = todo[:n_pages + 1]
        ex = ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="web-fetch")
        try:
            futs = [ex.submit(self.fetch_text, r.url, query, budget_s) for r in batch]
            done, _pending = wait(futs, timeout=budget_s, return_when=FIRST_EXCEPTION)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        got = 0
        for r, f in zip(batch, futs):
            if got >= n_pages or f not in done:
                continue
            try:
                t = f.result(timeout=0)
            except Exception:
                t = ""
            if t:
                r.text = t
                got += 1
        return got
