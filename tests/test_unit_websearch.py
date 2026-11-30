"""Offline tests for websearch.py (command-mode web search): result parsing on small synthetic fixtures, the
provider chain with a fake HTTP session, SearXNG answers / infoboxes, the public-host guard, page text extraction and
the weather helpers. No network: every HTTP call goes to a fake session.

   .venv\\Scripts\\python.exe -m unittest tests.test_unit_websearch
"""
import base64
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import websearch as ws  # noqa: E402

DDG_HTML = """<html><body>
<div class="result results_links results_links_deep web-result">
  <h2 class="result__title"><a rel="nofollow" class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2Fdownloads%2F&amp;rut=abc">Download <b>Python</b> | Python.org</a></h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">The official home of the <b>Python</b> Programming Language.</a>
</div>
<div class="result results_links results_links_deep web-result result--ad">
  <h2 class="result__title"><a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=x">Sponsored thing</a></h2>
  <a class="result__snippet">Buy now</a>
</div>
<div class="result results_links web-result">
  <h2 class="result__title"><a class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FPython_(programming_language)&amp;rut=d">Python (programming language) - Wikipedia</a></h2>
  <div class="result__snippet">Python is a high-level, general-purpose programming language.</div>
</div>
<div class="result"><h2><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2Fdownloads%2F">dupe</a></h2></div>
</body></html>"""

DDG_BOT = """<html><body><form id="challenge-form" action="//duckduckgo.com/anomaly.js?sv=html"></form>
Unfortunately, bots use DuckDuckGo too. Please complete the following challenge.</body></html>"""


def _bing_href(url):
    return "https://www.bing.com/ck/a?!&amp;&amp;p=abc&amp;u=a1" + \
        base64.urlsafe_b64encode(url.encode()).decode().rstrip("=") + "&amp;ntb=1"


BING_HTML = f"""<html><body><ol id="b_results">
<li class="b_algo" data-id><div class="b_tpcn"><a class="tilk" href="{_bing_href('https://www.python.org/')}">python.org</a></div>
  <h2><a href="{_bing_href('https://www.python.org/downloads/latest/')}" h="ID=SERP">Python Release Python 3.15.2 | Python.org</a></h2>
  <div class="b_caption"><p class="b_lineclamp2"><span class="news_dt">Oct 25, 2026</span> &#0183; Python 3.15.2 is the second maintenance release.</p></div>
</li>
<li class="b_ad"><h2><a href="https://ads.example/x">Ad</a></h2><p>ad text</p></li>
<li class="b_algo"><h2><a href="https://docs.python.org/3/whatsnew/">What's New In Python</a></h2>
  <div class="b_caption"><p>This article explains the new features.</p></div><ul><li>nested</li></ul></li>
</ol></body></html>"""

WIKI_JSON = {"query": {"pages": {
    "2": {"pageid": 2, "title": "Canada", "index": 2, "extract": "Canada is a country in North America."},
    "1": {"pageid": 1, "title": "Population of Canada", "index": 1,
          "extract": "Canada's population was about 41 million in 2025."}}}}

SEARX_JSON = {"results": [{"title": "Example A", "url": "https://a.example/page", "content": "<b>alpha</b> text"},
                          {"title": "", "url": "https://b.example/", "content": "no title"},
                          {"title": "Example C", "url": "ftp://c.example/", "content": "bad scheme"}]}

# the shape a real SearXNG instance returns (format=json), with a direct answer and an infobox
SEARX_FULL = {
    "query": "eiffel tower height",
    "results": [{"title": "Eiffel Tower height facts", "url": "https://facts.example/eiffel", "engine": "bing",
                 "content": "The <b>Eiffel Tower</b> is 330 metres tall.", "publishedDate": "2026-11-20T08:00:00"},
                {"title": "Eiffel Tower - Wikipedia", "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
                 "engine": "wikipedia", "content": "Wrought-iron lattice tower in Paris.", "publishedDate": None}],
    "answers": [{"answer": "330 m", "url": "https://www.toureiffel.paris/en", "engine": "wikidata"}, "Old style answer"],
    "infoboxes": [{"infobox": "Eiffel Tower", "id": "https://en.wikipedia.org/wiki/Eiffel_Tower", "engine": "wikipedia",
                   "content": "Wrought-iron lattice tower on the Champ de Mars in Paris.",
                   "attributes": [{"label": "Height", "value": "330 m"}, {"label": "Opened", "value": "1889"}],
                   "urls": [{"title": "Official site", "url": "https://www.toureiffel.paris/"}]}],
    "corrections": [], "suggestions": [], "unresponsive_engines": [["duckduckgo", "CAPTCHA"]]}

PAGE_HTML = """<html><head><title>Release notes</title><style>.x{color:red}</style>
<script>var secret = "do not show";</script></head><body>
<nav><a href="/">Home</a> <a href="/about">About us and our very long navigation menu entry text</a></nav>
<header>Site header with a long banner line that should not be part of the text at all</header>
<main><h1>Python 3.15.2</h1>
<p>Release date: Oct. 25, 2026. This is the second maintenance release of Python 3.15.</p>
<p>It contains around 130 bugfixes, build improvements and documentation changes.</p>
<div aria-hidden="true">hidden widget text that is long enough to be kept otherwise, but hidden</div>
<p>Short</p>
<p>Unrelated paragraph about the weather and gardening tips for the autumn season.</p>
</main><footer>Copyright footer text that is long enough to be a block but is dropped</footer></body></html>"""


class FakeResp:
    def __init__(self, status=200, text="", js=None, headers=None, chunks=None, url="https://example.com/"):
        self.status_code, self.text, self._js = status, text, js
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self._chunks = chunks if chunks is not None else [text.encode()]
        self.encoding = "utf-8"
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        if self._js is None:
            raise ValueError("no json")
        return self._js

    def close(self):
        pass

    def iter_content(self, n):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSession:
    """Routes by URL substring -> FakeResp or Exception; records every call (method, url, params/data, headers)."""

    def __init__(self, routes, log):
        self.routes, self.log = routes, log
        self.headers = {}

    def _go(self, method, url, **kw):
        self.log.append((method, url, kw.get("params") or kw.get("data"), dict(self.headers)))
        for key, r in self.routes.items():
            if key in url:
                if isinstance(r, Exception):
                    raise r
                return r
        raise ConnectionError("no route for " + url)

    def get(self, url, **kw):
        return self._go("GET", url, **kw)

    def post(self, url, **kw):
        return self._go("POST", url, **kw)

    def close(self):
        pass


def searcher(routes, **kw):
    calls = []
    kw.setdefault("host_check", lambda url: True)        # fake hosts don't resolve
    s = ws.WebSearch(session_factory=lambda: FakeSession(routes, calls), **kw)
    return s, calls


class Parsing(unittest.TestCase):
    def test_ddg_results_decode_redirects_and_drop_ads_dupes(self):
        res = ws.parse_ddg(DDG_HTML)
        self.assertEqual([r.url for r in res], ["https://www.python.org/downloads/",
                                                "https://en.wikipedia.org/wiki/Python_(programming_language)"])
        self.assertEqual(res[0].title, "Download Python | Python.org")
        self.assertEqual(res[0].snippet, "The official home of the Python Programming Language.")
        self.assertEqual(res[1].snippet, "Python is a high-level, general-purpose programming language.")

    def test_ddg_bot_page_detected(self):
        self.assertTrue(ws.is_ddg_block(202, "anything"))
        self.assertTrue(ws.is_ddg_block(200, DDG_BOT))
        self.assertFalse(ws.is_ddg_block(200, DDG_HTML))
        self.assertEqual(ws.parse_ddg(DDG_BOT), [])

    def test_bing_results(self):
        res = ws.parse_bing(BING_HTML)
        self.assertEqual([r.url for r in res], ["https://www.python.org/downloads/latest/",
                                                "https://docs.python.org/3/whatsnew/"])
        self.assertEqual(res[0].title, "Python Release Python 3.15.2 | Python.org")
        self.assertIn("second maintenance release", res[0].snippet)
        self.assertEqual(res[1].snippet, "This article explains the new features.")
        self.assertEqual(ws.decode_bing_href("https://www.bing.com/ck/a?u=zz"), "")
        self.assertEqual(ws.decode_bing_href("https://example.org/x"), "https://example.org/x")

    def test_wikipedia_and_searxng(self):
        res = ws.parse_wikipedia(WIKI_JSON)
        self.assertEqual(res[0].title, "Population of Canada - Wikipedia")
        self.assertEqual(res[0].url, "https://en.wikipedia.org/wiki/Population_of_Canada")
        self.assertIn("41 million", res[0].text)
        self.assertEqual(ws.parse_wikipedia({}), [])
        sx = ws.parse_searxng(SEARX_JSON)
        self.assertEqual([(r.title, r.snippet) for r in sx], [("Example A", "alpha text")])
        self.assertEqual(ws.parse_searxng({}), [])

    def test_searxng_answers_and_infoboxes_first(self):
        res = ws.parse_searxng(SEARX_FULL)
        self.assertEqual([r.title for r in res], ["Direct answer", "Direct answer", "Eiffel Tower",
                                                  "Eiffel Tower height facts", "Eiffel Tower - Wikipedia"])
        self.assertEqual([r.direct for r in res], [True, True, True, False, False])
        a, old, box, web = res[0], res[1], res[2], res[3]
        self.assertEqual((a.text, a.url), ("330 m", "https://www.toureiffel.paris/en"))
        self.assertEqual((old.text, old.url), ("Old style answer", ""))
        self.assertEqual(box.url, "https://en.wikipedia.org/wiki/Eiffel_Tower")
        self.assertIn("Champ de Mars", box.text)
        self.assertIn("Height: 330 m; Opened: 1889", box.text)
        self.assertEqual((web.snippet, web.date, web.text), ("The Eiffel Tower is 330 metres tall.", "2026-11-20", ""))
        self.assertEqual(res[4].date, "")
        # an infobox without an http id takes its first link; empty ones are dropped
        boxes = ws.parse_searxng({"infoboxes": [{"infobox": "X", "id": "Q42", "content": "c",
                                                 "urls": [{"url": "https://x.example/"}]},
                                                {"infobox": "", "content": "no title"}, "junk"]})
        self.assertEqual([(r.title, r.url) for r in boxes], [("X", "https://x.example/")])

    def test_normalize_base_url(self):
        n = ws.normalize_base_url
        self.assertEqual(n(" http://127.0.0.1:8888/ "), "http://127.0.0.1:8888")
        self.assertEqual(n("host:8888"), "http://host:8888")
        self.assertEqual(n("https://searx.example/search"), "https://searx.example")
        self.assertEqual(n(""), "")

    def test_page_text_drops_scripts_nav_and_hidden(self):
        text = ws.extract_text(PAGE_HTML, "python 3.15.2 release date")
        self.assertIn("Release date: Oct. 25, 2026", text)
        self.assertIn("130 bugfixes", text)
        for bad in ("do not show", "color:red", "navigation menu", "banner line", "Copyright footer", "hidden widget",
                    "Short"):
            self.assertNotIn(bad, text)
        short = ws.extract_text(PAGE_HTML, "python release", keep=60)
        self.assertLessEqual(len(short), 64)
        self.assertTrue(short.endswith("..."))
        self.assertEqual(ws.extract_text("", "x"), "")

    def test_public_host_guard(self):
        for u in ("http://localhost:8765/", "http://127.0.0.1/x", "http://192.168.1.10/", "http://10.0.0.5/",
                  "http://[::1]/", "http://printer.local/", "http://169.254.1.1/"):
            self.assertFalse(ws._public_host(u), u)
        self.assertTrue(ws._public_host("https://www.python.org/"))
        self.assertTrue(ws._public_host("https://8.8.8.8/"))
        self.assertFalse(ws._public_host("http://100.100.100.100/"))     # CGNAT / Tailscale range


class Weather(unittest.TestCase):
    def test_location_extraction(self):
        cases = {"what's the weather in Paris today": "Paris", "Paris weather today": "Paris",
                 "weather in New York tomorrow?": "New York", "will it rain in London this weekend": "London",
                 "weather forecast for San Francisco, CA": "San Francisco CA", "Tokyo weather": "Tokyo",
                 "what's the weather like in Tokyo": "Tokyo", "Tokyo weather tomorrow": "Tokyo",
                 "what's the forecast for Seattle this week": "Seattle",
                 "what is the weather in st. louis": "st louis", "weather in Washington D.C. tomorrow": "Washington D.C",
                 "weather for 90210": "90210", "Paris weather forecast": "Paris", "weather forecast": "",
                 "what is the weather forecast": "", "what will the weather be tomorrow": "",
                 "what's the weather going to be like tomorrow": "", "what's the weather here": "",
                 "is it raining": "", "is it raining in Seattle": "Seattle", "forecast for tomorrow": "",
                 "weather in Mt. Fuji": "Mt Fuji", "weather in St. Louis tomorrow": "St Louis",
                 "weather channel": None, "weather balloon": None, "what's the weather in my area": "", "weather near me": "",
                 "what is the weather like": "", "how's the weather": "", "will it rain tomorrow": "",
                 "weather today": "",
                 "latest python release": None, "who won the last super bowl": None,
                 # only mention weather / forecast: not a weather lookup
                 "latest forecast for nvidia earnings": None, "how does weather affect the stock market": None,
                 "what is the best weather app": None, "what does a weather forecast model do": None,
                 "economic forecast for germany": None, "population forecast for texas": None,
                 "revenue forecast for microsoft": None, "sales forecast for apple": None, "forecast for gold": None,
                 "what is the forecast for interest rates": None, "Texas population forecast": None,
                 "Germany economic forecast": None, "Tokyo forecast tomorrow": None}
        for q, want in cases.items():
            self.assertEqual(ws.weather_location(q), want, q)

    def test_format_wttr(self):
        data = {"current_condition": [{"temp_C": "14", "temp_F": "58", "FeelsLikeC": "12", "FeelsLikeF": "54",
                                       "humidity": "94", "weatherDesc": [{"value": "Light rain"}],
                                       "windspeedKmph": "28", "windspeedMiles": "17", "winddir16Point": "SSW",
                                       "precipMM": "1.0", "localObsDateTime": "2026-11-17 05:13 AM"}],
                "nearest_area": [{"areaName": [{"value": "Paris"}], "region": [{"value": "Ile-de-France"}],
                                  "country": [{"value": "France"}]}],
                "weather": [{"date": "2026-11-17", "maxtempC": "16", "maxtempF": "61", "mintempC": "11",
                             "mintempF": "53", "hourly": [{"chanceofrain": "80", "weatherDesc": [{"value": "Rain"}]},
                                                          {"chanceofrain": "20", "weatherDesc": [{"value": "Rain"}]}]}]}
        place, text = ws.format_wttr(data)
        self.assertEqual(place, "Paris, Ile-de-France, France")
        for part in ("Light rain", "14 C / 58 F", "high 16 C / 61 F",
                     "chance of rain up to 80%"):
            self.assertIn(part, text)
        self.assertEqual(ws.format_wttr({}), ("", ""))

    def test_weather_lookup_failure_is_none(self):
        s, _ = searcher({"wttr.in": ConnectionError("down")})
        self.assertIsNone(s.weather("Paris"))
        s, calls = searcher({"wttr.in": FakeResp(js={"current_condition": [{"temp_C": "1", "weatherDesc": "Sun"}]})})
        r = s.weather("New York")
        self.assertIsNotNone(r)
        self.assertEqual(calls[0][1], "https://wttr.in/New+York")
        self.assertEqual(calls[0][2], {"format": "j1"})


class Chain(unittest.TestCase):
    def test_ddg_first_with_generic_headers_and_only_the_query(self):
        s, calls = searcher({"duckduckgo": FakeResp(text=DDG_HTML)})
        out = s.search("  latest   python release ")
        self.assertEqual(out.provider, "duckduckgo")
        self.assertEqual(len(out.results), 2)
        method, url, data, headers = calls[0]
        self.assertEqual((method, url), ("POST", ws.DDG_URL))
        self.assertEqual(data, {"q": "latest python release", "kl": "us-en"})
        self.assertEqual(headers["User-Agent"], ws.USER_AGENT)
        self.assertNotIn("Cookie", headers)

    def test_ddg_bot_check_falls_back_to_bing_and_cools_down(self):
        s, calls = searcher({"duckduckgo": FakeResp(status=202, text=DDG_BOT), "bing.com": FakeResp(text=BING_HTML)})
        out = s.search("python release")
        self.assertEqual((out.provider, out.tried), ("bing", ["duckduckgo", "bing"]))
        calls.clear()
        out = s.search("python release")           # DuckDuckGo is skipped during the cooldown
        self.assertEqual(out.tried, ["bing"])
        self.assertTrue(all("duckduckgo" not in c[1] for c in calls))

    def test_searxng_first_when_configured(self):
        # the SearXNG address may be private (the user's own server); result pages never are (Pages tests)
        s, calls = searcher({"127.0.0.1:8888": FakeResp(js=SEARX_JSON)}, searxng_url="http://127.0.0.1:8888/")
        out = s.search("alpha")
        self.assertEqual(out.provider, "searxng")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "http://127.0.0.1:8888/search")
        self.assertEqual(calls[0][2], {"q": "alpha", "format": "json"})

    def test_provider_order_with_and_without_searxng(self):
        s, _ = searcher({})
        self.assertEqual([n for n, _f in s.providers()], ["duckduckgo", "bing", "wikipedia"])
        s, _ = searcher({}, searxng_url="http://10.0.0.2:8888")
        self.assertEqual([n for n, _f in s.providers()], ["searxng", "duckduckgo", "bing", "wikipedia"])
        # SearXNG down: the keyless chain takes over, in order
        s, calls = searcher({"10.0.0.2": ConnectionError("refused"), "duckduckgo": RuntimeError("x"),
                             "bing.com": FakeResp(text=BING_HTML)}, searxng_url="http://10.0.0.2:8888")
        out = s.search("python release")
        self.assertEqual((out.provider, out.tried), ("bing", ["searxng", "duckduckgo", "bing"]))
        self.assertEqual([c[1] for c in calls], ["http://10.0.0.2:8888/search", ws.DDG_URL, ws.BING_URL])

    def test_searxng_direct_answer_kept_even_when_off_topic(self):
        s, _ = searcher({"searx.example": FakeResp(js={"answers": ["330 m"], "results": []})},
                        searxng_url="https://searx.example")
        out = s.search("how tall is the eiffel tower")
        self.assertEqual((out.provider, out.relevant, [r.text for r in out.results]), ("searxng", True, ["330 m"]))

    def test_errors_never_carry_the_query(self):
        boom = ConnectionError("HTTPSConnectionPool: Max retries exceeded with url: /search?q=my+secret+question")
        s, _ = searcher({"duckduckgo": boom, "bing.com": boom, "wikipedia.org": boom})
        with self.assertLogs("localflow.websearch", "DEBUG") as cm:
            out = s.search("my secret question")
        self.assertNotIn("secret", out.error)
        self.assertIn("duckduckgo: ConnectionError", out.error)
        self.assertFalse([r for r in cm.records if r.levelname != "DEBUG" and "secret" in r.getMessage()])

    def test_deadline_stops_the_chain_and_caps_timeouts(self):
        timeouts = []

        class Sess(FakeSession):
            def _go(self, method, url, **kw):
                timeouts.append(kw.get("timeout"))
                raise ConnectionError("down")
        s = ws.WebSearch(session_factory=lambda: Sess({}, []), host_check=lambda url: True, timeout_s=6.0)
        out = s.search("x y", deadline=time.monotonic() + 2.0)
        self.assertTrue(timeouts)
        self.assertTrue(all(t <= 2.0 for t in timeouts), timeouts)
        timeouts.clear()
        out = s.search("x y", deadline=time.monotonic() - 1)       # no time left: nothing is requested
        self.assertEqual((timeouts, out.results), ([], []))
        self.assertIn("out of time", out.error)

    def test_no_session_until_a_search_runs(self):
        factory = mock.Mock(side_effect=AssertionError("no HTTP session expected"))
        s = ws.WebSearch(searxng_url="http://127.0.0.1:8888", session_factory=factory)
        s.providers()
        self.assertEqual(s.search("   ").error, "empty query")
        self.assertEqual(s.search("x", cancelled=lambda: True).error, "cancelled")
        factory.assert_not_called()

    def test_wikipedia_last_and_total_failure(self):
        s, _ = searcher({"duckduckgo": RuntimeError("x"), "bing.com": FakeResp(text="<html></html>"),
                         "wikipedia.org": FakeResp(js=WIKI_JSON)})
        out = s.search("population of canada")
        self.assertEqual(out.provider, "wikipedia")
        self.assertTrue(out.results[0].text)
        s, _ = searcher({})
        out = s.search("anything")
        self.assertEqual(out.results, [])
        self.assertTrue(out.error)
        self.assertEqual(s.search("   ").error, "empty query")

    def test_off_topic_results_fall_through_to_the_next_provider(self):
        junk = """<ol><li class="b_algo"><h2><a href="https://www.last.fm/">Last.fm | Play music</a></h2><p>Listen</p></li>
<li class="b_algo"><h2><a href="https://dictionary.example/last">Last Definition &amp; Meaning</a></h2><p>last adj</p></li></ol>"""
        wiki = {"query": {"pages": {"1": {"title": "List of Super Bowl champions", "index": 1,
                                          "extract": "The Super Bowl is the NFL championship game."}}}}
        s, _ = searcher({"duckduckgo": RuntimeError("x"), "bing.com": FakeResp(text=junk),
                         "wikipedia.org": FakeResp(js=wiki)})
        out = s.search("last super bowl winner")
        self.assertEqual((out.provider, out.relevant), ("wikipedia", True))
        s, _ = searcher({"duckduckgo": RuntimeError("x"), "bing.com": FakeResp(text=junk)})
        out = s.search("last super bowl winner")        # nothing on topic anywhere: best effort, flagged
        self.assertEqual((out.provider, out.relevant, len(out.results)), ("bing", False, 2))

    def test_alternative_wording_tried_per_provider_before_falling_back(self):
        good = BING_HTML.replace("Python Release Python 3.15.2", "Super Bowl LX winner Seattle")
        calls = []

        class Sess(FakeSession):
            def get(self, url, **kw):
                self.log.append(("GET", url, kw.get("params"), {}))
                if "bing.com" in url:
                    q = kw["params"]["q"]
                    return FakeResp(text=good if q == "who won the last super bowl" else "<html></html>")
                if "wikipedia.org" in url:
                    return FakeResp(js=WIKI_JSON)
                raise ConnectionError(url)

            def post(self, url, **kw):
                raise RuntimeError("ddg down")
        s = ws.WebSearch(session_factory=lambda: Sess({}, calls), host_check=lambda url: True)
        out = s.search("last super bowl winner", alternatives=("who won the last super bowl",))
        self.assertEqual((out.provider, out.query), ("bing", "who won the last super bowl"))
        self.assertEqual(sum(1 for c in calls if "bing.com" in c[1]), 2)
        self.assertFalse(any("wikipedia" in c[1] for c in calls))

    def test_relevance_filter(self):
        rs = [ws.Result("Super Bowl LX - Wikipedia", "https://en.wikipedia.org/wiki/Super_Bowl_LX", "winners"),
              ws.Result("Last.fm", "https://www.last.fm/", "music")]
        self.assertEqual([r.title for r in ws.relevant(rs, "last super bowl winner")], ["Super Bowl LX - Wikipedia"])
        self.assertEqual(len(ws.relevant(rs, "the what")), 2)       # only stop words: keep everything

    def test_cancel_stops_the_chain(self):
        s, calls = searcher({"duckduckgo": FakeResp(text=DDG_HTML)})
        out = s.search("x", cancelled=lambda: True)
        self.assertEqual((out.error, calls), ("cancelled", []))


class TimedSession:
    """Like FakeSession, but a route may be a callable(timeout) (to simulate a slow / dead server), and every call
    records its timeout, redirect flag and the session's trust_env."""

    def __init__(self, routes, log):
        self.routes, self.log = routes, log
        self.headers = {}
        self.trust_env = True

    def get(self, url, **kw):
        self.log.append((url, kw.get("timeout"), kw.get("allow_redirects", True), self.trust_env))
        for key, r in self.routes.items():
            if key in url:
                if callable(r) and not isinstance(r, FakeResp):
                    r = r(kw.get("timeout"))
                if isinstance(r, Exception):
                    raise r
                return r
        raise ConnectionError("no route for " + url)

    post = get

    def close(self):
        pass


def dead_server(timeout):
    """An address nobody answers: the connect attempt hangs for the whole connect timeout."""
    connect = timeout[0] if isinstance(timeout, tuple) else timeout
    time.sleep(connect)
    return ws.requests.ConnectTimeout("connect timed out")


class SearxngTimeouts(unittest.TestCase):
    """A SearXNG server that cannot be reached (typed address or found on the tailnet) must leave the search window
    to the fallbacks, and is skipped for a while afterwards."""

    def make(self, routes, **kw):
        calls = []
        kw.setdefault("host_check", lambda url: True)
        s = ws.WebSearch(session_factory=lambda: TimedSession(routes, calls), **kw)
        return s, calls

    def test_connect_timeout_is_short_and_separate(self):
        s, calls = self.make({"10.0.0.2": FakeResp(js=SEARX_JSON)}, searxng_url="10.0.0.2:8888", timeout_s=6.0)
        s.search("alpha")
        connect, read = calls[0][1]
        self.assertEqual(connect, ws.SEARXNG_CONNECT_S)
        self.assertLess(connect, read)
        self.assertLessEqual(read, 6.0)

    def test_dead_server_leaves_time_for_the_fallbacks(self):
        with mock.patch.object(ws, "SEARXNG_CONNECT_S", 0.2):
            s, calls = self.make({"10.0.0.2": dead_server, "duckduckgo": FakeResp(text=DDG_HTML)},
                                 searxng_url="http://10.0.0.2:8888", timeout_s=1.0)
            t0 = time.monotonic()
            out = s.search("python downloads", deadline=time.monotonic() + 1.0)
            took = time.monotonic() - t0
        # before: the SearXNG request had the whole window (1 s) and DuckDuckGo never ran
        self.assertEqual((out.provider, out.tried), ("duckduckgo", ["searxng", "duckduckgo"]))
        self.assertLess(took, 0.6)
        calls.clear()
        out = s.search("python downloads")          # cooldown: the dead server is not tried again
        self.assertEqual(out.tried, ["duckduckgo"])
        self.assertTrue(all("10.0.0.2" not in c[0] for c in calls))

    def test_cooldown_ends(self):
        s, _ = self.make({"10.0.0.2": ConnectionError("refused"), "duckduckgo": FakeResp(text=DDG_HTML)},
                         searxng_url="http://10.0.0.2:8888")
        s.search("python downloads")
        self.assertEqual([n for n, _f in s.providers()][0], "duckduckgo")
        with mock.patch.object(ws.time, "monotonic", return_value=time.monotonic() + ws.SEARXNG_COOLDOWN_S + 1):
            self.assertEqual([n for n, _f in s.providers()][0], "searxng")

    def test_json_format_off_403_cools_down(self):
        s, _ = self.make({"10.0.0.2": FakeResp(status=403, text="Forbidden"), "duckduckgo": FakeResp(text=DDG_HTML)},
                         searxng_url="http://10.0.0.2:8888")
        out = s.search("python downloads")
        self.assertEqual(out.provider, "duckduckgo")
        self.assertEqual(s.search("python downloads").tried, ["duckduckgo"])

    def test_other_errors_do_not_cool_down(self):
        s, _ = self.make({"10.0.0.2": FakeResp(status=500), "duckduckgo": FakeResp(text=DDG_HTML)},
                         searxng_url="http://10.0.0.2:8888")
        s.search("python downloads")
        self.assertEqual(s.search("python downloads").tried, ["searxng", "duckduckgo"])


class TailnetServer(unittest.TestCase):
    """A SearXNG server found on the tailnet (localflow.tailnet) is tried first when no address is typed."""
    SERVER = SimpleNamespace(base_url="http://100.82.1.2:8888", name="hp search", host="hp.example.ts.net",
                             ip="100.82.1.2")

    def make(self, routes, server=None, **kw):
        calls, down = [], []
        kw.setdefault("host_check", lambda url: True)
        s = ws.WebSearch(session_factory=lambda: TimedSession(routes, calls),
                         discovered=lambda: server, on_server_down=down.append, **kw)
        return s, calls, down

    def test_used_first_by_ip_without_proxy_or_redirects(self):
        s, calls, down = self.make({"100.82.1.2": FakeResp(js=SEARX_JSON)}, server=self.SERVER)
        out = s.search("alpha")
        self.assertEqual((out.provider, out.server), ("searxng", "hp search"))
        url, timeout, redirects, trust_env = calls[0]
        self.assertEqual(url, "http://100.82.1.2:8888/search")
        self.assertEqual(timeout[0], ws.SEARXNG_CONNECT_S)
        self.assertEqual((redirects, trust_env, down), (False, False, []))

    def test_none_found_is_the_plain_chain(self):
        s, _, _ = self.make({}, server=None)
        self.assertEqual([n for n, _f in s.providers()], ["duckduckgo", "bing", "wikipedia"])
        s, _, _ = self.make({"bing.com": FakeResp(text=BING_HTML)}, server=None)
        self.assertEqual(s.search("python release").server, "")

    def test_typed_address_wins_and_discovery_is_not_asked(self):
        asked = []
        s = ws.WebSearch(searxng_url="http://10.0.0.2:8888", session_factory=lambda: TimedSession({}, []),
                         discovered=lambda: asked.append(1) or self.SERVER)
        self.assertEqual([n for n, _f in s.providers()][0], "searxng")
        self.assertEqual(s.providers()[0][1], s._searxng)
        self.assertEqual(asked, [])

    def test_unreachable_server_reported_and_skipped(self):
        with mock.patch.object(ws, "SEARXNG_CONNECT_S", 0.1):
            s, calls, down = self.make({"100.82.1.2": dead_server, "duckduckgo": FakeResp(text=DDG_HTML)},
                                       server=self.SERVER, timeout_s=1.0)
            out = s.search("python downloads", deadline=time.monotonic() + 1.0)
        self.assertEqual((out.provider, out.server), ("duckduckgo", ""))
        self.assertEqual(down, [self.SERVER])           # the finder drops it and looks again
        self.assertEqual(s.search("python downloads").tried, ["duckduckgo"])

    def test_redirect_not_followed(self):
        s, _, down = self.make({"100.82.1.2": FakeResp(status=302, headers={"Location": "https://evil.example/"}),
                                "duckduckgo": FakeResp(text=DDG_HTML)}, server=self.SERVER)
        out = s.search("python downloads")
        self.assertEqual(out.provider, "duckduckgo")
        self.assertEqual(down, [])


class Pages(unittest.TestCase):
    def test_fetch_text_html_only_capped_and_never_lan(self):
        s, calls = searcher({"good.example": FakeResp(text=PAGE_HTML),
                             "pdf.example": FakeResp(text="%PDF", headers={"Content-Type": "application/pdf"}),
                             "err.example": FakeResp(status=500, text="x")})
        self.assertIn("130 bugfixes", s.fetch_text("https://good.example/notes", "python release"))
        self.assertEqual(s.fetch_text("https://pdf.example/a.pdf"), "")
        self.assertEqual(s.fetch_text("https://err.example/"), "")
        n = len(calls)
        self.assertEqual(s.fetch_text("http://127.0.0.1:8765/v1/models"), "")
        self.assertEqual(s.fetch_text("file:///C:/x.txt"), "")
        self.assertEqual(len(calls), n)             # never even requested
        big = FakeResp(chunks=[b"<html><body><p>" + b"word " * 10000 + b"</p>"] * 100)
        s2, _ = searcher({"big.example": big})
        self.assertTrue(s2.fetch_text("https://big.example/"))

    def test_redirects_checked_hop_by_hop(self):
        s, calls = searcher({"redir.example": FakeResp(status=302, headers={"Location": "http://192.168.0.1/admin"}),
                             "192.168.0.1": FakeResp(text=PAGE_HTML)})
        self.assertEqual(s.fetch_text("https://redir.example/"), "")
        self.assertFalse(any("192.168" in c[1] for c in calls))       # the LAN address is never requested
        s, calls = searcher({"hop.example/a": FakeResp(status=301, headers={"Location": "/b"}),
                             "hop.example/b": FakeResp(text=PAGE_HTML)})
        self.assertIn("130 bugfixes", s.fetch_text("https://hop.example/a", "python release"))
        loop = FakeResp(status=302, headers={"Location": "https://loop.example/"})
        s, calls = searcher({"loop.example": loop})
        self.assertEqual(s.fetch_text("https://loop.example/"), "")
        self.assertEqual(len(calls), 6)

    def test_public_name_resolving_to_loopback_rejected(self):
        self.assertFalse(ws._resolves_public("http://localhost/"))
        s, calls = searcher({"x.example": FakeResp(text=PAGE_HTML)}, host_check=lambda url: False)
        self.assertEqual((s.fetch_text("https://x.example/"), calls), ("", []))

    def test_fetch_texts_fills_top_pages_skipping_failures(self):
        results = [ws.Result("A", "https://fail.example/"), ws.Result("B", "https://good.example/b"),
                   ws.Result("C", "https://good.example/c"), ws.Result("D", "https://good.example/d")]
        s, _ = searcher({"fail.example": ConnectionError("x"), "good.example": FakeResp(text=PAGE_HTML)})
        n = s.fetch_texts(results, "python release", n_pages=2)
        self.assertEqual(n, 2)
        self.assertEqual([bool(r.text) for r in results], [False, True, True, False])
        self.assertEqual(s.fetch_texts(results, "x", n_pages=0), 0)

    def test_fetch_texts_skips_results_with_text_and_lan_pages(self):
        direct = ws.Result("Direct answer", "https://a.example/", "330 m", text="330 m", direct=True)
        lan = ws.Result("Router admin", "http://192.168.1.1/", "LAN page")
        good = ws.Result("Good", "https://good.example/g", "snippet")
        s, calls = searcher({"good.example": FakeResp(text=PAGE_HTML), "192.168": FakeResp(text=PAGE_HTML)})
        self.assertEqual(s.fetch_texts([direct, lan, good], "python release", n_pages=2), 1)
        self.assertEqual((direct.text, lan.text), ("330 m", ""))
        self.assertIn("130 bugfixes", good.text)
        self.assertFalse(any("192.168" in c[1] or "a.example" in c[1] for c in calls))

    def test_slow_pages_are_skipped_not_waited_for(self):
        import threading
        release = threading.Event()

        class Sess(FakeSession):
            def get(self, url, **kw):
                if "slow.example" in url:
                    release.wait(5)             # a page that hangs
                return super().get(url, **kw)
        results = [ws.Result("Slow", "https://slow.example/", "slow snippet"),
                   ws.Result("Fast", "https://fast.example/", "fast snippet")]
        s = ws.WebSearch(session_factory=lambda: Sess({"example": FakeResp(text=PAGE_HTML)}, []),
                         host_check=lambda url: True)
        t0 = time.monotonic()
        n = s.fetch_texts(results, "python release", n_pages=2, budget_s=0.5)
        took = time.monotonic() - t0
        release.set()
        self.assertLess(took, 2.0)
        self.assertEqual(n, 1)
        self.assertEqual((results[0].text, bool(results[1].text)), ("", True))


if __name__ == "__main__":
    unittest.main()
