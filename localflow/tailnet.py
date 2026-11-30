"""Find a private SearXNG server on the user's own Tailscale network (command_mode.searxng_discover).

Only used while command_mode.web_search is on and command_mode.searxng_url is empty; the app does not start the
finder otherwise, so nothing here runs and no request is made.

How a server is found (in a background thread, never while a question waits):
  1. ``tailscale status --json`` from the local Tailscale client (PATH or %ProgramFiles%\\Tailscale). Used only when
     its BackendState is "Running". Peers are matched on the first label of their MagicDNS name (``DNSName``), never
     on ``HostName`` (that is the OS host name: "DESKTOP-1A2B3C", "localhost" on phones). Offline peers are skipped.
     A stopped / logged-out client means "not on a tailnet": no server, and no name lookup either.
  2. When the CLI is installed but fails, or its JSON does not have the expected shape (Tailscale says the format
     may change): the candidate short names are resolved with the system resolver (MagicDNS answers them). Without
     a Tailscale client installed there is no lookup at all: a 100.64.0.0/10 answer there could be carrier-grade NAT
     or a corporate VPN (the same range), not a tailnet.
  3. Every address must be a Tailscale address (100.64.0.0/10 or fd7a:115c:a1e0::/48), and this PC's own address
     on the route to it must be one too (the traffic goes through the Tailscale interface). A machine called "hp" on
     a home network or the internet is never used. The probe and later searches connect to that checked IP literal
     (no second name lookup, no proxy, no redirects), so a DNS answer cannot change after the check.
  4. ``GET http://<ip>:<port>/config`` (short timeouts) must return SearXNG's config JSON (``instance_name`` plus
     its engine and category lists), and ``/search?format=json`` with no query must not be refused with 403 (JSON
     format turned off; no question text is sent). Its instance name is shown in Settings.

The address found is kept in memory only (never written to config.json): leaving the tailnet reverts by itself.
Nothing here raises; no question text is ever handled here.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import requests

log = logging.getLogger(__name__)

TAILNET_V4 = ipaddress.ip_network("100.64.0.0/10")
TAILNET_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
DEFAULT_HOSTS = ("hp", "searxng", "search")
DEFAULT_PORT = 8888
CLI_TIMEOUT_S = 2.0
PROBE_CONNECT_S = 1.0
PROBE_TOTAL_S = 1.5
PROBE_MAX_BYTES = 2_000_000     # SearXNG's /config is ~100 KB
REPROBE_S = 10 * 60             # look again this often while web search is on
MIN_GAP_S = 30.0                # after a failed search, look again, but not more often than this
DOWN_STATES = {"Stopped", "NeedsLogin", "NeedsMachineAuth", "NoState"}     # ipn.State: not connected
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


@dataclass
class Candidate:
    label: str                  # the matched host label ("hp")
    name: str                   # full MagicDNS name ("hp.example.ts.net") or the short name (DNS fallback)
    ips: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Server:
    base_url: str               # "http://100.101.102.103:8888": the checked IP literal, never a host name
    name: str                   # SearXNG instance name ("hp search")
    host: str                   # MagicDNS name or short name, for display
    ip: str
    via: str = "cli"            # cli | dns


# ---------------------------------------------------------------------------- address rules
def in_tailnet(addr: str) -> bool:
    """True only for Tailscale's own ranges (IPv4 100.64.0.0/10, IPv6 fd7a:115c:a1e0::/48)."""
    try:
        ip = ipaddress.ip_address(str(addr or "").split("%")[0].strip("[]"))
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip in (TAILNET_V4 if ip.version == 4 else TAILNET_V6)


def route_via_tailnet(ip: str, port: int) -> bool:
    """This PC's own address on the route to ``ip`` is a Tailscale address (UDP connect: no packet is sent)."""
    try:
        fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
        with socket.socket(fam, socket.SOCK_DGRAM) as s:
            s.connect((ip, int(port)))
            local = s.getsockname()[0]
    except OSError:
        return False
    return in_tailnet(local)


def clean_hosts(hosts) -> list[str]:
    """command_mode.searxng_discover_hosts -> valid lower-case host labels, in order, no duplicates."""
    if isinstance(hosts, str):
        hosts = [hosts]
    out = []
    for h in hosts if isinstance(hosts, (list, tuple)) else []:
        h = str(h or "").strip().lower().rstrip(".")
        if _LABEL_RE.match(h) and h not in out:
            out.append(h)
    return out


def clean_port(port) -> int:
    try:
        p = int(port)
    except (TypeError, ValueError):
        return DEFAULT_PORT
    return p if 1 <= p <= 65535 else DEFAULT_PORT


def _ip_order(ips) -> list[str]:
    """IPv4 first, then IPv6; only strings that are IP addresses."""
    v4, v6 = [], []
    for x in ips or []:
        s = str(x or "").strip()
        try:
            ip = ipaddress.ip_address(s.split("%")[0])
        except ValueError:
            continue
        (v4 if ip.version == 4 else v6).append(str(ip))
    return v4 + v6


# ---------------------------------------------------------------------------- Tailscale CLI
def find_cli() -> str:
    """Path of the Tailscale CLI ("" = not installed): PATH first, then %ProgramFiles%\\Tailscale\\tailscale.exe."""
    p = shutil.which("tailscale")
    if p:
        return p
    for env in ("ProgramFiles", "ProgramW6432"):
        base = os.environ.get(env)
        if base:
            exe = os.path.join(base, "Tailscale", "tailscale.exe")
            if os.path.isfile(exe):
                return exe
    return ""


def tailscale_status(cli: Optional[str] = None, runner: Callable = subprocess.run,
                     timeout: float = CLI_TIMEOUT_S) -> Optional[dict]:
    """``tailscale status --json`` as a dict; None when the CLI is missing, fails, times out or prints no JSON."""
    cli = find_cli() if cli is None else cli
    if not cli:
        return None
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        r = runner([cli, "status", "--json"], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, **kw)
        out = r.stdout.decode("utf-8", "replace") if isinstance(r.stdout, bytes) else str(r.stdout or "")
        data = json.loads(out) if out.strip() else None
    except Exception as e:
        log.debug("tailnet: tailscale status failed (%s)", type(e).__name__)
        return None
    return data if isinstance(data, dict) else None


def parse_status(data, hosts) -> tuple[str, list[Candidate]]:
    """-> (state, candidates). state: "running" (candidates are the online peers whose MagicDNS label is in
    ``hosts``, in ``hosts`` order), "down" (the client is stopped / logged out: not on a tailnet) or "unknown" (not
    the JSON shape we expect, or a state such as InUseOtherUser where this user sees no peers: the caller falls back
    to name lookups, which still pass every address check)."""
    hosts = clean_hosts(hosts)
    if not isinstance(data, dict) or not isinstance(data.get("BackendState"), str):
        return "unknown", []
    if data["BackendState"] in DOWN_STATES:
        return "down", []
    if data["BackendState"] != "Running":
        return "unknown", []
    peers = data.get("Peer")
    if peers is None:
        peers = {}
    if not isinstance(peers, dict):
        return "unknown", []
    found: dict[str, Candidate] = {}
    for p in peers.values():
        if not isinstance(p, dict):
            continue
        dns = p.get("DNSName")
        if not isinstance(dns, str) or not dns.strip(".") or p.get("Online") is not True:
            continue
        name = dns.strip().rstrip(".").lower()
        label = name.split(".", 1)[0]
        ips = p.get("TailscaleIPs")
        if label in hosts and label not in found and isinstance(ips, list):
            found[label] = Candidate(label, name, _ip_order(ips))
    return "running", [found[h] for h in hosts if h in found]


def resolve_candidates(hosts, port: int, resolver: Callable = socket.getaddrinfo) -> Iterator[Candidate]:
    """DNS fallback: the addresses each short name resolves to (MagicDNS answers them on a tailnet). Lazy, one name
    at a time: a name that does not exist can take seconds to fail, so later names are only looked up when the
    earlier ones gave no server."""
    for h in clean_hosts(hosts):
        try:
            infos = resolver(h, port, 0, socket.SOCK_STREAM)
        except Exception:
            continue
        ips = _ip_order(str(i[4][0]) for i in infos if i and len(i) > 4 and i[4])
        if ips:
            yield Candidate(h, h, list(dict.fromkeys(ips)))


# ---------------------------------------------------------------------------- the probe
def base_url(ip: str, port: int) -> str:
    return f"http://[{ip}]:{port}" if ":" in ip else f"http://{ip}:{port}"


def searxng_name(data) -> str:
    """SearXNG ``/config`` JSON -> its instance name; "" when the JSON is not SearXNG's config."""
    if not isinstance(data, dict):
        return ""
    name = data.get("instance_name")
    if not isinstance(name, str) or not name.strip():
        return ""
    if not isinstance(data.get("engines"), list) or not isinstance(data.get("categories"), list):
        return ""
    return re.sub(r"\s+", " ", name).strip()[:60]


def plain_session(factory: Callable[[], requests.Session] = requests.Session) -> requests.Session:
    """A session that ignores proxy settings (env vars / Windows Internet settings): the request must go straight to
    the checked tailnet IP."""
    s = factory()
    try:
        s.trust_env = False
    except Exception:
        pass
    return s


def probe(ip: str, port: int, session_factory: Callable[[], requests.Session] = requests.Session) -> str:
    """Instance name of the SearXNG server at ``ip``:``port`` ("" = none, or not SearXNG). Short timeouts, no
    redirects, size-capped; ``ip`` must already be a checked Tailscale address."""
    if not in_tailnet(ip):
        return ""
    s = None
    try:
        s = plain_session(session_factory)
        deadline = time.monotonic() + PROBE_TOTAL_S
        r = s.get(base_url(ip, port) + "/config", timeout=(PROBE_CONNECT_S, PROBE_TOTAL_S), stream=True,
                  allow_redirects=False, headers={"Accept": "application/json"})
        with r:
            if r.status_code != 200:
                return ""
            chunks, size = [], 0
            for chunk in r.iter_content(32768):
                chunks.append(chunk)
                size += len(chunk)
                if size > PROBE_MAX_BYTES or time.monotonic() > deadline:
                    return ""
            data = json.loads(b"".join(chunks).decode("utf-8", "replace"))
        name = searxng_name(data)
        if not name:
            return ""
        # JSON search turned off -> SearXNG answers 403 before it looks at the (missing) query; on -> 400 "No query"
        r = s.get(base_url(ip, port) + "/search", params={"format": "json"}, timeout=(PROBE_CONNECT_S, PROBE_TOTAL_S),
                  allow_redirects=False, headers={"Accept": "application/json"})
        r.close()
        if r.status_code == 403:
            log.info("tailnet: SearXNG %r on %s has the JSON format turned off; not used", name, ip)
            return ""
        return name
    except Exception as e:
        log.debug("tailnet: probe of %s failed (%s)", ip, type(e).__name__)
        return ""
    finally:
        if s is not None:
            try:
                s.close()
            except Exception:
                pass


def discover(hosts, port: int, status_fn: Callable[[], Optional[dict]] = tailscale_status,
             cli_fn: Callable[[], str] = find_cli, resolve_fn: Callable = resolve_candidates, probe_fn: Callable[[str, int], str] = probe,
             route_fn: Callable[[str, int], bool] = route_via_tailnet) -> Optional[Server]:
    """One discovery pass (blocking, a few seconds at most): the first candidate host, in ``hosts`` order, that
    passes every check in the module docstring. None when there is none."""
    hosts, port = clean_hosts(hosts), clean_port(port)
    if not hosts:
        return None
    state, cands = parse_status(status_fn(), hosts)
    via = "cli"
    if state == "down":
        log.info("tailnet: Tailscale is not connected; no private search server")
        return None
    if state == "unknown":
        if not cli_fn():
            log.info("tailnet: Tailscale is not installed; no private search server")
            return None
        via = "dns"
        cands = resolve_fn(hosts, port)
    n = 0
    for c in cands:
        n += 1
        for ip in c.ips:
            if not in_tailnet(ip):
                log.debug("tailnet: %s -> %s is not a Tailscale address, skipped", c.label, ip)
                continue
            if not route_fn(ip, port):
                log.debug("tailnet: %s -> %s is not routed through Tailscale, skipped", c.label, ip)
                continue
            name = probe_fn(ip, port)
            if name:
                log.info("tailnet: SearXNG %r found on %s (via %s)", name, c.name, via)
                return Server(base_url(ip, port), name, c.name, ip, via)
    log.info("tailnet: no SearXNG server found (via %s, %d candidates)", via, n)
    return None


# ---------------------------------------------------------------------------- background finder
class ServerFinder:
    """Keeps the result of discovery up to date in a background thread. ``current()`` never blocks: a question uses
    whatever is known at that moment. ``configure(False, ...)`` stops it and forgets the server."""

    def __init__(self, discover_fn: Callable[..., Optional[Server]] = discover, interval_s: float = REPROBE_S,
                 min_gap_s: float = MIN_GAP_S):
        self._discover = discover_fn
        self.interval_s = float(interval_s)
        self.min_gap_s = float(min_gap_s)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._gen = 0
        self._settings: Optional[tuple] = None
        self._server: Optional[Server] = None
        self._state = "off"         # off | looking | found | none
        self._thread: Optional[threading.Thread] = None

    def configure(self, enabled: bool, hosts=DEFAULT_HOSTS, port: int = DEFAULT_PORT) -> None:
        settings = (tuple(clean_hosts(hosts)), clean_port(port))
        with self._lock:
            if not enabled or not settings[0]:
                if self._state != "off":
                    log.info("tailnet: discovery off")
                self._gen += 1
                self._settings, self._server, self._state = None, None, "off"
                self._wake.set()
                return
            if settings == self._settings and self._thread is not None and self._thread.is_alive():
                return
            self._gen += 1
            gen = self._gen
            self._settings, self._server, self._state = settings, None, "looking"
            self._wake.set()                # an older thread (other settings) wakes up and exits
            self._wake = threading.Event()
            t = threading.Thread(target=self._run, args=(gen, settings, self._wake), name="tailnet-search",
                                 daemon=True)
            self._thread = t
        t.start()

    def current(self) -> Optional[Server]:
        with self._lock:
            return self._server

    def status(self) -> tuple[str, Optional[Server]]:
        with self._lock:
            return self._state, self._server

    def report_failure(self, server: Optional[Server] = None) -> None:
        """A search to the found server failed to connect: stop using it and look again soon."""
        with self._lock:
            if self._state == "off" or (server is not None and self._server != server):
                return
            self._server, self._state = None, "looking"
            self._wake.set()

    def _run(self, gen: int, settings: tuple, wake: threading.Event) -> None:
        last = 0.0
        while True:
            with self._lock:
                if gen != self._gen:
                    return
            try:
                server = self._discover(list(settings[0]), settings[1])
            except Exception:
                log.exception("tailnet: discovery failed")
                server = None
            last = time.monotonic()
            with self._lock:
                if gen != self._gen:
                    return
                self._server, self._state = server, ("found" if server else "none")
            wake.wait(self.interval_s)
            with self._lock:
                if gen != self._gen:
                    return
                wake.clear()
            gap = self.min_gap_s - (time.monotonic() - last)
            if gap > 0:
                time.sleep(gap)
