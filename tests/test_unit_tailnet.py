"""Unit tests for localflow.tailnet: finding a SearXNG server on the user's own Tailscale network. Offline: the
Tailscale CLI, name lookups, routes and HTTP are all faked."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from localflow import tailnet as tn  # noqa: E402

HOSTS = ["hp", "searxng", "search"]
SEARX_CONFIG = {"instance_name": "hp search", "engines": [{"name": "bing"}], "categories": ["general"],
                "version": "2026.11.29", "public_instance": False}


def peer(dns, host="x", online=True, ips=("100.82.1.2", "fd7a:115c:a1e0::1")):
    return {"DNSName": dns, "HostName": host, "Online": online, "TailscaleIPs": list(ips), "OS": "linux"}


def status(*peers, state="Running"):
    return {"BackendState": state, "MagicDNSSuffix": "example.ts.net",
            "Peer": {f"nodekey:{i}": p for i, p in enumerate(peers)}}


class Addresses(unittest.TestCase):
    def test_only_tailscale_ranges(self):
        for ok in ("100.64.0.1", "100.100.10.20", "100.127.255.254", "fd7a:115c:a1e0::ab12:cd34",
                   "[fd7a:115c:a1e0::1]", "::ffff:100.100.1.1"):
            self.assertTrue(tn.in_tailnet(ok), ok)
        for bad in ("192.168.1.20", "10.0.0.5", "172.16.0.9", "127.0.0.1", "8.8.8.8", "100.63.255.255",
                    "100.128.0.1", "fd7a:115c:a1e1::1", "fe80::1", "::1", "2001:db8::1", "hp", "", None):
            self.assertFalse(tn.in_tailnet(bad), bad)

    def test_hosts_and_port_cleaned(self):
        self.assertEqual(tn.clean_hosts(["HP", " searxng ", "hp", "bad host", "-x", "a.b", "", None, "search."]),
                         ["hp", "searxng", "search"])
        self.assertEqual(tn.clean_hosts("hp"), ["hp"])
        self.assertEqual(tn.clean_hosts(None), [])
        self.assertEqual((tn.clean_port("8888"), tn.clean_port(0), tn.clean_port("x"), tn.clean_port(70000)),
                         (8888, 8888, 8888, 8888))

    def test_base_url_brackets_ipv6(self):
        self.assertEqual(tn.base_url("100.82.1.2", 8888), "http://100.82.1.2:8888")
        self.assertEqual(tn.base_url("fd7a:115c:a1e0::1", 8888), "http://[fd7a:115c:a1e0::1]:8888")


class Cli(unittest.TestCase):
    def run_status(self, stdout=b"", rc=0, exc=None):
        calls = []

        def runner(args, **kw):
            calls.append((args, kw))
            if exc:
                raise exc
            return SimpleNamespace(returncode=rc, stdout=stdout, stderr=b"")
        return tn.tailscale_status("C:/ts/tailscale.exe", runner=runner), calls

    def test_runs_status_json_quietly_with_a_timeout(self):
        data, calls = self.run_status(json.dumps(status()).encode())
        self.assertEqual(data["BackendState"], "Running")
        args, kw = calls[0]
        self.assertEqual(args, ["C:/ts/tailscale.exe", "status", "--json"])
        self.assertEqual(kw["timeout"], tn.CLI_TIMEOUT_S)
        self.assertTrue(kw["capture_output"])
        if os.name == "nt":
            self.assertTrue(kw["creationflags"] & 0x08000000)        # CREATE_NO_WINDOW

    def test_failures_are_none(self):
        self.assertIsNone(self.run_status(b"", rc=1)[0])     # tailscaled not running: no JSON on stdout
        self.assertIsNone(self.run_status(b"not json")[0])
        self.assertIsNone(self.run_status(b"[1, 2]")[0])
        self.assertIsNone(self.run_status(exc=subprocess.TimeoutExpired("tailscale", 2))[0])
        self.assertIsNone(self.run_status(exc=FileNotFoundError())[0])

    def test_cli_absent(self):
        runner = mock.Mock(side_effect=AssertionError("not run"))
        self.assertIsNone(tn.tailscale_status("", runner=runner))
        with mock.patch.object(tn, "find_cli", return_value=""):
            self.assertIsNone(tn.tailscale_status(runner=runner))
        runner.assert_not_called()

    def test_find_cli_program_files(self):
        with mock.patch.object(tn.shutil, "which", return_value=None), \
                mock.patch.dict(os.environ, {"ProgramFiles": "C:/PF"}), \
                mock.patch.object(tn.os.path, "isfile", side_effect=lambda p: p.replace("\\", "/") ==
                                  "C:/PF/Tailscale/tailscale.exe"):
            self.assertEqual(tn.find_cli().replace("\\", "/"), "C:/PF/Tailscale/tailscale.exe")
        with mock.patch.object(tn.shutil, "which", return_value="/usr/bin/tailscale"):
            self.assertEqual(tn.find_cli(), "/usr/bin/tailscale")
        with mock.patch.object(tn.shutil, "which", return_value=None), \
                mock.patch.object(tn.os.path, "isfile", return_value=False):
            self.assertEqual(tn.find_cli(), "")


class ParseStatus(unittest.TestCase):
    def test_running_matches_dnsname_label_not_hostname(self):
        st = status(peer("hp.example.ts.net.", host="DESKTOP-ABC123", ips=("fd7a:115c:a1e0::5", "100.82.1.2")),
                    peer("phone.example.ts.net.", host="hp"),          # HostName "hp": must not match
                    peer("search.example.ts.net.", host="localhost", ips=("100.90.1.1",)))
        state, cands = tn.parse_status(st, HOSTS)
        self.assertEqual(state, "running")
        self.assertEqual([(c.label, c.name, c.ips) for c in cands],
                         [("hp", "hp.example.ts.net", ["100.82.1.2", "fd7a:115c:a1e0::5"]),
                          ("search", "search.example.ts.net", ["100.90.1.1"])])

    def test_label_match_is_case_insensitive_and_first_label_only(self):
        st = status(peer("HP.Example.TS.net."), peer("myhp.example.ts.net."), peer("hp-old.example.ts.net."),
                    peer("x.hp.example.ts.net."))
        _state, cands = tn.parse_status(st, HOSTS)
        self.assertEqual([c.name for c in cands], ["hp.example.ts.net"])

    def test_offline_peers_skipped(self):
        st = status(peer("hp.example.ts.net.", online=False), peer("searxng.example.ts.net.", online=None))
        self.assertEqual(tn.parse_status(st, HOSTS), ("running", []))

    def test_order_follows_hosts(self):
        st = status(peer("search.example.ts.net.", ips=("100.90.1.1",)), peer("hp.example.ts.net."))
        self.assertEqual([c.label for c in tn.parse_status(st, HOSTS)[1]], ["hp", "search"])
        self.assertEqual([c.label for c in tn.parse_status(st, ["search", "hp"])[1]], ["search", "hp"])

    def test_not_connected_states_are_down(self):
        for st in ("Stopped", "NeedsLogin", "NeedsMachineAuth", "NoState"):
            self.assertEqual(tn.parse_status(status(peer("hp.example.ts.net."), state=st), HOSTS), ("down", []), st)

    def test_other_states_and_odd_shapes_are_unknown(self):
        self.assertEqual(tn.parse_status(status(state="InUseOtherUser"), HOSTS)[0], "unknown")
        self.assertEqual(tn.parse_status(status(state="Starting"), HOSTS)[0], "unknown")
        for bad in (None, [], "x", {}, {"BackendState": 3}, {"State": "Running"},
                    {"BackendState": "Running", "Peer": []}):
            self.assertEqual(tn.parse_status(bad, HOSTS), ("unknown", []), bad)

    def test_missing_or_renamed_peer_fields_are_skipped(self):
        st = {"BackendState": "Running", "Peer": {
            "a": {"HostName": "hp", "Online": True, "TailscaleIPs": ["100.82.1.2"]},          # no DNSName
            "b": {"DnsName": "hp.example.ts.net.", "Online": True, "TailscaleIPs": ["100.82.1.2"]},
            "c": {"DNSName": "hp.example.ts.net.", "Online": True, "Addrs": ["100.82.1.2"]},   # no TailscaleIPs
            "d": "junk"}}
        self.assertEqual(tn.parse_status(st, HOSTS), ("running", []))

    def test_no_peers(self):
        self.assertEqual(tn.parse_status({"BackendState": "Running", "Peer": None}, HOSTS), ("running", []))
        self.assertEqual(tn.parse_status({"BackendState": "Running"}, HOSTS), ("running", []))


class Probe(unittest.TestCase):
    def session(self, resp=None, exc=None, search_status=400):
        calls = []

        class S:
            def __init__(self):
                self.trust_env = True

            def get(self, url, **kw):
                calls.append((url, kw, self.trust_env))
                if exc:
                    raise exc
                if url.endswith("/search"):
                    return mock.Mock(status_code=search_status)     # 400 {"error": "No query"}: JSON is on
                return resp

            def close(self):
                pass
        return S, calls

    def resp(self, body, status=200):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        r = mock.MagicMock()
        r.status_code = status
        r.iter_content.return_value = [raw]
        r.__enter__.return_value = r
        return r

    def test_accepts_real_searxng_config(self):
        S, calls = self.session(self.resp(SEARX_CONFIG))
        self.assertEqual(tn.probe("100.82.1.2", 8888, session_factory=S), "hp search")
        url, kw, trust_env = calls[0]
        self.assertEqual(url, "http://100.82.1.2:8888/config")
        self.assertEqual(kw["timeout"], (tn.PROBE_CONNECT_S, tn.PROBE_TOTAL_S))
        self.assertFalse(kw["allow_redirects"])
        self.assertFalse(trust_env)         # never through a proxy
        url, kw, trust_env = calls[1]       # JSON format check: no query text
        self.assertEqual((url, kw["params"], kw["allow_redirects"], trust_env),
                         ("http://100.82.1.2:8888/search", {"format": "json"}, False, False))

    def test_json_format_off_is_rejected(self):
        S, calls = self.session(self.resp(SEARX_CONFIG), search_status=403)
        self.assertEqual(tn.probe("100.82.1.2", 8888, session_factory=S), "")
        S, _ = self.session(self.resp(SEARX_CONFIG), search_status=200)
        self.assertEqual(tn.probe("100.82.1.2", 8888, session_factory=S), "hp search")

    def test_rejects_other_responses(self):
        for body, status in ((SEARX_CONFIG, 404), (SEARX_CONFIG, 302), (b"<html>router login</html>", 200),
                             ({"instance_name": "x"}, 200), ({"engines": [], "categories": []}, 200),
                             ({"instance_name": "", "engines": [], "categories": []}, 200),
                             ({"instance_name": "x", "engines": "all", "categories": []}, 200),
                             ([1, 2], 200), (b"", 200)):
            S, _ = self.session(self.resp(body, status))
            self.assertEqual(tn.probe("100.82.1.2", 8888, session_factory=S), "", (body, status))

    def test_connection_errors_and_oversize(self):
        S, _ = self.session(exc=ConnectionError("refused"))
        self.assertEqual(tn.probe("100.82.1.2", 8888, session_factory=S), "")
        big = self.resp(SEARX_CONFIG)
        big.iter_content.return_value = [b"x" * 1_000_000] * 3
        S, _ = self.session(big)
        self.assertEqual(tn.probe("100.82.1.2", 8888, session_factory=S), "")

    def test_never_probes_outside_the_tailnet(self):
        S, calls = self.session(self.resp(SEARX_CONFIG))
        for ip in ("192.168.1.20", "8.8.8.8", "127.0.0.1"):
            self.assertEqual(tn.probe(ip, 8888, session_factory=S), "")
        self.assertEqual(calls, [])

    def test_name_cleaned(self):
        self.assertEqual(tn.searxng_name({**SEARX_CONFIG, "instance_name": "  my\n search "}), "my search")


class Discover(unittest.TestCase):
    def run_discover(self, st, resolved=None, probe_ok=("100.82.1.2",), route_ok=lambda ip: True, hosts=HOSTS,
                     cli="C:/Program Files/Tailscale/tailscale.exe"):
        probes, resolves = [], []

        def probe(ip, port):
            probes.append((ip, port))
            return "hp search" if ip in probe_ok else ""

        def resolve(hosts, port):
            resolves.append(list(hosts))
            return resolved or []
        server = tn.discover(hosts, 8888, status_fn=lambda: st, cli_fn=lambda: cli, resolve_fn=resolve,
                             probe_fn=probe, route_fn=lambda ip, port: route_ok(ip))
        return server, probes, resolves

    def test_found_through_the_cli(self):
        server, probes, resolves = self.run_discover(status(peer("hp.example.ts.net.")))
        self.assertEqual(server, tn.Server("http://100.82.1.2:8888", "hp search", "hp.example.ts.net",
                                           "100.82.1.2", "cli"))
        self.assertEqual((probes, resolves), ([("100.82.1.2", 8888)], []))

    def test_next_address_and_next_host_when_probe_fails(self):
        st = status(peer("hp.example.ts.net.", ips=("100.82.1.2", "fd7a:115c:a1e0::2")),
                    peer("search.example.ts.net.", ips=("100.90.1.1",)))
        server, probes, _ = self.run_discover(st, probe_ok=("100.90.1.1",))
        self.assertEqual(server.host, "search.example.ts.net")
        self.assertEqual([p[0] for p in probes], ["100.82.1.2", "fd7a:115c:a1e0::2", "100.90.1.1"])

    def test_cli_down_means_no_lookup_at_all(self):
        server, probes, resolves = self.run_discover(status(peer("hp.example.ts.net."), state="Stopped"),
                                                     resolved=[tn.Candidate("hp", "hp", ["100.82.1.2"])])
        self.assertEqual((server, probes, resolves), (None, [], []))

    def test_no_tailscale_installed_means_no_lookup(self):
        # 100.64.0.0/10 is also carrier-grade NAT / corporate VPN space: without a Tailscale client, never trust it
        server, probes, resolves = self.run_discover(None, resolved=[tn.Candidate("hp", "hp", ["100.82.1.2"])],
                                                     cli="")
        self.assertEqual((server, probes, resolves), (None, [], []))

    def test_dns_fallback_when_cli_fails_or_odd(self):
        for st in (None, {"weird": True}):
            server, probes, resolves = self.run_discover(st, resolved=[tn.Candidate("hp", "hp", ["100.82.1.2"])])
            self.assertEqual((server.host, server.via, server.base_url), ("hp", "dns", "http://100.82.1.2:8888"))
            self.assertEqual(resolves, [HOSTS])

    def test_lan_and_public_addresses_never_probed(self):
        # a machine called "hp" on the home network / internet (DNS fallback or a bad CLI answer)
        resolved = [tn.Candidate("hp", "hp", ["192.168.1.20", "8.8.8.8", "fe80::1"])]
        server, probes, _ = self.run_discover(None, resolved=resolved, probe_ok=("192.168.1.20", "8.8.8.8"))
        self.assertEqual((server, probes), (None, []))
        st = status(peer("hp.example.ts.net.", ips=("192.168.1.20",)))
        server, probes, _ = self.run_discover(st, probe_ok=("192.168.1.20",))
        self.assertEqual((server, probes), (None, []))

    def test_route_must_go_through_tailscale(self):
        # a 100.64/10 address reached over the LAN (e.g. a carrier-grade NAT range) is not the tailnet
        server, probes, _ = self.run_discover(None, resolved=[tn.Candidate("hp", "hp", ["100.82.1.2"])],
                                              route_ok=lambda ip: False)
        self.assertEqual((server, probes), (None, []))

    def test_no_hosts_no_work(self):
        st_fn = mock.Mock(side_effect=AssertionError("no CLI call"))
        self.assertIsNone(tn.discover([], 8888, status_fn=st_fn))
        st_fn.assert_not_called()

    def test_resolve_candidates_uses_getaddrinfo(self):
        def gai(host, port, fam, typ):
            self.assertEqual((port, typ), (8888, socket.SOCK_STREAM))
            if host == "hp":
                return [(socket.AF_INET6, typ, 6, "", ("fd7a:115c:a1e0::1", port, 0, 0)),
                        (socket.AF_INET, typ, 6, "", ("100.82.1.2", port))]
            raise socket.gaierror("no such host")
        cands = list(tn.resolve_candidates(HOSTS, 8888, resolver=gai))
        self.assertEqual([(c.label, c.ips) for c in cands], [("hp", ["100.82.1.2", "fd7a:115c:a1e0::1"])])

    def test_dns_fallback_stops_at_the_first_server(self):
        looked = []

        def gai(host, port, fam, typ):
            looked.append(host)
            return [(socket.AF_INET, typ, 6, "", ("100.82.1.2", port))]
        server = tn.discover(HOSTS, 8888, status_fn=lambda: None, cli_fn=lambda: "tailscale",
                             resolve_fn=lambda h, p: tn.resolve_candidates(h, p, resolver=gai),
                             probe_fn=lambda ip, port: "hp search", route_fn=lambda ip, port: True)
        self.assertEqual((server.host, looked), ("hp", ["hp"]))      # "searxng" / "search" never looked up

    def test_route_check(self):
        class Sock:
            def __init__(self, local):
                self.local = local

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def connect(self, addr):
                pass

            def getsockname(self):
                return (self.local, 5000)
        with mock.patch.object(tn.socket, "socket", return_value=Sock("100.70.1.1")):
            self.assertTrue(tn.route_via_tailnet("100.82.1.2", 8888))
        with mock.patch.object(tn.socket, "socket", return_value=Sock("192.168.1.10")):
            self.assertFalse(tn.route_via_tailnet("100.82.1.2", 8888))
        with mock.patch.object(tn.socket, "socket", side_effect=OSError("no route")):
            self.assertFalse(tn.route_via_tailnet("100.82.1.2", 8888))


SERVER = tn.Server("http://100.82.1.2:8888", "hp search", "hp.example.ts.net", "100.82.1.2")


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


class Finder(unittest.TestCase):
    def test_off_until_configured_and_never_runs_when_disabled(self):
        fn = mock.Mock(side_effect=AssertionError("no discovery"))
        f = tn.ServerFinder(discover_fn=fn)
        self.assertEqual(f.status(), ("off", None))
        f.configure(False, HOSTS, 8888)
        f.configure(True, [], 8888)             # no valid host names: nothing to look for
        time.sleep(0.05)
        fn.assert_not_called()
        self.assertEqual((f.status(), f.current()), (("off", None), None))

    def test_finds_in_background_and_forgets_when_turned_off(self):
        started = threading.Event()
        release = threading.Event()

        def fn(hosts, port):
            started.set()
            release.wait(2)
            return SERVER
        f = tn.ServerFinder(discover_fn=fn)
        t0 = time.monotonic()
        f.configure(True, HOSTS, 8888)
        self.assertLess(time.monotonic() - t0, 0.5)         # configure never waits for discovery
        self.assertTrue(started.wait(2))
        self.assertEqual((f.status(), f.current()), (("looking", None), None))
        release.set()
        self.assertTrue(wait_for(lambda: f.current() == SERVER))
        self.assertEqual(f.status(), ("found", SERVER))
        f.configure(False)
        self.assertEqual((f.status(), f.current()), (("off", None), None))

    def test_failure_report_drops_server_and_looks_again(self):
        results = [SERVER, None, SERVER]
        calls = []

        def fn(hosts, port):
            calls.append(time.monotonic())
            return results[min(len(calls) - 1, 2)]
        f = tn.ServerFinder(discover_fn=fn, interval_s=60, min_gap_s=0.05)
        f.configure(True, HOSTS, 8888)
        self.assertTrue(wait_for(lambda: f.current() == SERVER))
        f.report_failure(SERVER)
        self.assertIsNone(f.current())              # the next question uses the fallbacks at once
        self.assertTrue(wait_for(lambda: len(calls) >= 2))
        self.assertTrue(wait_for(lambda: f.status()[0] == "none"))
        f.report_failure(None)                      # nothing found yet: look again
        self.assertTrue(wait_for(lambda: f.current() == SERVER))
        self.assertGreaterEqual(calls[1] - calls[0], 0.04)      # not more often than min_gap_s
        f.configure(False)

    def test_stale_failure_report_ignored(self):
        f = tn.ServerFinder(discover_fn=lambda h, p: SERVER, interval_s=60)
        f.configure(True, HOSTS, 8888)
        self.assertTrue(wait_for(lambda: f.current() == SERVER))
        other = tn.Server("http://100.90.1.1:8888", "x", "search", "100.90.1.1")
        f.report_failure(other)
        self.assertEqual(f.current(), SERVER)
        f.configure(False)

    def test_reprobes_on_interval(self):
        calls = []
        f = tn.ServerFinder(discover_fn=lambda h, p: calls.append(1) or SERVER, interval_s=0.05, min_gap_s=0)
        f.configure(True, HOSTS, 8888)
        self.assertTrue(wait_for(lambda: len(calls) >= 3))
        f.configure(False)
        n = len(calls)
        time.sleep(0.2)
        self.assertLessEqual(len(calls), n + 1)

    def test_settings_change_restarts_and_same_settings_do_not(self):
        seen = []
        f = tn.ServerFinder(discover_fn=lambda h, p: seen.append((tuple(h), p)) or None, interval_s=60)
        f.configure(True, HOSTS, 8888)
        self.assertTrue(wait_for(lambda: len(seen) == 1))
        f.configure(True, ["HP", "searxng", "search"], "8888")     # same after cleaning
        time.sleep(0.1)
        self.assertEqual(len(seen), 1)
        f.configure(True, ["search"], 9000)
        self.assertTrue(wait_for(lambda: (("search",), 9000) in seen))
        f.configure(False)

    def test_discovery_exception_is_none(self):
        f = tn.ServerFinder(discover_fn=mock.Mock(side_effect=RuntimeError("boom")), interval_s=60)
        with self.assertLogs(tn.log, "ERROR"):
            f.configure(True, HOSTS, 8888)
            self.assertTrue(wait_for(lambda: f.status()[0] == "none"))
        f.configure(False)


if __name__ == "__main__":
    unittest.main()
