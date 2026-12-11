"""Offline tests for instance.py: what a second LocalFlow does when one is already running (open its window, or name
the other copy and offer to switch), the "who / show / quit" exchange, and the setup check (switch-copy.ps1 -Check).
The decision tests fake every outside action; the pipe, mutex and PowerShell tests run only on Windows, under a test
instance name (LOCALFLOW_INSTANCE) so they never meet a real LocalFlow."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from localflow import __version__, instance  # noqa: E402
from localflow.paths import PROJECT_DIR  # noqa: E402

OTHER = r"C:\Users\someone\localflow" if os.name == "nt" else "/home/someone/localflow"
ME = {"app": "LocalFlow", "version": "1.7.10", "root": str(PROJECT_DIR), "pid": 1}


def who(version, root, pid=4242):
    return {"app": "LocalFlow", "version": version, "root": root, "pid": pid}


class Names(unittest.TestCase):
    def test_default_names(self):
        with mock.patch.dict(os.environ, {instance.ENV_NAME: ""}):
            self.assertEqual(instance.mutex_name(), "Global\\LocalFlow_SingleInstance_Mutex")   # unchanged name
            self.assertEqual(instance.pipe_name(), "\\\\.\\pipe\\LocalFlow_Instance")

    def test_test_override_is_sanitised(self):
        with mock.patch.dict(os.environ, {instance.ENV_NAME: "t1/..\\x"}):
            self.assertEqual(instance.mutex_name(), "Global\\LocalFlow_t1x_SingleInstance_Mutex")
            self.assertEqual(instance.pipe_name(), "\\\\.\\pipe\\LocalFlow_t1x_Instance")

    def test_test_answer_needs_the_test_name(self):
        with mock.patch.dict(os.environ, {instance.ENV_NAME: "", instance.ENV_TEST_ANSWER: "yes"}):
            self.assertIsNone(instance._test_answer())        # never skips the real message box
        with mock.patch.dict(os.environ, {instance.ENV_NAME: "t", instance.ENV_TEST_ANSWER: "yes"}):
            self.assertEqual(instance._test_answer(), "yes")


class Protocol(unittest.TestCase):
    def test_who_reports_version_folder_and_pid(self):
        r = json.loads(instance.handle_request(b'{"op": "who"}', lambda: None, lambda: None))
        self.assertEqual(r, {"app": "LocalFlow", "version": __version__, "root": str(PROJECT_DIR),
                             "pid": os.getpid()})
        self.assertEqual(instance.parse_identity(r), {"version": __version__, "root": str(PROJECT_DIR),
                                                      "pid": os.getpid()})

    def test_show_and_quit_call_back(self):
        calls = []
        for op in ("show", "quit"):
            out = instance.handle_request(json.dumps({"op": op}).encode(), lambda: calls.append("show"),
                                          lambda: calls.append("quit"))
            self.assertTrue(out.endswith(b"\n"))
            self.assertEqual(json.loads(out), {"ok": True})
        self.assertEqual(calls, ["show", "quit"])

    def test_garbage_is_refused_without_calling_back(self):
        calls = []
        for line in (b"", b"not json", b'["who"]', b'{"op": "format c:"}', b"\xff\xfe"):
            r = json.loads(instance.handle_request(line, lambda: calls.append(1), lambda: calls.append(1)))
            self.assertFalse(r["ok"])
        self.assertEqual(calls, [])

    def test_parse_identity_rejects_other_answers(self):
        for bad in (None, [], {}, {"app": "Other", "version": "1", "root": "x"},
                    {"app": "LocalFlow", "version": 1, "root": "x"}, {"app": "LocalFlow", "version": "1", "root": ""}):
            self.assertIsNone(instance.parse_identity(bad))


class Versions(unittest.TestCase):
    def test_compare_is_numeric(self):
        self.assertEqual(instance.compare_versions("1.7.10", "1.7.9"), 1)
        self.assertEqual(instance.compare_versions("1.7.8", "1.7.10"), -1)
        self.assertEqual(instance.compare_versions("1.7.10", "1.7.10"), 0)

    def test_read_version_and_copy_root(self):
        d = Path(tempfile.mkdtemp())
        (d / "localflow").mkdir()
        (d / "localflow" / "__main__.py").write_text("")
        (d / "localflow" / "__init__.py").write_text('"""x"""\n__version__ = "1.7.2"\nAPP_NAME = "LocalFlow"\n')
        self.assertEqual(instance.read_version(d), "1.7.2")
        self.assertEqual(instance.read_version(d / "nope"), "")
        venv = d / ".venv" / "Scripts" / "pythonw.exe"
        private = d / "python" / "cpython-3.12.11-windows-x86_64-none" / "pythonw.exe"
        self.assertEqual(instance.copy_root_from_exe(str(venv)), str(d))
        self.assertEqual(instance.copy_root_from_exe(str(private)), str(d))
        self.assertIsNone(instance.copy_root_from_exe(str(Path(tempfile.mkdtemp()) / "python.exe")))
        self.assertIsNone(instance.copy_root_from_exe(""))


class Decide(unittest.TestCase):
    def test_same_copy_opens_its_window(self):
        d = instance.decide(ME, instance.parse_identity(who("1.7.10", str(PROJECT_DIR))), [])
        self.assertEqual(d.kind, "show")

    def test_same_folder_other_version_offers_restart(self):
        d = instance.decide(ME, instance.parse_identity(who("1.7.9", str(PROJECT_DIR))), [])
        self.assertEqual((d.kind, d.newer), ("restart", 1))
        text, yes_no = instance.message(d, ME, False)
        self.assertTrue(yes_no)
        self.assertIn("older version", text)
        self.assertIn("1.7.9", text)

    def test_other_copy_older_and_newer(self):
        for ver, newer in (("1.7.2", 1), ("1.8.0", -1), ("1.7.10", 0)):
            d = instance.decide(ME, instance.parse_identity(who(ver, OTHER)), [])
            self.assertEqual((d.kind, d.newer, d.other["answered"]), ("switch", newer, True))
            text, yes_no = instance.message(d, ME, task_moves=False)
            self.assertTrue(yes_no)
            for s in (OTHER, ver, str(PROJECT_DIR), "1.7.10", "Switch to this copy?"):
                self.assertIn(s, text)
            self.assertEqual("newer than this one" in text, newer < 0)
            self.assertNotIn("sign in", text)
        text, _ = instance.message(d, ME, task_moves=True)
        self.assertIn("sign in", text)

    def test_case_and_slashes_do_not_make_another_copy(self):
        if os.name != "nt":
            self.skipTest("Windows folder names")
        d = instance.decide(ME, instance.parse_identity(who("1.7.10", str(PROJECT_DIR).upper() + "\\")), [])
        self.assertEqual(d.kind, "show")

    def test_no_answer_uses_the_process_scan(self):
        d = instance.decide(ME, None, [{"root": OTHER, "version": "1.7.5"}])
        self.assertEqual((d.kind, d.other["root"], d.other["answered"], d.newer), ("switch", OTHER, False, 1))
        # this folder runs LocalFlow too: the lock may be ours, so never offer to stop the other folder
        d = instance.decide(ME, None, [{"root": OTHER, "version": "1.7.5"}, {"root": str(PROJECT_DIR), "version": "x"}])
        self.assertEqual((d.kind, d.candidates), ("ambiguous", [OTHER, str(PROJECT_DIR)]))
        d = instance.decide(ME, None, [{"root": OTHER, "version": "1.7.5"}, {"root": OTHER + "2", "version": ""}])
        self.assertEqual((d.kind, d.candidates), ("ambiguous", [OTHER, OTHER + "2"]))
        self.assertIn(OTHER + "2", instance.message(d, ME, False)[0])
        d = instance.decide(ME, None, [{"root": str(PROJECT_DIR), "version": "1.7.10"}])
        self.assertEqual(d.kind, "same_unanswered")
        self.assertFalse(instance.message(d, ME, False)[1])
        d = instance.decide(ME, None, [])
        self.assertEqual(d.kind, "unknown")
        self.assertFalse(instance.message(d, ME, False)[1])


class AppCommand(unittest.TestCase):
    def test_only_the_app_counts_as_a_running_copy(self):
        for cmd in (r'"C:\lf\.venv\Scripts\pythonw.exe" -m localflow', "pythonw.exe -m localflow --debug",
                    r"C:\lf\python\pythonw.exe  -m  localflow", None):
            self.assertTrue(instance.is_app_command(cmd), cmd)
        for cmd in ("python.exe -m unittest discover -s tests", "python.exe", "python -m localflow.tts_server",
                    "python scripts\\eval_lists.py", "python -c \"import localflow\"", ""):
            self.assertFalse(instance.is_app_command(cmd), cmd)


class FakeWorld:
    """Records what handle_second_instance does; every outside action is faked."""

    def __init__(self, who_reply=None, show_reply=True, found=(), answer=False, task_other=False, task_ours=False,
                 mutex_freed=True, start_ok=True, started=True, move_ok=True):
        self.calls = []
        self.who_reply = who_reply
        self.show_reply = show_reply
        self.found = list(found)
        self.answer = answer
        self.boxes = []
        self.task_other_v = task_other
        self.task_ours_v = task_ours
        self.mutex_freed = mutex_freed
        self.start_ok = start_ok
        self.started_v = started
        self.move_ok = move_ok

    def request(self, op, timeout=3.0):
        self.calls.append(("request", op))
        if op == "who":
            return self.who_reply
        return {"ok": True} if self.show_reply else None

    def actions(self):
        w = self

        def ask(text, yes_no):
            w.boxes.append((text, yes_no))
            return w.answer if yes_no else False
        return instance.Actions(
            request=self.request,
            find=lambda: (self.calls.append(("find",)), self.found)[1],
            ask=ask,
            allow_foreground=lambda pid: self.calls.append(("allow_foreground", pid)),
            task_other=lambda: self.task_other_v,
            task_ours=lambda: self.task_ours_v,
            stop_other=lambda d: self.calls.append(("stop_other", d.other["root"], d.other["answered"])),
            wait_for_mutex=lambda: (self.calls.append(("wait",)), "H" if self.mutex_freed else None)[1],
            release_mutex=lambda h: self.calls.append(("release", h)),
            acquire=lambda: (self.calls.append(("acquire",)), "H2")[1],
            move_task=lambda: (self.calls.append(("move_task",)), self.move_ok)[1],
            start_task=lambda: (self.calls.append(("start_task",)), self.start_ok)[1],
            started=lambda: (self.calls.append(("started",)), self.started_v)[1],
        )


class SecondInstance(unittest.TestCase):
    def test_same_copy_shows_window_quietly(self):
        w = FakeWorld(who_reply=who(__version__, str(PROJECT_DIR), pid=77))
        self.assertIsNone(instance.handle_second_instance(w.actions()))
        self.assertEqual(w.calls, [("request", "who"), ("allow_foreground", 77), ("request", "show")])
        self.assertEqual(w.boxes, [])

    def test_same_copy_that_does_not_show_gets_a_message(self):
        w = FakeWorld(who_reply=who(__version__, str(PROJECT_DIR)), show_reply=False)
        self.assertIsNone(instance.handle_second_instance(w.actions()))
        self.assertEqual(len(w.boxes), 1)
        self.assertFalse(w.boxes[0][1])

    def test_other_copy_no_leaves_it_running(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=False)
        self.assertIsNone(instance.handle_second_instance(w.actions()))
        self.assertIn(OTHER, w.boxes[0][0])
        self.assertTrue(w.boxes[0][1])
        self.assertEqual([c[0] for c in w.calls], ["request"])     # nothing stopped, scan not needed

    def test_switch_moves_task_and_starts_through_it(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=True, task_other=True, task_ours=True)
        self.assertIsNone(instance.handle_second_instance(w.actions()))
        self.assertIn("sign in", w.boxes[0][0])
        self.assertEqual(w.calls[1:], [("stop_other", OTHER, True), ("wait",), ("move_task",), ("release", "H"),
                                       ("start_task",), ("started",)])
        self.assertEqual(len(w.boxes), 1)

    def test_declined_task_move_is_reported(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=True, task_other=True, move_ok=False)
        self.assertEqual(instance.handle_second_instance(w.actions()), "H")
        self.assertEqual(len(w.boxes), 2)
        self.assertIn("switch-copy.ps1", w.boxes[1][0])
        self.assertFalse(w.boxes[1][1])

    def test_task_run_that_starts_nothing_starts_here(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=True, task_ours=True, started=False)
        self.assertEqual(instance.handle_second_instance(w.actions()), "H2")
        self.assertEqual(w.calls[-3:], [("start_task",), ("started",), ("acquire",)])

    def test_switch_without_task_starts_in_this_process(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=True)
        self.assertEqual(instance.handle_second_instance(w.actions()), "H")
        self.assertNotIn(("move_task",), w.calls)
        self.assertNotIn(("start_task",), w.calls)

    def test_switch_when_task_start_fails_starts_here(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=True, task_ours=True, start_ok=False)
        self.assertEqual(instance.handle_second_instance(w.actions()), "H2")
        self.assertEqual(w.calls[-3:], [("release", "H"), ("start_task",), ("acquire",)])

    def test_switch_when_other_copy_does_not_stop(self):
        w = FakeWorld(who_reply=who("1.7.2", OTHER), answer=True, task_other=True, mutex_freed=False)
        self.assertIsNone(instance.handle_second_instance(w.actions()))
        self.assertNotIn(("move_task",), w.calls)
        self.assertEqual(len(w.boxes), 2)
        self.assertFalse(w.boxes[1][1])

    def test_old_copy_without_answer_is_found_and_stopped_by_folder(self):
        w = FakeWorld(who_reply=None, found=[{"root": OTHER, "version": "1.7.5"}], answer=True)
        self.assertEqual(instance.handle_second_instance(w.actions()), "H")
        self.assertIn("1.7.5", w.boxes[0][0])
        self.assertIn(("stop_other", OTHER, False), w.calls)

    def test_no_answer_and_nothing_found(self):
        w = FakeWorld(who_reply=None, answer=True)
        self.assertIsNone(instance.handle_second_instance(w.actions()))
        self.assertEqual(len(w.boxes), 1)
        self.assertFalse(w.boxes[0][1])
        self.assertNotIn("stop_other", [c[0] for c in w.calls])

    def test_test_instance_never_touches_the_real_task_or_scanned_copies(self):
        with mock.patch.dict(os.environ, {instance.ENV_NAME: "t"}), \
                mock.patch("localflow.autostart.task_executable", return_value=OTHER + r"\.venv\pythonw.exe"), \
                mock.patch.object(instance, "_powershell") as ps:
            self.assertFalse(instance.task_runs_other_copy())
            self.assertFalse(instance.task_is_ours())
            instance.stop_other(instance.Decision("switch", {"root": OTHER, "answered": False}))
            ps.assert_not_called()
        with mock.patch.dict(os.environ, {instance.ENV_NAME: ""}), \
                mock.patch("localflow.autostart.task_executable", return_value=OTHER + r"\.venv\pythonw.exe"):
            self.assertTrue(instance.task_runs_other_copy())

    def test_stop_other_never_stops_this_folder(self):
        with mock.patch.dict(os.environ, {instance.ENV_NAME: ""}), \
                mock.patch.object(instance, "_powershell") as ps, mock.patch.object(instance, "request") as rq:
            instance.stop_other(instance.Decision("switch", {"root": str(PROJECT_DIR), "answered": False}))
            instance.stop_other(instance.Decision("switch", {"root": str(PROJECT_DIR.parent), "answered": False}))
            ps.assert_not_called()
            instance.stop_other(instance.Decision("switch", {"root": OTHER, "answered": False}))
            ps.assert_called_once()
            self.assertEqual(ps.call_args[0][1:], ("-Root", OTHER, "-NoOtherCopies"))
            instance.stop_other(instance.Decision("switch", {"root": OTHER, "answered": True}))
            rq.assert_called_once_with("quit")

    def test_wait_started(self):
        clock = iter(range(1000))
        with mock.patch.object(instance.time, "monotonic", lambda: next(clock)):
            self.assertFalse(instance.wait_started(timeout=3, taken=lambda: False, sleep=lambda s: None))
            self.assertTrue(instance.wait_started(timeout=3, taken=lambda: True, sleep=lambda s: None))

    def test_wait_for_mutex_gives_up(self):
        clock = iter(range(1000))
        with mock.patch.object(instance.time, "monotonic", lambda: next(clock)):
            self.assertIsNone(instance.wait_for_mutex(timeout=3, acquire=lambda: None, sleep=lambda s: None))
            self.assertEqual(instance.wait_for_mutex(timeout=3, acquire=lambda: "H", sleep=lambda s: None), "H")


class Ascii(unittest.TestCase):
    def test_shipped_scripts_are_ascii(self):
        files = [*ROOT.glob("scripts/*.ps1"), ROOT / "install.ps1", ROOT / "uninstall.ps1",
                 *ROOT.glob("installer/*.iss"), *ROOT.glob("installer/*.ps1")]
        self.assertIn(ROOT / "scripts" / "switch-copy.ps1", files)
        for f in files:
            data = f.read_bytes()
            self.assertTrue(data.isascii(), f"{f.name} has non-ASCII bytes")


@unittest.skipUnless(os.name == "nt", "named pipes and mutexes are Windows only")
class RealPipe(unittest.TestCase):
    """The real mutex and pipe, under a test instance name."""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {instance.ENV_NAME: "unit" + uuid.uuid4().hex[:10]})
        self.env.start()
        self.addCleanup(self.env.stop)

    def start_server(self):
        self.shown = threading.Event()
        self.quit = threading.Event()
        srv = instance.InstanceServer(on_show=self.shown.set, on_quit=self.quit.set)
        srv.start()
        self.assertTrue(srv.ready.wait(5))
        self.assertEqual(srv.error, "")
        return srv

    def test_mutex_is_single(self):
        self.assertFalse(instance.mutex_taken())
        h = instance.try_acquire_mutex()
        self.assertTrue(h)
        try:
            self.assertTrue(instance.mutex_taken())
            self.assertIsNone(instance.try_acquire_mutex())
        finally:
            instance.release_mutex(h)
        h2 = instance.try_acquire_mutex()
        self.assertTrue(h2)
        instance.release_mutex(h2)

    def test_no_server_means_no_answer_quickly(self):
        t0 = time.monotonic()
        self.assertIsNone(instance.request("who"))
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_who_show_quit_round_trip(self):
        self.start_server()
        self.assertEqual(instance.parse_identity(instance.request("who")),
                         {"version": __version__, "root": str(PROJECT_DIR), "pid": os.getpid()})
        self.assertEqual(instance.request("show"), {"ok": True})
        self.assertTrue(self.shown.wait(2))
        self.assertEqual(instance.request("quit"), {"ok": True})
        self.assertTrue(self.quit.wait(2))
        for _ in range(6):        # more requests than pipe instances: each connection is freed again
            self.assertIsNotNone(instance.request("who"))

    def test_second_server_does_not_take_the_name(self):
        self.start_server()
        srv2 = instance.InstanceServer(on_show=lambda: None, on_quit=lambda: None)
        srv2.start()
        self.assertTrue(srv2.ready.wait(5))
        self.assertIn("could not create", srv2.error)

    def test_powershell_sees_the_running_copy(self):
        """switch-copy.ps1 -Check (what setup runs) names a running copy from another folder and its version."""
        fake = Path(tempfile.mkdtemp()).resolve() / "Other LocalFlow"   # long form: the scripts expand 8.3 names
        fake.mkdir()
        with mock.patch.object(instance, "PROJECT_DIR", fake), mock.patch.object(instance, "__version__", "1.7.2"):
            self.start_server()
            out = Path(tempfile.mkdtemp()) / "report.txt"
            r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                str(ROOT / "scripts" / "switch-copy.ps1"), "-Check", "-Out", str(out)],
                               capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        lines = out.read_text(encoding="utf-8-sig").splitlines()
        self.assertIn(f"running=1.7.2|{fake}", lines)

    def run_check(self, env=None):
        out = Path(tempfile.mkdtemp()) / "report.txt"
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(ROOT / "scripts" / "switch-copy.ps1"), "-Check", "-Out", str(out)],
                           capture_output=True, text=True, timeout=120, env={**os.environ, **(env or {})})
        lines = out.read_text(encoding="utf-8-sig").splitlines() if out.exists() else []
        return r, lines

    def fake_copy(self, version="1.7.2"):
        root = Path(tempfile.mkdtemp()).resolve() / "Old LocalFlow"   # long form, as PROJECT_DIR is in the app
        (root / "localflow").mkdir(parents=True)
        (root / "localflow" / "__main__.py").write_text("")
        (root / "localflow" / "__init__.py").write_text(f'__version__ = "{version}"\n')
        return root

    def test_setup_check_reports_a_task_that_runs_another_copy(self):
        """The issue's main case: the startup task runs the old copy (nothing of it needs to be running)."""
        old = self.fake_copy()
        exe = str(old / ".venv" / "Scripts" / "pythonw.exe")
        r, lines = self.run_check({"LOCALFLOW_TEST_TASK_EXE": exe})
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(f"task={old}", lines)
        self.assertFalse(any(line.startswith(f"running=1.7.2|{old}") for line in lines))
        # the task running this copy is not reported
        r, lines = self.run_check({"LOCALFLOW_TEST_TASK_EXE": str(ROOT / ".venv" / "Scripts" / "pythonw.exe")})
        self.assertFalse(any(line.startswith("task=") for line in lines), lines)

    def test_setup_check_reports_task_and_running_copy(self):
        old = self.fake_copy()
        with mock.patch.object(instance, "PROJECT_DIR", old), mock.patch.object(instance, "__version__", "1.7.2"):
            self.start_server()
            r, lines = self.run_check({"LOCALFLOW_TEST_TASK_EXE": str(old / ".venv" / "Scripts" / "pythonw.exe")})
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(f"task={old}", lines)
        self.assertIn(f"running=1.7.2|{old}", lines)

    def test_stop_ps1_names_the_other_copy(self):
        fake = Path(tempfile.mkdtemp()).resolve() / "Other LocalFlow"   # long form: the scripts expand 8.3 names
        fake.mkdir()
        here = Path(tempfile.mkdtemp())       # a folder with no LocalFlow running: nothing to stop or elevate
        with mock.patch.object(instance, "PROJECT_DIR", fake), mock.patch.object(instance, "__version__", "1.7.2"):
            self.start_server()
            r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                str(ROOT / "scripts" / "stop.ps1"), "-Root", str(here)],
                               capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Another LocalFlow copy is still running (version 1.7.2)", r.stdout)
        self.assertIn(str(fake), r.stdout)


@unittest.skipUnless(os.name == "nt", "named pipes are Windows only")
class AppWiring(unittest.TestCase):
    """The running app's side: a request on the pipe reaches the UI thread as a Qt signal."""

    def test_show_and_quit_reach_the_ui_thread(self):
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QApplication
            from localflow.app import Bridge, LocalFlowApp
        except ImportError as e:
            self.skipTest(f"Qt or app deps missing: {e}")
        qapp = QApplication.instance() or QApplication([])
        env = mock.patch.dict(os.environ, {instance.ENV_NAME: "unit" + uuid.uuid4().hex[:10]})
        env.start()
        self.addCleanup(env.stop)
        fake = mock.Mock()
        fake.bridge = Bridge()
        seen = []
        fake.bridge.instance_show.connect(lambda: seen.append(("show", threading.current_thread() is
                                                               threading.main_thread())), Qt.QueuedConnection)
        fake.bridge.instance_quit.connect(lambda: seen.append(("quit", threading.current_thread() is
                                                               threading.main_thread())), Qt.QueuedConnection)
        LocalFlowApp._start_instance_server(fake)
        self.assertEqual(fake.instance_server.error, "")
        results = {}
        t = threading.Thread(target=lambda: results.update(show=instance.request("show"),
                                                           quit=instance.request("quit")))
        t.start()
        deadline = time.monotonic() + 5
        while len(seen) < 2 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        t.join(5)
        self.assertEqual(results, {"show": {"ok": True}, "quit": {"ok": True}})
        self.assertEqual(seen, [("show", True), ("quit", True)])


class LaunchEntry(unittest.TestCase):
    """scripts/launch.pyw (Start Menu, setup's "Launch LocalFlow")."""

    def load(self):
        import importlib.machinery
        import importlib.util
        loader = importlib.machinery.SourceFileLoader("lf_launch", str(ROOT / "scripts" / "launch.pyw"))
        spec = importlib.util.spec_from_loader("lf_launch", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod

    def run_launch(self, taken, ours):
        mod = self.load()
        with mock.patch.object(instance, "mutex_taken", return_value=taken), \
                mock.patch("localflow.autostart.task_is_ours", return_value=ours), \
                mock.patch.object(mod.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, b"", b"")) as run, \
                mock.patch.object(mod.subprocess, "Popen") as popen:
            mod.main()
        return run, popen

    def test_running_copy_gets_a_second_instance_not_a_task_run(self):
        # the task would ignore the run while it is running, so nothing would happen
        run, popen = self.run_launch(taken=True, ours=True)
        run.assert_not_called()
        popen.assert_called_once()
        self.assertEqual(popen.call_args[0][0][1:], ["-m", "localflow"])

    def test_idle_starts_through_our_task(self):
        run, popen = self.run_launch(taken=False, ours=True)
        self.assertEqual(run.call_args[0][0][:2], ["schtasks", "/Run"])
        popen.assert_not_called()
        run, popen = self.run_launch(taken=False, ours=False)
        run.assert_not_called()
        popen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
