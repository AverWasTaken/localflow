"""One LocalFlow at a time, and telling the user which copy is running.

The first LocalFlow to start owns the single-instance mutex and answers on a local named pipe: "who" (its version,
folder and process id), "show" (open the LocalFlow window) and "quit". A second LocalFlow that finds the mutex taken
asks the running one who it is before it exits:

- same copy (same folder, same version): it asks the running one to open its window and exits quietly;
- another copy (another folder), or an older/newer version of this folder: it shows a message box naming the
  running copy's folder and version and offers to switch (stop that copy, move the startup task here when it runs
  the other copy, start this one);
- no answer (a copy from before the pipe existed, 1.7.9 and older): it looks for LocalFlow processes and names the
  folder they run from when it can.

The pipe is local only (PIPE_REJECT_REMOTE_CLIENTS) and only the signed-in user (and SYSTEM) may open it, elevated or
not: the startup task runs LocalFlow elevated, a Start Menu launch of another copy is not.

LOCALFLOW_INSTANCE (tests only) gives the mutex and the pipe other names, so a test copy never meets the real one;
under it the startup task is never read or changed, and a copy found only by the process scan is never stopped.
LOCALFLOW_INSTANCE_TEST_ANSWER=yes|no (honoured only together with LOCALFLOW_INSTANCE) answers the message box
instead of showing it and prints its text to stderr.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import __version__
from .paths import PROJECT_DIR

ENV_NAME = "LOCALFLOW_INSTANCE"
ENV_TEST_ANSWER = "LOCALFLOW_INSTANCE_TEST_ANSWER"
MAX_MESSAGE = 4096
CREATE_NO_WINDOW = 0x08000000
ERROR_ALREADY_EXISTS = 183


# ------------------------------------------------------------------ names
def _suffix() -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", os.environ.get(ENV_NAME, ""))[:40]


def mutex_name() -> str:
    s = _suffix()
    return f"Global\\LocalFlow_{s}_SingleInstance_Mutex" if s else "Global\\LocalFlow_SingleInstance_Mutex"


def pipe_name() -> str:
    s = _suffix()
    return f"\\\\.\\pipe\\LocalFlow_{s}_Instance" if s else "\\\\.\\pipe\\LocalFlow_Instance"


# ------------------------------------------------------------------ identity and protocol
def identity() -> dict:
    return {"app": "LocalFlow", "version": __version__, "root": str(PROJECT_DIR), "pid": os.getpid()}


def handle_request(line: bytes, on_show: Callable[[], None], on_quit: Callable[[], None]) -> bytes:
    """Answer one request line (UTF-8 JSON {"op": ...}) with one reply line."""
    try:
        req = json.loads(line.decode("utf-8", "replace").strip() or "{}")
        op = req.get("op") if isinstance(req, dict) else None
    except ValueError:
        op = None
    if op == "who":
        reply = identity()
    elif op == "show":
        on_show()
        reply = {"ok": True}
    elif op == "quit":
        on_quit()
        reply = {"ok": True}
    else:
        reply = {"ok": False, "error": "unknown request"}
    return (json.dumps(reply) + "\n").encode("utf-8")


def parse_identity(reply) -> Optional[dict]:
    """A "who" reply as {"version", "root", "pid"}, or None when it is not a LocalFlow answer."""
    if not isinstance(reply, dict) or reply.get("app") != "LocalFlow":
        return None
    ver, root, pid = reply.get("version"), reply.get("root"), reply.get("pid")
    if not isinstance(ver, str) or not isinstance(root, str) or not root:
        return None
    return {"version": ver[:40], "root": root[:1024], "pid": pid if isinstance(pid, int) else 0}


# ------------------------------------------------------------------ copies, versions, decisions
def same_folder(a: str, b: str) -> bool:
    def norm(p: str) -> str:
        return os.path.normcase(os.path.normpath(os.path.abspath(str(p).strip().strip('"')))).rstrip("\\/")
    try:
        return norm(a) == norm(b)
    except Exception:
        return False


def version_key(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:4])


def compare_versions(a: str, b: str) -> int:
    ka, kb = version_key(a), version_key(b)
    return (ka > kb) - (ka < kb)


def read_version(root) -> str:
    """__version__ of the LocalFlow copy in ``root`` ("" when it can't be read)."""
    try:
        text = (Path(root) / "localflow" / "__init__.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    m = re.search(r"""__version__\s*=\s*["']([^"']{1,40})["']""", text)
    return m.group(1) if m else ""


def is_copy_root(p: Path) -> bool:
    return (p / "localflow" / "__main__.py").is_file()


def copy_root_from_exe(exe: str, is_root: Callable[[Path], bool] = is_copy_root, levels: int = 5) -> Optional[str]:
    """The LocalFlow folder a python.exe/pythonw.exe belongs to: <root>\\.venv\\Scripts\\pythonw.exe or the private
    Python in <root>\\python\\cpython-...\\pythonw.exe. None when it is not inside a LocalFlow copy."""
    if not exe:
        return None
    p = Path(exe).parent
    for _ in range(levels):
        if is_root(p):
            return str(p)
        if p.parent == p:
            break
        p = p.parent
    return None


_RUNS_APP = re.compile(r'(?i)(^|\s)-m\s+"?localflow"?(\s|$)')


def is_app_command(cmdline: Optional[str]) -> bool:
    """True for the command line of a running LocalFlow app ("pythonw.exe -m localflow"); also True when the
    command line could not be read, so an old copy we can't look into still counts. A script, REPL or test run with
    the same Python does not count."""
    return cmdline is None or bool(_RUNS_APP.search(cmdline))


@dataclass
class Decision:
    kind: str                 # "show" | "restart" | "switch" | "same_unanswered" | "ambiguous" | "unknown"
    other: Optional[dict] = None          # {"version", "root", "pid", "answered": bool}
    candidates: list = field(default_factory=list)   # roots found by the process scan when there are several
    newer: int = 0            # compare_versions(this copy, running copy): 1 = this one is newer, -1 = older


def decide(me: dict, answer: Optional[dict], found: list) -> Decision:
    """What a second LocalFlow does. ``me`` = identity(); ``answer`` = parse_identity() of the running copy's reply
    (None = no answer); ``found`` = [{"root", "version"}] from the process scan, used only without an answer."""
    if answer is not None:
        other = dict(answer, answered=True)
        newer = compare_versions(me["version"], answer["version"])
        if same_folder(me["root"], answer["root"]):
            return Decision("show" if newer == 0 else "restart", other, newer=newer)
        return Decision("switch", other, newer=newer)
    roots: list[dict] = []
    for f in found:
        if not any(same_folder(f["root"], r["root"]) for r in roots):
            roots.append(f)
    others = [r for r in roots if not same_folder(r["root"], me["root"])]
    if others and len(others) < len(roots):     # this folder runs LocalFlow too: can't tell which holds the lock
        return Decision("ambiguous", candidates=[r["root"] for r in roots])
    if len(others) == 1:
        o = others[0]
        return Decision("switch", {"version": o.get("version", ""), "root": o["root"], "pid": 0, "answered": False},
                        newer=compare_versions(me["version"], o.get("version", "")) if o.get("version") else 0)
    if len(others) > 1:
        return Decision("ambiguous", candidates=[r["root"] for r in others])
    if roots:
        return Decision("same_unanswered", {"version": roots[0].get("version", ""), "root": roots[0]["root"],
                                            "pid": 0, "answered": False})
    return Decision("unknown")


# ------------------------------------------------------------------ message text
def _ver(v: str) -> str:
    return f"version {v}" if v else "unknown version"


def message(d: Decision, me: dict, task_moves: bool) -> tuple[str, bool]:
    """(text, asks_yes_no) for the message box a second LocalFlow shows; ("", False) for "show"."""
    if d.kind == "show":
        return "", False
    o = d.other or {}
    if d.kind == "restart":
        return (f"{'An older' if d.newer > 0 else 'A newer'} version of LocalFlow is still running from this folder."
                f"\n\nRunning now: {_ver(o.get('version', ''))}\nThis copy: {_ver(me['version'])}\nFolder:\n"
                f"{me['root']}\n\nRestart LocalFlow to use this version?"), True
    if d.kind == "switch":
        text = (f"Another copy of LocalFlow is already running.\n\n"
                f"Running now: {_ver(o.get('version', ''))}\n{o.get('root', '')}\n\n"
                f"This copy: {_ver(me['version'])}\n{me['root']}")
        if d.newer < 0:
            text += "\n\nThe running copy is newer than this one."
        if task_moves:
            yes = ("Yes stops the running copy, starts this one, and sets this copy to start when you sign in "
                   "(Windows will ask for admin permission).")
        else:
            yes = "Yes stops the running copy and starts this one."
        return text + "\n\nSwitch to this copy?\n\n" + yes + " No leaves the running copy as it is.", True
    if d.kind == "ambiguous":
        return ("LocalFlow is already running, but it did not respond. Copies of LocalFlow are running from these "
                "folders:\n\n" + "\n".join(d.candidates) +
                "\n\nTo use this copy, quit LocalFlow from its tray icon, then start this one again."), False
    if d.kind == "same_unanswered":
        return ("An older version of LocalFlow is already running from this folder and cannot open its window "
                "automatically.\n\nLook for its icon in the taskbar's notification area, or quit it from there and "
                "start LocalFlow again."), False
    return ("LocalFlow is already running, but it did not respond.\n\nLook for its icon in the taskbar's notification "
            "area. To use this copy instead, quit the running copy from its tray icon, then start this one again."), False


# ------------------------------------------------------------------ Win32 plumbing (Windows only)
def _k32():
    import ctypes
    return ctypes.WinDLL("kernel32", use_last_error=True)


def try_acquire_mutex():
    """The single-instance mutex handle, or None when another LocalFlow holds it."""
    import ctypes
    k32 = _k32()
    k32.CreateMutexW.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k32.CreateMutexW(None, False, mutex_name())
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        if handle:
            k32.CloseHandle(handle)
        return None
    return handle


def mutex_taken() -> bool:
    """True when a LocalFlow holds the single-instance mutex (checked without creating it)."""
    if sys.platform != "win32":
        return False
    import ctypes
    k32 = _k32()
    k32.OpenMutexW.restype = ctypes.c_void_p
    k32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k32.OpenMutexW(0x00100000, False, mutex_name())       # SYNCHRONIZE
    if h:
        k32.CloseHandle(h)
        return True
    return ctypes.get_last_error() == 5      # ERROR_ACCESS_DENIED: it exists (made by an elevated LocalFlow)


def release_mutex(handle) -> None:
    if handle:
        import ctypes
        k32 = _k32()
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(handle)


def request(op: str, timeout: float = 3.0) -> Optional[dict]:
    """Send one request to the running LocalFlow; its JSON reply, or None (no server, busy, no answer in time)."""
    if sys.platform != "win32":
        return None
    out: dict = {}

    def work():
        path = pipe_name()
        deadline = time.monotonic() + timeout
        while True:
            try:
                f = open(path, "r+b", buffering=0)
                break
            except FileNotFoundError:
                return
            except OSError as e:
                if getattr(e, "winerror", 0) == 231 and time.monotonic() < deadline:   # ERROR_PIPE_BUSY
                    time.sleep(0.1)
                    continue
                return
        with f:
            f.write((json.dumps({"op": op}) + "\n").encode("utf-8"))
            data = b""
            try:
                while b"\n" not in data and len(data) < MAX_MESSAGE:
                    chunk = f.read(MAX_MESSAGE)
                    if not chunk:
                        break
                    data += chunk
            except OSError:
                pass
        try:
            out["reply"] = json.loads(data.split(b"\n", 1)[0].decode("utf-8", "replace"))
        except ValueError:
            pass

    t = threading.Thread(target=work, name="instance-client", daemon=True)
    t.start()
    t.join(timeout)
    r = out.get("reply")
    return r if isinstance(r, dict) else None


def _user_sid() -> str:
    import ctypes
    from ctypes import wintypes
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    k32 = _k32()
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.LocalFree.argtypes = [ctypes.c_void_p]
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD)]
    advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    tok = wintypes.HANDLE()
    if not advapi.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(tok)):   # TOKEN_QUERY
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        n = wintypes.DWORD()
        advapi.GetTokenInformation(tok, 1, None, 0, ctypes.byref(n))                     # TokenUser
        buf = ctypes.create_string_buffer(n.value)
        if not advapi.GetTokenInformation(tok, 1, buf, n, ctypes.byref(n)):
            raise ctypes.WinError(ctypes.get_last_error())
        psid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
        s = ctypes.c_void_p()
        if not advapi.ConvertSidToStringSidW(psid, ctypes.byref(s)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.wstring_at(s.value)
        finally:
            k32.LocalFree(s)
    finally:
        k32.CloseHandle(tok)


class InstanceServer(threading.Thread):
    """Answers "who" / "show" / "quit" on the instance pipe. ``on_show`` and ``on_quit`` run on this thread (or a
    connection's thread), so they should only hand the work to the UI thread (a Qt signal)."""

    PIPE_ACCESS_DUPLEX = 0x3
    FILE_FLAG_FIRST_PIPE_INSTANCE = 0x00080000
    PIPE_REJECT_REMOTE_CLIENTS = 0x8
    MAX_INSTANCES = 4

    def __init__(self, on_show: Callable[[], None], on_quit: Callable[[], None]):
        super().__init__(name="instance-pipe", daemon=True)
        self.on_show = on_show
        self.on_quit = on_quit
        self.error = ""
        self.ready = threading.Event()

    def _security(self):
        import ctypes
        from ctypes import wintypes

        class SECURITY_ATTRIBUTES(ctypes.Structure):
            _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                        ("bInheritHandle", wintypes.BOOL)]
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        psd = ctypes.c_void_p()
        sddl = f"D:P(A;;GA;;;SY)(A;;GA;;;{_user_sid()})"     # SYSTEM and this user only, nobody else
        if not advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(psd), None):
            raise ctypes.WinError(ctypes.get_last_error())
        sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), psd, False)
        return sa, psd     # psd stays allocated for the life of the process (one small block)

    def run(self) -> None:
        import ctypes
        from ctypes import wintypes
        k32 = _k32()
        k32.CreateNamedPipeW.restype = wintypes.HANDLE
        k32.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                         wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
        k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        invalid = wintypes.HANDLE(-1).value
        try:
            sa, self._psd = self._security()
        except Exception as e:
            self.error = f"pipe security: {e}"
            self.ready.set()
            return
        first = True
        failures = 0
        while True:
            flags = self.PIPE_ACCESS_DUPLEX | (self.FILE_FLAG_FIRST_PIPE_INSTANCE if first else 0)
            h = k32.CreateNamedPipeW(pipe_name(), flags, self.PIPE_REJECT_REMOTE_CLIENTS, self.MAX_INSTANCES,
                                     MAX_MESSAGE, MAX_MESSAGE, 0, ctypes.byref(sa))
            if h == invalid or not h:
                err = ctypes.get_last_error()
                if first:      # the name is taken (another process made it first): don't fight over it
                    self.error = f"could not create {pipe_name()} (error {err})"
                    self.ready.set()
                    return
                failures += 1
                time.sleep(min(5.0, 0.2 * failures))     # all instances busy, or a passing failure
                continue
            if first:
                first = False
                self.ready.set()
            failures = 0
            ok = k32.ConnectNamedPipe(h, None)
            if not ok and ctypes.get_last_error() != 535:   # ERROR_PIPE_CONNECTED: the client came in first
                k32.CloseHandle(h)
                continue
            threading.Thread(target=self._serve, args=(h,), name="instance-conn", daemon=True).start()

    def _serve(self, h) -> None:
        import ctypes
        from ctypes import wintypes
        k32 = _k32()
        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                 ctypes.c_void_p]
        k32.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                  ctypes.c_void_p]
        k32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
        k32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        try:
            data = b""
            buf = ctypes.create_string_buffer(MAX_MESSAGE)
            n = wintypes.DWORD()
            while b"\n" not in data and len(data) < MAX_MESSAGE:
                if not k32.ReadFile(h, buf, MAX_MESSAGE, ctypes.byref(n), None) or n.value == 0:
                    break
                data += buf.raw[:n.value]
            if data:
                reply = handle_request(data.split(b"\n", 1)[0], self.on_show, self.on_quit)
                k32.WriteFile(h, reply, len(reply), ctypes.byref(n), None)
                k32.FlushFileBuffers(h)
        except Exception:
            pass
        finally:
            k32.DisconnectNamedPipe(h)
            k32.CloseHandle(h)


def find_running_copies() -> list[dict]:
    """LocalFlow copies whose app is running ("python -m localflow", other than this process and its launcher), as
    [{"root", "version"}]. Uses PROCESS_QUERY_LIMITED_INFORMATION, which also works for an elevated process."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes
    k32 = _k32()
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                               ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                                ctypes.POINTER(wintypes.ULONG)]
    ntdll.NtQueryInformationProcess.restype = ctypes.c_long

    class UNICODE_STRING(ctypes.Structure):
        _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT), ("Buffer", ctypes.c_void_p)]

    def command_line(h) -> Optional[str]:
        """ProcessCommandLineInformation (Windows 8.1+, needs only PROCESS_QUERY_LIMITED_INFORMATION)."""
        try:
            buf = ctypes.create_string_buffer(65536)
            n = wintypes.ULONG()
            if ntdll.NtQueryInformationProcess(h, 60, buf, len(buf), ctypes.byref(n)) != 0:
                return None
            us = UNICODE_STRING.from_buffer(buf)
            return ctypes.wstring_at(us.Buffer, us.Length // 2) if us.Buffer else ""
        except Exception:
            return None

    pids = (wintypes.DWORD * 8192)()
    got = wintypes.DWORD()
    if not psapi.EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(got)):
        return []
    skip = {os.getpid(), os.getppid()}
    found: list[dict] = []
    for pid in pids[:got.value // ctypes.sizeof(wintypes.DWORD)]:
        if not pid or pid in skip:
            continue
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            continue
        try:
            size = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(size.value)
            if not k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                continue
            exe = buf.value
            if os.path.basename(exe).lower() not in ("python.exe", "pythonw.exe"):
                continue
            if not is_app_command(command_line(h)):
                continue
        finally:
            k32.CloseHandle(h)
        if os.path.basename(exe).lower() not in ("python.exe", "pythonw.exe"):
            continue
        root = copy_root_from_exe(exe)
        if root and not any(same_folder(root, f["root"]) for f in found):
            found.append({"root": root, "version": read_version(root)})
    return found


# ------------------------------------------------------------------ second instance
def _test_answer() -> Optional[str]:
    if not _suffix():
        return None
    a = os.environ.get(ENV_TEST_ANSWER, "").strip().lower()
    return a if a in ("yes", "no") else None


def message_box(text: str, yes_no: bool) -> bool:
    """Show the message (Yes/No or OK); True for Yes."""
    a = _test_answer()
    if a is not None:
        print(f"[instance] {'YES/NO' if yes_no else 'OK'} box, answered {a}:\n{text}", file=sys.stderr, flush=True)
        return a == "yes"
    import ctypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.MessageBoxW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
    flags = 0x00010000 | 0x00040000              # MB_SETFOREGROUND | MB_TOPMOST
    flags |= (0x4 | 0x20) if yes_no else 0x40    # MB_YESNO | MB_ICONQUESTION, or MB_ICONINFORMATION
    return user32.MessageBoxW(None, text, "LocalFlow", flags) == 6    # IDYES


def allow_foreground(pid: int) -> None:
    """Let the running copy bring its window to the front (this process was just started by the user)."""
    try:
        import ctypes
        ctypes.WinDLL("user32").AllowSetForegroundWindow(int(pid))
    except Exception:
        pass


def task_runs_other_copy() -> bool:
    """True when the "LocalFlow" startup task exists and runs a copy other than this one."""
    if _suffix():       # a test instance leaves the real startup task alone
        return False
    try:
        from . import autostart
        exe = autostart.task_executable()
    except Exception:
        return False
    return bool(exe) and not autostart._is_inside(exe, PROJECT_DIR)


def _powershell(script: Path, *args: str, timeout: int = 180) -> int:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
                           capture_output=True, timeout=timeout, creationflags=CREATE_NO_WINDOW)
        return r.returncode
    except Exception:
        return -1


def stop_other(d: Decision) -> None:
    """Ask the running copy to quit; a copy that did not answer is stopped with this copy's stop.ps1 (which only
    stops processes in that folder, and ends the startup task when it runs that folder). Nothing from the other
    folder is ever run."""
    o = d.other or {}
    if o.get("answered"):
        request("quit")
        return
    root = o.get("root")
    if _suffix():       # a test instance only stops copies that answered on its own (test) pipe
        return
    if root and not same_folder(root, str(PROJECT_DIR)) and not _nested(root, str(PROJECT_DIR)):
        _powershell(PROJECT_DIR / "scripts" / "stop.ps1", "-Root", root, "-NoOtherCopies")


def _nested(a: str, b: str) -> bool:
    """True when one folder lies inside the other (stopping one by folder would also stop the other)."""
    na, nb = (os.path.normcase(os.path.abspath(x)).rstrip("\\/") + os.sep for x in (a, b))
    return na.startswith(nb) or nb.startswith(na)


def wait_for_mutex(timeout: float = 30.0, acquire: Callable = try_acquire_mutex, sleep: Callable = time.sleep):
    deadline = time.monotonic() + timeout
    while True:
        h = acquire()
        if h or time.monotonic() >= deadline:
            return h
        sleep(0.5)


def task_not_moved_text() -> str:
    script = PROJECT_DIR / "scripts" / "switch-copy.ps1"
    return ("This copy of LocalFlow is starting now, but the other copy is still set to start when you sign in (admin "
            "permission may have been declined).\n\nTo fix this, run:\n"
            f'powershell -ExecutionPolicy Bypass -File "{script}"')


def move_task_here() -> bool:
    return _powershell(PROJECT_DIR / "scripts" / "register-task.ps1", "-Force", timeout=600) == 0


def task_is_ours() -> bool:
    if _suffix():
        return False
    try:
        from . import autostart
        return autostart.task_is_ours()
    except Exception:
        return False


def start_through_task() -> bool:
    """Start this copy through the startup task (elevated, no admin prompt), as launch.pyw does."""
    try:
        from . import autostart
        r = subprocess.run(["schtasks", "/Run", "/TN", autostart.TASK_NAME], capture_output=True, timeout=30,
                           creationflags=CREATE_NO_WINDOW)
        return r.returncode == 0
    except Exception:
        return False


def wait_started(timeout: float = 15.0, taken: Callable = mutex_taken, sleep: Callable = time.sleep) -> bool:
    """After "schtasks /Run": True once the started LocalFlow holds the mutex. Task Scheduler drops the run without
    an error while the task still counts as running (the old copy's launcher can outlive it for a moment)."""
    deadline = time.monotonic() + timeout
    while True:
        if taken():
            return True
        if time.monotonic() >= deadline:
            return False
        sleep(0.25)


@dataclass
class Actions:
    """What handle_second_instance does to the outside world (replaced in tests)."""
    request: Callable = request
    find: Callable = find_running_copies
    ask: Callable = message_box
    allow_foreground: Callable = allow_foreground
    task_other: Callable = task_runs_other_copy
    task_ours: Callable = task_is_ours
    stop_other: Callable = stop_other
    wait_for_mutex: Callable = wait_for_mutex
    release_mutex: Callable = release_mutex
    acquire: Callable = try_acquire_mutex
    move_task: Callable = move_task_here
    start_task: Callable = start_through_task
    started: Callable = wait_started


def handle_second_instance(act: Optional[Actions] = None):
    """Called when the mutex is taken. Returns the mutex handle when this process should go on and start LocalFlow
    (the user switched to this copy), else None (exit)."""
    act = act or Actions()
    me = identity()
    answer = parse_identity(act.request("who"))
    found = [] if answer is not None else act.find()
    d = decide(me, answer, found)
    if d.kind == "show":
        if answer.get("pid"):
            act.allow_foreground(answer["pid"])
        if act.request("show") is not None:
            return None
        d = Decision("unknown")     # it answered "who" but not "show": tell the user something
    task_moves = d.kind == "switch" and act.task_other()
    text, yes_no = message(d, me, task_moves)
    if not act.ask(text, yes_no) or not yes_no:
        return None
    act.stop_other(d)
    handle = act.wait_for_mutex()
    if not handle:
        act.ask("The other copy of LocalFlow did not stop. Quit it from its tray icon, then start LocalFlow "
                "again.", False)
        return None
    if task_moves and not act.move_task():
        act.ask(task_not_moved_text(), False)
    if act.task_ours():         # start through the startup task (elevated), as the Start Menu entry does
        act.release_mutex(handle)
        if act.start_task() and act.started():
            return None
        return act.acquire()
    return handle
