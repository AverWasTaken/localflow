"""Speech model files: download, a manifest of what LocalFlow downloaded, and removal after a switch.

LocalFlow keeps one speech model on disk. Switching engines downloads the new model, loads it and only then removes
the files of the old engine, and only files listed in the manifest (``%APPDATA%\\LocalFlow\\speech-models.json``):
the ones LocalFlow downloaded itself. A Whisper model that was already in the shared Hugging Face cache before
LocalFlow wanted it (another app, an older LocalFlow, the user) is never listed, so never removed on its own. A switch
to Parakeet offers to remove such a model too (a checkbox in the confirm dialog, on by default): only the configured
Whisper model and the CPU fallback model, only their ``models--<org>--<name>`` folders (``untracked_whisper``).

- Parakeet: pinned files (``parakeet.FILES``) in ``models/parakeet-tdt-0.6b-v3-int8`` through ``modeldl.download``
  (resumable, size + SHA-256 checked).
- Whisper: faster-whisper's files from the Hugging Face cache, fetched in a child process so a cancel can stop it
  (huggingface_hub resumes the partial file next time). Progress is the size of the repo folder in the cache.

``python -m localflow.sttmodels fetch [--cpu]`` is what install.ps1 runs: it downloads the model of the configured
engine (no config.json yet = a new install = Parakeet; an older config.json without ``stt.engine`` = Whisper).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from . import modeldl, parakeet
from .paths import CONFIG_PATH, DATA_DIR, MODELS_DIR

log = logging.getLogger(__name__)

MANIFEST_PATH = DATA_DIR / "speech-models.json"
ENGINES = ("parakeet", "whisper")
# faster-whisper downloads only these files of a model repo (faster_whisper.utils.download_model)
WHISPER_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
# approximate download sizes (bytes) for the confirm dialog and the progress bar
WHISPER_SIZES = {
    "large-v3-turbo": 1_620_000_000, "turbo": 1_620_000_000, "large-v3": 3_090_000_000,
    "distil-large-v3": 1_510_000_000, "medium.en": 1_530_000_000, "medium": 1_530_000_000,
    "small.en": 484_000_000, "small": 484_000_000, "base.en": 145_000_000, "base": 145_000_000,
    "tiny.en": 75_000_000, "tiny": 75_000_000,
}
_lock = threading.RLock()


def _creationflags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


# ----------------------------------------------------------------------------- names, sizes, places
def label(engine: str, whisper_model: str = "") -> str:
    if engine == "parakeet":
        return parakeet.PARAKEET_LABEL
    return f"Whisper {whisper_model}".strip()


def short_label(engine: str) -> str:
    """Engine name for the pill ("Parakeet" / "Whisper"); tray, Settings and dialogs use ``label``."""
    return "Parakeet" if engine == "parakeet" else "Whisper"


def whisper_repo(name: str) -> str:
    from .stt import MODEL_REPOS
    return MODEL_REPOS.get(name, name)


def hub_cache() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return Path(HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


def repo_dir(repo: str, hub: Optional[Path] = None) -> Path:
    return Path(hub if hub is not None else hub_cache()) / ("models--" + repo.replace("/", "--"))


def download_size(engine: str, whisper_model: str = "") -> int:
    """Bytes still to download for that model (0 when it is on disk)."""
    if engine == "parakeet":
        return parakeet.missing_bytes()
    if whisper_cached(whisper_model):
        return 0
    return WHISPER_SIZES.get(whisper_model, 1_500_000_000)


def disk_size(engine: str, whisper_model: str = "") -> int:
    if engine == "parakeet":
        return parakeet.DOWNLOAD_SIZE
    return WHISPER_SIZES.get(whisper_model, 1_500_000_000)


def fmt_size(n: float) -> str:
    """Bytes -> '670 MB' / '1.6 GB' (decimal, as download sizes are usually given)."""
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1, round(n / 1e6)) if n > 0 else 0} MB"


def whisper_cached(name: str, hub: Optional[Path] = None) -> bool:
    """The model's snapshot (with model.bin) is in the Hugging Face cache."""
    if not name:
        return False
    if os.path.isdir(name):
        return True
    try:
        from huggingface_hub import snapshot_download
        kw = {"cache_dir": str(hub)} if hub is not None else {}
        p = snapshot_download(whisper_repo(name), local_files_only=True, allow_patterns=WHISPER_PATTERNS, **kw)
        return (Path(p) / "model.bin").is_file()
    except Exception:
        return False


def _dir_size(p: Path) -> int:
    """Bytes in a folder. Symlinks are skipped: in the Hugging Face cache the snapshot files link to the blobs."""
    n = 0
    try:
        for root, _dirs, files in os.walk(p):
            for f in files:
                fp = os.path.join(root, f)
                try:
                    if not os.path.islink(fp):
                        n += os.path.getsize(fp)
                except OSError:
                    pass
    except OSError:
        pass
    return n


# ----------------------------------------------------------------------------- manifest
def load_manifest(path: Optional[Path] = None) -> dict:
    p = Path(path) if path is not None else MANIFEST_PATH
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            data["models"] = [e for e in data["models"] if isinstance(e, dict) and e.get("path")]
            return data
        log.warning("speech model manifest %s has an unexpected shape - starting a new one", p)
    except FileNotFoundError:
        pass
    except Exception:
        log.warning("speech model manifest %s could not be read - starting a new one", p, exc_info=True)
    return {"version": 1, "models": []}


def save_manifest(data: dict, path: Optional[Path] = None) -> None:
    p = Path(path) if path is not None else MANIFEST_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, p)


def record(engine: str, name: str, path: Path, kind: str, repo: str = "", manifest: Optional[Path] = None) -> None:
    """Note that LocalFlow downloads (or downloaded) ``path``. ``kind``: "hf" (a repo folder in the Hugging Face
    cache) or "local" (a folder in LocalFlow's models folder). Recording twice keeps one entry."""
    with _lock:
        data = load_manifest(manifest)
        key = os.path.normcase(str(path))
        if any(os.path.normcase(str(e.get("path"))) == key for e in data["models"]):
            return
        data["models"].append({"engine": engine, "name": name, "repo": repo, "path": str(path), "kind": kind,
                               "added": datetime.now().isoformat(timespec="seconds")})
        save_manifest(data, manifest)
        log.info("speech models: recorded %s %s (%s)", engine, name, path)


def entries(engine: Optional[str] = None, manifest: Optional[Path] = None) -> list[dict]:
    data = load_manifest(manifest)
    return [e for e in data["models"] if engine is None or e.get("engine") == engine]


def _forget(path: str, manifest: Optional[Path]) -> None:
    with _lock:
        data = load_manifest(manifest)
        key = os.path.normcase(str(path))
        data["models"] = [e for e in data["models"] if os.path.normcase(str(e.get("path"))) != key]
        save_manifest(data, manifest)


def _safe_target(e: dict, models_dir: Optional[Path]) -> bool:
    """Only folders LocalFlow itself puts models in: a repo folder of the Hugging Face cache named after the recorded
    repo, or the Parakeet folder in LocalFlow's models folder. Anything else is never deleted."""
    p = Path(str(e.get("path")))
    kind = e.get("kind")
    if kind == "hf":
        repo = str(e.get("repo") or "")
        return bool(repo) and p.name == "models--" + repo.replace("/", "--")
    if kind == "local":
        base = Path(models_dir if models_dir is not None else MODELS_DIR)
        try:
            same_parent = os.path.normcase(str(p.parent.resolve())) == os.path.normcase(str(base.resolve()))
        except OSError:
            same_parent = False
        return same_parent and p.name.startswith("parakeet-")
    return False


def remove_downloaded(engine: str, manifest: Optional[Path] = None, models_dir: Optional[Path] = None,
                      keep: tuple = ()) -> list[str]:
    """Delete every model of ``engine`` that the manifest lists (LocalFlow downloaded it); returns what was removed.
    Paths in ``keep`` stay. A folder that can't be deleted now (file in use) stays listed for the next switch."""
    removed = []
    keep_keys = {os.path.normcase(str(k)) for k in keep}
    for e in entries(engine, manifest):
        path = str(e.get("path"))
        if os.path.normcase(path) in keep_keys:
            continue
        if not _safe_target(e, models_dir):
            log.warning("speech models: not removing %s (not a folder LocalFlow downloads into)", path)
            _forget(path, manifest)
            continue
        p = Path(path)
        try:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        except OSError as ex:
            log.warning("speech models: could not remove %s (%s) - kept for the next switch", p, ex)
            continue
        _forget(path, manifest)
        removed.append(path)
        log.info("speech models: removed %s %s (%s)", engine, e.get("name"), path)
    return removed


# ----------------------------------------------------------------------------- Whisper models from before the manifest
def _has_snapshot(d: Path) -> bool:
    try:
        return any((s / "model.bin").is_file() for s in (d / "snapshots").iterdir())
    except OSError:
        return False


def untracked_whisper(names, manifest: Optional[Path] = None, hub: Optional[Path] = None) -> list[dict]:
    """Whisper models among ``names`` (the configured model, the CPU fallback model) that are in the Hugging Face
    cache but not in the manifest: LocalFlow 1.6 and older downloaded them before it kept track (or another app did).
    Returns ``{"name", "repo", "path", "size"}`` per repo folder, in the order of ``names``; ``size`` is what the
    folder really takes on disk. A switch to Parakeet offers to remove them (``remove_untracked_whisper``)."""
    from .stt import MODEL_REPOS
    listed = {os.path.normcase(str(e.get("path"))) for e in entries(None, manifest)}
    out, seen = [], set()
    for name in names:
        name = str(name or "")
        if not name or name not in MODEL_REPOS:
            continue
        repo = MODEL_REPOS[name]
        d = repo_dir(repo, hub)
        key = os.path.normcase(str(d))
        if key in seen or key in listed or not _has_snapshot(d):
            continue
        seen.add(key)
        out.append({"name": name, "repo": repo, "path": str(d), "size": _dir_size(d)})
    return out


def remove_untracked_whisper(found: list[dict], hub: Optional[Path] = None) -> list[str]:
    """Delete the repo folders ``untracked_whisper`` returned, and nothing else: only a ``models--<org>--<name>``
    folder of a known faster-whisper repo directly inside the Hugging Face cache. Returns what was removed."""
    from .stt import MODEL_REPOS
    repos = set(MODEL_REPOS.values())
    base = Path(hub if hub is not None else hub_cache())
    try:
        base_key = os.path.normcase(str(base.resolve()))
    except OSError:
        return []
    removed = []
    for e in found:
        repo, p = str(e.get("repo") or ""), Path(str(e.get("path") or ""))
        try:
            inside = os.path.normcase(str(p.parent.resolve())) == base_key and not p.is_symlink()
        except OSError:
            inside = False
        if repo not in repos or p.name != "models--" + repo.replace("/", "--") or not inside:
            log.warning("speech models: not removing %s (not a Whisper model folder of the Hugging Face cache)", p)
            continue
        if not p.is_dir():
            continue
        try:
            shutil.rmtree(p)
        except OSError as ex:
            log.warning("speech models: could not remove %s (%s)", p, ex)
            continue
        removed.append(str(p))
        log.info("speech models: removed Whisper %s from the Hugging Face cache (%s)", e.get("name"), p)
    return removed


# ----------------------------------------------------------------------------- downloads
def download_parakeet(progress: Optional[Callable[[int, int], None]] = None,
                      cancel: Optional[threading.Event] = None, directory: Optional[Path] = None,
                      manifest: Optional[Path] = None, files=parakeet.FILES,
                      download: Callable = modeldl.download) -> Path:
    """Download the missing Parakeet files (resumable, checked). Raises modeldl.DownloadError /
    DownloadCancelled. ``progress(done, total)`` counts only what was missing."""
    d = Path(directory) if directory is not None else parakeet.model_dir()
    if parakeet.files_present(d, files):
        return d
    record("parakeet", parakeet.PARAKEET_MODEL, d, "local", parakeet.REPO, manifest)
    total = parakeet.missing_bytes(d, files)
    base = 0
    for info in files:
        p = d / info.name
        if p.is_file() and p.stat().st_size == info.size:
            continue
        b = base
        download(info, d, progress=(lambda done, _t, b=b: progress(b + done, total)) if progress else None,
                 cancel=cancel)
        base += info.size
    if progress is not None:
        progress(total, total)
    return d


def ensure_whisper_recorded(name: str, manifest: Optional[Path] = None, hub: Optional[Path] = None) -> None:
    """Called right before faster-whisper downloads a model that is not cached: LocalFlow is the one fetching it."""
    if not name or os.path.isdir(name):
        return
    repo = whisper_repo(name)
    if "/" not in repo:
        return
    record("whisper", name, repo_dir(repo, hub), "hf", repo, manifest)


def download_whisper(name: str, progress: Optional[Callable[[int, int], None]] = None,
                     cancel: Optional[threading.Event] = None, manifest: Optional[Path] = None,
                     hub: Optional[Path] = None, popen=subprocess.Popen, poll_s: float = 0.5) -> None:
    """Fetch a faster-whisper model into the Hugging Face cache in a child process (killed on cancel; the partial
    file is resumed next time). Already cached: returns at once and records nothing."""
    if whisper_cached(name, hub):
        return
    repo = whisper_repo(name)
    if "/" not in repo:
        raise modeldl.DownloadError(f"unknown Whisper model {name!r}")
    target = repo_dir(repo, hub)
    record("whisper", name, target, "hf", repo, manifest)
    total = WHISPER_SIZES.get(name, 1_500_000_000)
    code = ("import sys; from huggingface_hub import snapshot_download as s; "
            "s(sys.argv[1], allow_patterns=sys.argv[2:]" + (", cache_dir=%r" % str(hub) if hub else "") + ")")
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONIOENCODING="utf-8")
    with tempfile.TemporaryFile() as err:
        proc = popen([sys.executable, "-c", code, repo, *WHISPER_PATTERNS], stdout=subprocess.DEVNULL, stderr=err,
                     env=env, creationflags=_creationflags())
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.kill()
                proc.wait()
                raise modeldl.DownloadCancelled("cancelled")
            if progress is not None:
                progress(min(_dir_size(target), total), total)
            if cancel is not None:
                cancel.wait(poll_s)
            else:
                time.sleep(poll_s)
        if proc.returncode != 0:
            err.seek(0)
            tail = err.read().decode("utf-8", "replace").strip().splitlines()[-3:]
            raise modeldl.DownloadError(f"Whisper {name} download failed: {' / '.join(tail) or proc.returncode}")
    if not whisper_cached(name, hub):
        raise modeldl.DownloadError(f"Whisper {name} is not complete in the Hugging Face cache after the download")
    if progress is not None:
        progress(total, total)


def download(engine: str, whisper_model: str = "", progress=None, cancel=None) -> None:
    if engine == "parakeet":
        download_parakeet(progress, cancel)
    else:
        download_whisper(whisper_model, progress, cancel)


# ----------------------------------------------------------------------------- install.ps1 entry point
def configured(path: Path = CONFIG_PATH) -> tuple[str, dict]:
    """(engine, stt section) of config.json as it is on disk, without creating it (same rule as Config)."""
    from .config import DEFAULTS, initial_engine
    user = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            user = json.load(f)
    except FileNotFoundError:
        user = None
    except Exception:
        log.warning("config.json could not be read", exc_info=True)
        user = {}
    st = dict(DEFAULTS["stt"])
    if isinstance(user, dict) and isinstance(user.get("stt"), dict):
        st.update(user["stt"])
    return initial_engine(user), st


def _cli_fetch(cpu: bool) -> int:
    engine, st = configured()
    if engine == "parakeet":
        d = parakeet.model_dir()
        if parakeet.files_present(d):
            print(f"Speech model {parakeet.PARAKEET_LABEL}: ok")
            return 0
        print(f"Downloading the speech model {parakeet.PARAKEET_LABEL} ({fmt_size(parakeet.missing_bytes(d))})")
        last = [-1]

        def prog(done, total):
            pct = int(done * 100 / total) if total else 100
            if pct // 10 != last[0]:
                last[0] = pct // 10
                print(f"  {pct}% ({fmt_size(done)} / {fmt_size(total)})", flush=True)
        download_parakeet(prog)
        print(f"Speech model {parakeet.PARAKEET_LABEL}: ok")
        return 0
    from .stt import MODEL_REPOS
    name = str(st.get("cpu_fallback_model") or "small.en") if cpu else str(st.get("model") or "large-v3-turbo")
    if name not in MODEL_REPOS and not os.path.isdir(name):
        name = "large-v3-turbo" if not cpu else "small.en"
    if whisper_cached(name):
        print(f"Speech model Whisper {name}: ok (already in the Hugging Face cache)")
        return 0
    print(f"Downloading the speech model Whisper {name} (about {fmt_size(WHISPER_SIZES.get(name, 1.5e9))})")
    ensure_whisper_recorded(name)
    from huggingface_hub import snapshot_download
    snapshot_download(whisper_repo(name), allow_patterns=WHISPER_PATTERNS)
    print(f"Speech model Whisper {name}: ok")
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m localflow.sttmodels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the speech model of the configured engine")
    f.add_argument("--cpu", action="store_true", help="no NVIDIA GPU: Whisper installs get the small CPU model")
    sub.add_parser("engine", help="print the configured speech engine")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.cmd == "engine":
        print(configured()[0])
        return 0
    try:
        return _cli_fetch(a.cpu)
    except Exception as e:
        print(f"Speech model download failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
