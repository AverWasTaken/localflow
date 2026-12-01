"""What LocalFlow tells the user about config.json trouble (Config.status()): the tray message and the banner in
the LocalFlow window. Text only, no Qt, so it can be tested on its own.

status = {"broken": None | {path, backup, reason, line, col, defaults, unreadable, hash}, "save_error": None | str}
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def _name(path: Optional[str]) -> str:
    return Path(path).name if path else ""


def _where(b: dict) -> str:
    return f"line {b['line']}, column {b['col']}" if b.get("line") else ""


def tray_broken(b: dict) -> tuple[str, str]:
    """(title, body) of the tray message when config.json does not parse (or could not be read at start).
    Windows cuts a tray message off after about 250 characters: keep the body short."""
    name = _name(b.get("path"))
    if b.get("unreadable"):
        return (f"Couldn't read {name}",
                f"LocalFlow is using default settings and won't overwrite {name}. Click for details.")
    where = _where(b)
    using = "default settings" if b.get("defaults") else "your last working settings"
    return (f"{name} has an error",
            f"{b.get('reason', '')}{' (' + where + ')' if where else ''}. Using {using}; {name} won't be "
            f"overwritten. Click for details.")


def tray_fixed() -> tuple[str, str]:
    return ("Settings loaded", "config.json is working again. LocalFlow loaded your settings.")


def tray_reset() -> tuple[str, str]:
    return ("Settings reset", "config.json was reset to defaults. A copy of your old file was kept next to it.")


def tray_save_failed(err: str) -> tuple[str, str]:
    return ("Couldn't save settings",
            f"{err}. Your change is active now, and LocalFlow will keep trying to save it to config.json.")


def banner_broken(b: dict) -> tuple[str, str]:
    """(title, body) of the banner at the top of the LocalFlow window while config.json does not parse."""
    name = _name(b.get("path"))
    if b.get("unreadable"):
        return (f"Couldn't read {name}",
                f"LocalFlow couldn't open {b.get('path')} ({b.get('reason', '')}). It is running on default "
                f"settings and won't overwrite the file. LocalFlow will keep retrying every few seconds.")
    where = _where(b)
    using = "default settings" if b.get("defaults") else "your last working settings"
    copy_line = (f" A backup copy was saved as {_name(b.get('backup'))}." if b.get("backup") else "")
    return (f"{name} has an error",
            f"{b.get('path')}: {b.get('reason', '')}{' (' + where + ')' if where else ''}. "
            f"LocalFlow left {name} alone, won't overwrite it, and is running on {using}.{copy_line} "
            f"Changes you make here or in the tray are temporary and aren't saved. "
            f"Fix {name} and LocalFlow will load it automatically (replacing any temporary changes), "
            f"or reset to defaults.")


def banner_save_failed(err: str) -> tuple[str, str]:
    return ("Couldn't save settings",
            f"LocalFlow couldn't write to config.json ({err}). Your changes are active now, and LocalFlow will "
            f"keep trying to save them.")


OPEN_FILE = "Open the file"
RESET = "Reset to defaults"
RESET_CONFIRM_TITLE = "Reset settings to defaults?"


def reset_confirm(b: Optional[dict]) -> str:
    return ("This replaces config.json with the default settings. "
            "A copy of your current config.json will be kept next to it.")


RESET_FAILED = "Couldn't reset: LocalFlow couldn't save a backup copy of config.json, so nothing was changed."
RESET_NOT_SAVED = "Reset to defaults, couldn't save config.json (retrying)"
SAVED_NOT_WRITTEN = "Applied for now only: config.json has an error"
SAVED_WRITE_FAILED = "Applied, couldn't save config.json (retrying)"
