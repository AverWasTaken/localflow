"""Entry point: python -m localflow  (run with pythonw for a windowless app)."""
import sys


def _dev_worktree_defaults() -> None:
    """The voz-experiment worktree never runs on the real data folder or single-instance name, even when started
    without run-voz-dev.ps1 (paths.py reads LOCALFLOW_HOME at import)."""
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if root.name.lower() == "localflow-voz":
        os.environ.setdefault("LOCALFLOW_HOME", str(root.parent / "localflow-voz-data"))
        os.environ.setdefault("LOCALFLOW_INSTANCE", "VozDev")


def main() -> int:
    _dev_worktree_defaults()
    from . import instance
    handle = instance.try_acquire_mutex()
    if handle is None:
        # another LocalFlow runs: open its window, or say which copy it is and offer to switch to this one
        try:
            handle = instance.handle_second_instance()
        except Exception:
            handle = None
        if handle is None:
            return 0
    from . import logsetup
    logsetup.setup(debug="--debug" in sys.argv)
    from .app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
