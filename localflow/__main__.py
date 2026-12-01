"""Entry point: python -m localflow  (run with pythonw for a windowless app)."""
import sys


def main() -> int:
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
