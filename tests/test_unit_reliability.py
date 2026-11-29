"""Robustness fixes: history prune / change marker, config save failures."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow.config import Config  # noqa: E402
from localflow.history import History  # noqa: E402


class HistoryPrune(unittest.TestCase):
    def setUp(self):
        self.h = History(path=Path(tempfile.mkdtemp()) / "h.db", max_entries=3)

    def test_keeps_newest_entries(self):
        for i in range(6):
            self.h.add(f"raw {i}", f"clean {i}")
        self.assertEqual([r["raw"] for r in self.h.list()], ["raw 5", "raw 4", "raw 3"])

    def test_zero_keeps_nothing(self):
        self.h.add("a", "a")
        self.h.set_limits(0, 0)
        self.assertEqual(self.h.list(), [])

    def test_version_changes_on_add_and_delete(self):
        v0 = self.h.version()
        rid = self.h.add("a", "a")
        v1 = self.h.version()
        self.assertNotEqual(v0, v1)
        self.assertEqual(v1, self.h.version())      # unchanged data: same marker (poll skips the reload)
        self.h.delete(rid)
        self.assertNotEqual(v1, self.h.version())


class ConfigSaveFailure(unittest.TestCase):
    def test_change_still_applies_when_save_fails(self):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "cfg.json")
        seen = []
        cfg.on_change(lambda old, new: seen.append(new.get("enabled")))
        with mock.patch.object(cfg, "save", side_effect=PermissionError("locked")):
            cfg.set("enabled", False)
        self.assertFalse(cfg.get("enabled"))
        self.assertEqual(seen, [False])


if __name__ == "__main__":
    unittest.main()
