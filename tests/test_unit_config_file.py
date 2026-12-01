"""config.json safety (issue #4): a file that does not parse is kept and reported, never overwritten; saves are
atomic and durable; a hand edit is never written over; a failed save keeps memory and listeners consistent."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import config as config_mod  # noqa: E402
from localflow import config_notice  # noqa: E402
from localflow.config import DEFAULTS, MIGRATIONS, Config, ConfigNotSaved  # noqa: E402

TRAILING_COMMA = b'{"hotkey": "ctrl+shift", "snippets": {"sig": "Best, J"},}'


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        self.p = self.dir / "config.json"

    def tearDown(self):
        self._td.cleanup()

    def backups(self):
        return sorted(self.dir.glob("config.broken-*.json"))

    def write(self, data):
        self.p.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode("utf-8"))

    def full(self, **over):
        """An up-to-date config.json (every section present, migrations recorded): loading it writes nothing."""
        d = copy.deepcopy(DEFAULTS)
        d["migrations"] = list(MIGRATIONS)
        d.update(over)
        return d


class BrokenAtStart(_Tmp):
    def assert_kept(self, raw: bytes, reason_part: str, line=None, col=None):
        self.write(raw)
        cfg = Config(path=self.p)
        self.assertEqual(self.p.read_bytes(), raw)                   # left exactly as it was
        b = cfg.status()["broken"]
        self.assertIsNotNone(b)
        self.assertIn(reason_part, b["reason"])
        if line is not None:
            self.assertEqual((b["line"], b["col"]), (line, col))
        self.assertTrue(b["defaults"])
        self.assertEqual(self.backups(), [Path(b["backup"])])       # timestamped copy next to it
        self.assertEqual(Path(b["backup"]).read_bytes(), raw)
        self.assertEqual(cfg.get("hotkey"), DEFAULTS["hotkey"])     # runs on the defaults in memory
        return cfg

    def test_trailing_comma_from_the_issue_is_not_overwritten(self):
        cfg = self.assert_kept(TRAILING_COMMA, "double quotes", 1, len(TRAILING_COMMA))
        self.assertEqual(cfg.get("snippets"), DEFAULTS["snippets"])

    def test_zero_length_file(self):
        self.assert_kept(b"", "empty", 1, 1)

    def test_whitespace_only_file(self):
        self.assert_kept(b"  \r\n", "empty")

    def test_top_level_list(self):
        self.assert_kept(b'["ctrl+shift"]', "top level must be an object")

    def test_top_level_null(self):
        self.assert_kept(b"null", "top level")

    def test_invalid_utf8_names_the_line(self):
        self.assert_kept(b'{\n  "hotkey": "ctrl+\xff"\n}', "UTF-8", 2, 19)

    def test_set_while_broken_applies_in_memory_but_never_writes(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        seen = []
        cfg.on_change(lambda old, new: seen.append(new["enabled"]))
        cfg.set("enabled", False)
        cfg.update({"hotkey": "ctrl+win"})
        cfg.mutate(lambda d: d.__setitem__("auto_style", False))
        self.assertEqual(self.p.read_bytes(), TRAILING_COMMA)
        self.assertFalse(cfg.get("enabled"))
        self.assertEqual(seen, [False, False, False])
        self.assertIsNone(cfg.status()["save_error"])               # not a save failure: deliberately not written
        with self.assertRaises(ConfigNotSaved):
            cfg.save()
        self.assertEqual(self.p.read_bytes(), TRAILING_COMMA)

    def test_restart_with_the_same_broken_file_reuses_its_copy(self):
        self.write(TRAILING_COMMA)
        Config(path=self.p)
        Config(path=self.p)
        self.assertEqual(len(self.backups()), 1)

    def test_bom_from_old_notepad_loads(self):
        self.write(b"\xef\xbb\xbf" + json.dumps(self.full(hotkey="ctrl+shift")).encode("utf-8"))
        cfg = Config(path=self.p)
        self.assertIsNone(cfg.status()["broken"])
        self.assertEqual(cfg.get("hotkey"), "ctrl+shift")

    def test_unreadable_at_start_is_not_overwritten(self):
        self.write(self.full(hotkey="ctrl+shift"))
        before = self.p.read_bytes()
        real = Path.read_bytes

        def locked(path):
            if path == self.p:
                raise PermissionError(13, "Permission denied")
            return real(path)
        with mock.patch.object(Path, "read_bytes", locked):
            cfg = Config(path=self.p)
            cfg.set("enabled", False)
            cfg.reload_if_changed()
        self.assertTrue(cfg.status()["broken"]["unreadable"])
        self.assertEqual(self.p.read_bytes(), before)
        self.assertEqual(self.backups(), [])
        self.assertTrue(cfg.reload_if_changed())                     # readable again: loaded on the next tick
        self.assertIsNone(cfg.status()["broken"])
        self.assertEqual(cfg.get("hotkey"), "ctrl+shift")

    def test_old_config_missing_sections_still_upgraded(self):
        self.write({"hotkey": "ctrl+shift"})                         # a valid v1 file: still gets new sections
        Config(path=self.p)
        on_disk = json.loads(self.p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["hotkey"], "ctrl+shift")
        self.assertIn("profiles", on_disk)

    def test_fresh_install_writes_the_defaults(self):
        cfg = Config(path=self.p)
        self.assertTrue(self.p.exists())
        self.assertIsNone(cfg.status()["broken"])
        self.assertEqual(json.loads(self.p.read_text(encoding="utf-8"))["migrations"], list(MIGRATIONS))


class Migrations(_Tmp):
    def test_not_run_against_a_broken_file_then_run_once_it_is_fixed(self):
        bad = b'{"stt": {"compute_type": "float16"},}'
        self.write(bad)
        cfg = Config(path=self.p)
        self.assertEqual(self.p.read_bytes(), bad)
        self.assertNotIn("compute_auto_v1", cfg.get("migrations") or [])
        self.write(b'{"stt": {"compute_type": "float16"}}')
        self.assertTrue(cfg.reload_if_changed())
        on_disk = json.loads(self.p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["stt"]["compute_type"], "auto")
        self.assertIn("compute_auto_v1", on_disk["migrations"])
        self.assertIn("profiles", on_disk)                           # the skipped upgrade save happens now

    def test_marker_keeps_a_later_choice(self):
        self.write(self.full(stt={**DEFAULTS["stt"], "compute_type": "float16"}))
        cfg = Config(path=self.p)
        self.assertEqual(cfg.get("stt.compute_type"), "float16")    # marker recorded: no second migration


class LiveReload(_Tmp):
    def test_fixing_the_file_is_picked_up(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        changes, statuses = [], []
        cfg.on_change(lambda old, new: changes.append((old["hotkey"], new["hotkey"])))
        cfg.on_status(statuses.append)
        self.write(self.full(hotkey="ctrl+shift", snippets={"sig": "Best, J"}))
        self.assertTrue(cfg.reload_if_changed())
        self.assertEqual(cfg.get("hotkey"), "ctrl+shift")
        self.assertEqual(cfg.get("snippets"), {"sig": "Best, J"})
        self.assertEqual(changes, [(DEFAULTS["hotkey"], "ctrl+shift")])
        self.assertEqual(statuses, [{"broken": None, "save_error": None}])
        cfg.set("enabled", False)                                    # writes again
        self.assertFalse(json.loads(self.p.read_text(encoding="utf-8"))["enabled"])

    def test_breaking_while_running_keeps_the_last_good_values(self):
        self.write(self.full(hotkey="ctrl+shift"))
        cfg = Config(path=self.p)
        statuses = []
        cfg.on_status(statuses.append)
        self.write(b'{"hotkey": "ctrl+win",')
        self.assertFalse(cfg.reload_if_changed())
        b = cfg.status()["broken"]
        self.assertFalse(b["defaults"])
        self.assertEqual(cfg.get("hotkey"), "ctrl+shift")
        self.assertEqual(len(statuses), 1)
        cfg.set("enabled", False)                                    # the half-edited file is not written over
        self.assertEqual(self.p.read_bytes(), b'{"hotkey": "ctrl+win",')
        self.assertFalse(cfg.reload_if_changed())                    # same bytes: no new status
        self.assertEqual(len(statuses), 1)
        self.assertEqual(self.backups(), [])     # an edit in progress is not copied; a reset copies it first
        self.assertEqual(cfg.reset_to_defaults(), "saved")
        self.assertEqual([b.read_bytes() for b in self.backups()], [b'{"hotkey": "ctrl+win",'])

    def test_half_written_file_is_read_again_before_it_counts(self):
        self.write(self.full(hotkey="ctrl+shift"))
        cfg = Config(path=self.p)
        statuses = []
        cfg.on_status(statuses.append)
        self.write(b"")                                              # the editor truncated the file ...
        finished = json.dumps(self.full(hotkey="ctrl+win")).encode("utf-8")
        with mock.patch.object(config_mod.time, "sleep", lambda s: self.p.write_bytes(finished)):  # ... then wrote
            self.assertTrue(cfg.reload_if_changed())
        self.assertEqual(cfg.get("hotkey"), "ctrl+win")
        self.assertEqual(statuses, [])                               # never reported as broken

    def test_editing_a_broken_file_keeps_one_copy(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        self.write(b'{"hotkey": "ctrl+shift" "x": 1}')
        cfg.reload_if_changed()
        self.assertEqual(cfg.status()["broken"]["line"], 1)
        self.assertEqual([b.read_bytes() for b in self.backups()], [TRAILING_COMMA])

    def test_mutate_that_raises_applies_nothing(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        seen = []
        cfg.on_change(lambda old, new: seen.append(new["hotkey"]))
        self.write(self.full(hotkey="ctrl+shift"))

        def boom(d):
            d["enabled"] = False
            raise ValueError("no")
        with self.assertRaises(ValueError):
            cfg.mutate(boom)
        self.assertTrue(cfg.get("enabled"))
        self.assertEqual(seen, ["ctrl+shift"])                       # the hand edit it took over is still told

    def test_reset_to_defaults_keeps_the_broken_copy(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        cfg.set("enabled", False)
        self.assertEqual(cfg.reset_to_defaults(), "saved")
        self.assertIsNone(cfg.status()["broken"])
        on_disk = json.loads(self.p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["hotkey"], DEFAULTS["hotkey"])
        self.assertTrue(on_disk["enabled"])
        self.assertEqual(on_disk["migrations"], list(MIGRATIONS))
        self.assertEqual([b.read_bytes() for b in self.backups()], [TRAILING_COMMA])

    def test_reset_refuses_when_no_copy_can_be_made(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        with mock.patch.object(cfg, "_backup", return_value=None):
            self.assertEqual(cfg.reset_to_defaults(), "no_copy")
        self.assertEqual(self.p.read_bytes(), TRAILING_COMMA)
        self.assertIsNotNone(cfg.status()["broken"])


class HandEdits(_Tmp):
    def test_hand_edit_between_load_and_set_is_kept(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        st = self.p.stat()
        edited = self.full(snippets={"sig": "Best, J"})
        self.write(edited)
        os.utime(self.p, ns=(st.st_atime_ns, st.st_mtime_ns))      # same mtime: content is what counts
        seen = []
        cfg.on_change(lambda old, new: seen.append((old["snippets"], new["snippets"], new["enabled"])))
        cfg.set("enabled", False)                                    # tray toggle before the 2 s poll ran
        on_disk = json.loads(self.p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["snippets"], {"sig": "Best, J"})
        self.assertFalse(on_disk["enabled"])
        self.assertEqual(seen, [({}, {"sig": "Best, J"}, False)])  # one notice covering both

    def test_hand_edit_before_update_and_mutate(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        self.write(self.full(hotkey="ctrl+shift"))
        cfg.update({"handsfree_key": "f8"})
        self.write({**json.loads(self.p.read_text(encoding="utf-8")), "auto_style": False})
        cfg.mutate(lambda d: d.__setitem__("enabled", False))
        on_disk = json.loads(self.p.read_text(encoding="utf-8"))
        self.assertEqual((on_disk["hotkey"], on_disk["handsfree_key"], on_disk["auto_style"], on_disk["enabled"]),
                         ("ctrl+shift", "f8", False, False))

    def test_mutate_that_changes_nothing_still_takes_over_the_edit(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        seen = []
        cfg.on_change(lambda old, new: seen.append(new["hotkey"]))
        self.write(self.full(hotkey="ctrl+shift"))
        cfg.mutate(lambda d: None)
        self.assertEqual(seen, ["ctrl+shift"])

    def test_save_refuses_to_write_over_a_newer_file(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        self.write(self.full(hotkey="ctrl+shift"))
        with self.assertRaises(ConfigNotSaved):
            cfg.save()
        self.assertEqual(json.loads(self.p.read_text(encoding="utf-8"))["hotkey"], "ctrl+shift")

    def test_deleted_file_is_written_again(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        self.p.unlink()
        cfg.set("enabled", False)
        self.assertFalse(json.loads(self.p.read_text(encoding="utf-8"))["enabled"])


class SaveFailures(_Tmp):
    def test_failed_save_keeps_change_notifies_and_retries(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        before = self.p.read_bytes()
        seen, statuses = [], []
        cfg.on_change(lambda old, new: seen.append(new["enabled"]))
        cfg.on_status(statuses.append)
        with mock.patch.object(config_mod, "_replace", side_effect=OSError(28, "No space left on device")), \
                self.assertLogs("localflow.config", "ERROR"):
            cfg.set("enabled", False)
            self.assertFalse(cfg.get("enabled"))                     # applies now
            self.assertEqual(seen, [False])                          # listeners told
            self.assertEqual(self.p.read_bytes(), before)
            self.assertIn("No space", cfg.status()["save_error"])
            self.assertEqual(len(statuses), 1)
            self.assertEqual(list(self.dir.glob("*.tmp")), [])       # no temp file left behind
            cfg.reload_if_changed()                                  # still failing: no new status
            self.assertEqual(len(statuses), 1)
        cfg.reload_if_changed()                                      # the poll retries and catches up
        self.assertFalse(json.loads(self.p.read_text(encoding="utf-8"))["enabled"])
        self.assertIsNone(cfg.status()["save_error"])
        self.assertEqual(statuses[-1], {"broken": None, "save_error": None})

    def test_hand_edit_wins_over_a_change_that_never_saved(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        with mock.patch.object(config_mod, "_replace", side_effect=PermissionError(13, "locked")), \
                mock.patch.object(config_mod.time, "sleep"), self.assertLogs("localflow.config", "ERROR"):
            cfg.set("enabled", False)
        self.write(self.full(hotkey="ctrl+shift"))
        self.assertTrue(cfg.reload_if_changed())
        self.assertEqual(cfg.get("hotkey"), "ctrl+shift")
        self.assertTrue(cfg.get("enabled"))
        self.assertIsNone(cfg.status()["save_error"])

    def test_replace_retried_while_the_file_is_held(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        real = config_mod._replace_once
        calls = []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError(13, "in use")
            real(src, dst)
        with mock.patch.object(config_mod, "_replace_once", flaky), \
                mock.patch.object(config_mod.time, "sleep") as sleep:
            cfg.set("enabled", False)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertFalse(json.loads(self.p.read_text(encoding="utf-8"))["enabled"])
        self.assertIsNone(cfg.status()["save_error"])

    def test_reset_whose_save_fails_says_so(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        with mock.patch.object(config_mod, "_replace", side_effect=OSError(28, "No space left on device")), \
                self.assertLogs("localflow.config", "ERROR"):
            self.assertEqual(cfg.reset_to_defaults(), "unsaved")
        self.assertEqual(cfg.get("hotkey"), DEFAULTS["hotkey"])
        st = cfg.status()
        self.assertIsNone(st["broken"])
        self.assertIn("No space", st["save_error"])
        self.assertEqual(self.p.read_bytes(), TRAILING_COMMA)        # copied already; the poll writes it later
        cfg.reload_if_changed()
        self.assertEqual(json.loads(self.p.read_text(encoding="utf-8"))["hotkey"], DEFAULTS["hotkey"])

    def test_reset_of_a_file_edited_since_the_last_poll_still_retries(self):
        self.write(TRAILING_COMMA)
        cfg = Config(path=self.p)
        self.write(b'{"hotkey": "ctrl+shift" "x": 1}')               # still broken, not polled yet
        with mock.patch.object(config_mod, "_replace", side_effect=PermissionError(13, "locked")), \
                self.assertLogs("localflow.config", "ERROR"):
            self.assertEqual(cfg.reset_to_defaults(), "unsaved")
        cfg.reload_if_changed()                                      # the retry runs; not broken again
        self.assertIsNone(cfg.status()["broken"])
        self.assertEqual(json.loads(self.p.read_text(encoding="utf-8"))["hotkey"], DEFAULTS["hotkey"])
        self.assertEqual(len(self.backups()), 2)                     # the start copy and the reset copy

    def test_edit_landing_during_replace_retries_is_not_written_over(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        real = config_mod._replace_once
        calls = []

        def held_then_edited(src, dst):
            calls.append(1)
            if len(calls) == 1:                  # the editor holds the file, saves its edit, lets go
                self.write(self.full(hotkey="ctrl+shift"))
                raise PermissionError(13, "in use")
            real(src, dst)
        with mock.patch.object(config_mod, "_replace_once", held_then_edited), \
                mock.patch.object(config_mod.time, "sleep"), self.assertLogs("localflow.config", "ERROR"):
            cfg.set("enabled", False)
        self.assertEqual(len(calls), 1)                              # stopped before writing over the edit
        self.assertEqual(json.loads(self.p.read_text(encoding="utf-8"))["hotkey"], "ctrl+shift")
        self.assertIsNotNone(cfg.status()["save_error"])
        self.assertTrue(cfg.reload_if_changed())                     # the edit is taken over
        self.assertEqual(cfg.get("hotkey"), "ctrl+shift")

    def test_data_is_fsynced_before_the_replace(self):
        self.write(self.full())
        cfg = Config(path=self.p)
        order = []
        real_fsync, real_replace = os.fsync, config_mod._replace
        with mock.patch.object(config_mod.os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))), \
                mock.patch.object(config_mod, "_replace", lambda *a: (order.append("replace"), real_replace(*a))):
            cfg.save()
        self.assertEqual(order[:2], ["fsync", "replace"])

    def test_saved_bytes_parse_back(self):
        cfg = Config(path=self.p)
        cfg.set("snippets", {"sig": "Grüße\nJ"})
        self.assertEqual(Config(path=self.p).get("snippets"), {"sig": "Grüße\nJ"})


class Snapshots(unittest.TestCase):
    def test_listeners_get_a_snapshot_not_the_live_dict(self):
        cfg = Config(path=Path(tempfile.mkdtemp()) / "c.json")
        got = []
        cfg.on_change(lambda old, new: got.append(new))
        cfg.set("enabled", False)
        cfg.set("enabled", True)
        self.assertIsNot(got[0], cfg.data)
        self.assertEqual([g["enabled"] for g in got], [False, True])  # the first one still says False


class Notices(unittest.TestCase):
    def test_tray_text_fits_and_names_the_problem(self):
        b = {"path": r"C:\Users\Someone\AppData\Roaming\LocalFlow\config.json",
             "backup": r"C:\Users\Someone\AppData\Roaming\LocalFlow\config.broken-20261201-153000.json",
             "reason": "Expecting property name enclosed in double quotes", "line": 112, "col": 3,
             "defaults": True, "unreadable": False, "hash": "x"}
        title, body = config_notice.tray_broken(b)
        self.assertIn("config.json", title + body)
        self.assertIn("112", body)
        self.assertLessEqual(len(body), 250)
        for t, bd in (config_notice.tray_fixed(), config_notice.tray_save_failed("[Errno 28] No space left"),
                      config_notice.tray_broken({**b, "unreadable": True, "reason": "Permission denied"})):
            self.assertLessEqual(len(bd), 250)
        title, body = config_notice.banner_broken(b)
        self.assertIn("config.broken-20261201-153000.json", body)
        self.assertIn("112", body)


if __name__ == "__main__":
    unittest.main()
