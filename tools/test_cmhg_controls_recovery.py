"""Test lock recovery boundaries without changing frozen inference code."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from resume_cmhg_selection_controls import retry_progress_replace


class RecoveryTests(unittest.TestCase):
    def test_transient_progress_lock_retries_and_preserves_real_snapshot(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            source, target = directory / "progress.tmp", directory / "progress.json"
            source.write_text('{"saved":9008}', encoding="utf-8")
            target.write_text('{"saved":9007}', encoding="utf-8")
            original = Path.replace
            calls = []

            def transient(path, destination):
                calls.append(path)
                if len(calls) < 3:
                    raise PermissionError("Windows reader holds progress file")
                return original(path, destination)

            with patch.object(Path, "replace", transient):
                with retry_progress_replace(directory, sleep=lambda _: None) as counts:
                    source.replace(target)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"saved":9008}')
            self.assertEqual(counts["permission_retries"], 2)
            self.assertEqual(counts["deferred_progress_updates"], 0)

    def test_persistent_progress_lock_defers_only_display(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            source, target = directory / "progress.tmp", directory / "progress.json"
            predictions = directory / "predictions.jsonl"
            source.write_text("new snapshot", encoding="utf-8")
            target.write_text("old snapshot", encoding="utf-8")
            predictions.write_text("preserved prediction\n", encoding="utf-8")
            warnings = []
            with patch.object(Path, "replace", side_effect=PermissionError("locked")):
                with retry_progress_replace(directory, attempts=3, sleep=lambda _: None, warning=warnings.append) as counts:
                    source.replace(target)
            self.assertEqual(target.read_text(encoding="utf-8"), "old snapshot")
            self.assertEqual(predictions.read_text(encoding="utf-8"), "preserved prediction\n")
            self.assertEqual(counts["deferred_progress_updates"], 1)
            self.assertEqual(len(warnings), 1)

    def test_prediction_and_other_file_errors_are_not_suppressed(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            with patch.object(Path, "replace", side_effect=PermissionError("locked")):
                with retry_progress_replace(directory, sleep=lambda _: None):
                    with self.assertRaises(PermissionError):
                        (directory / "predictions.tmp").replace(directory / "predictions.jsonl")
                    with self.assertRaises(PermissionError):
                        (directory / "progress.tmp").replace(directory / "other.json")

    def test_other_os_errors_for_progress_still_stop(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            with patch.object(Path, "replace", side_effect=OSError("disk error")):
                with retry_progress_replace(directory, sleep=lambda _: None):
                    with self.assertRaises(OSError):
                        (directory / "progress.tmp").replace(directory / "progress.json")


if __name__ == "__main__":
    unittest.main()
