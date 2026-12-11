"""Integrity tests for the main experiment; no model or private data required."""

import random
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from cmhg_main_common import Components, first_line_title, near_pairs, strict_choice, text_hash
from prepare_cmhg_main import build_choices
from run_cmhg_main import completed_rows, validate_prompt_length
from summarize_cmhg_main import summarize, validate_predictions


class IntegrityTests(unittest.TestCase):
    def test_nfc_and_whitespace_are_one_body(self):
        self.assertEqual(text_hash("  cafe\u0301\n本文\t"), text_hash("café 本文"))
        self.assertNotEqual(text_hash("café 本文"), text_hash("café 別文"))

    def test_only_a_single_ascii_choice_is_valid(self):
        for digit in "1234":
            self.assertEqual(strict_choice(" \n" + digit + "\t"), digit)
        for value in ("", "0", "5", "１２", "１", "Answer: 2", "2.", "1 or 3", "23", "説明1"):
            self.assertIsNone(strict_choice(value), value)

    def test_prompt_limit_counts_ids_not_batchencoding_fields(self):
        encoded = {"input_ids": list(range(100)), "attention_mask": [1] * 100}
        self.assertEqual(validate_prompt_length(encoded, 8, 108), 100)
        with self.assertRaises(ValueError):
            validate_prompt_length(encoded, 8, 107)

    def test_prefix_join_matches_independent_all_pairs(self):
        rng = random.Random(1729)
        # Random sets plus deliberately similar sets, at and around the boundary.
        sets = [set(rng.sample(range(60), rng.randint(1, 45))) for _ in range(100)]
        for size in range(4, 31):
            base = set(range(size))
            sets.extend([base, base | {100}, base | {101, 102}, base - {0}])
        expected = set()
        for a in range(len(sets)):
            for b in range(a + 1, len(sets)):
                intersection = len(sets[a] & sets[b])
                union = len(sets[a] | sets[b])
                if 5 * intersection >= 4 * union:
                    expected.add((a, b))
        actual = {tuple(sorted((a, b))) for a, b, _ in near_pairs(sets)}
        self.assertEqual(actual, expected)

    def test_components_propagate_development_exclusion(self):
        groups = Components(5)
        groups.join(0, 1)  # exact normalized body
        groups.join(1, 3)  # near duplicate
        groups.join(2, 3)  # observed same URL
        forbidden = {groups.find(0)}
        self.assertTrue(all(groups.find(i) in forbidden for i in range(4)))
        self.assertNotIn(groups.find(4), forbidden)

    def test_title_copy_policy_is_only_first_nonempty_line(self):
        self.assertTrue(first_line_title({"title": "café", "content": "\n cafe\u0301 \n本文"}))
        self.assertFalse(first_line_title({"title": "café", "content": "本文 café 本文"}))

    def test_candidates_balanced_reproducible_and_distinct(self):
        rows = {str(i): {"title": f"題名{i}", "content": f"本文{i}"} for i in range(12)}
        selected = [{"id": i, "component": i, "title_sha256": text_hash(r["title"])}
                    for i, r in rows.items()]
        a = build_choices("bo", selected, rows, 42)
        self.assertEqual(a, build_choices("bo", selected, rows, 42))
        from collections import Counter
        self.assertEqual(Counter(r["correct_label"] for r in a), {str(i): 3 for i in range(1, 5)})
        for record in a:
            self.assertEqual(len({c["article_id"] for c in record["choices"]}), 4)
            correct = record["choices"][int(record["correct_label"]) - 1]
            self.assertEqual(correct["article_id"], record["article_id"])
            self.assertEqual(correct["role"], "correct")

    def test_resume_rejects_foreign_duplicate_and_truncated_rows(self):
        expected = {("selection", "bo", "1")}
        row = {"task": "selection", "language": "bo", "article_id": "1", "run_identity": "fixed"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.jsonl"
            line = json.dumps(row) + "\n"
            path.write_text(line, encoding="utf-8")
            self.assertEqual(completed_rows(path, expected, "fixed"), expected)
            for invalid in (line + line, line.rstrip(), json.dumps({**row, "run_identity": "changed"}) + "\n",
                            json.dumps({**row, "task": "generation"}) + "\n"):
                path.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    completed_rows(path, expected, "fixed")

    def test_summary_requires_complete_cohort_and_strict_answers(self):
        config = {"languages": ["bo"]}
        cohort = {"languages": {"bo": {"selected": [{"id": "1"}, {"id": "2"}]}}}
        row = {"task": "selection", "language": "bo", "article_id": "1", "run_identity": "fixed",
               "prediction": "1", "parsed_label": "1", "correct_label": "1", "selection_correct": True}
        with self.assertRaises(ValueError):
            validate_predictions(config, cohort, [row], "selection", "fixed")
        other = {**row, "article_id": "2", "prediction": "Answer: 1", "parsed_label": None, "selection_correct": False}
        validate_predictions(config, cohort, [row, other], "selection", "fixed")
        with self.assertRaises(ValueError):
            validate_predictions(config, cohort, [row, {**other, "parsed_label": "1"}], "selection", "fixed")

    def test_complete_export_and_repeat_verify_preserve_predictions(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from cmhg_main_common import file_hash, read_json, write_json
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment, run = root / "experiment", root / "outputs"
            experiment.mkdir()
            run.mkdir()
            config = {"config_id": "fixture", "languages": ["bo"], "n_per_language": 2,
                      "dataset_revision": "fixture", "bootstrap": {"seed": 42, "resamples": 20}, "limitations": []}
            write_json(experiment / "protocol.json", config)
            write_json(experiment / "cohort.json", {"languages": {"bo": {"selected": [{"id": "1"}, {"id": "2"}]}}})
            write_json(run / "run_manifest.json", {"run_identity": "fixed"})
            source = root / "data/raw/cmhg/fixture/bo/average_score_4_or_higher.csv"
            source.parent.mkdir(parents=True)
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["id", "content"])
                writer.writeheader()
                writer.writerows([{"id": "1", "content": "body one"}, {"id": "2", "content": "body two"}])
            base = {"language": "bo", "run_identity": "fixed", "generated_tokens": 2,
                    "max_new_tokens": 384, "clipped": False, "actual_prompt_tokens": 20,
                    "seconds": 1.0, "stop_reason": "eos"}
            generation = [{**base, "task": "generation", "article_id": str(i), "reference_title": "one",
                           "prediction": "one" if i == 1 else "xyz", "title_substring_in_body": i == 2} for i in (1, 2)]
            selection = [{**base, "task": "selection", "article_id": str(i), "correct_label": "1",
                          "prediction": "1" if i == 1 else "Answer: 1", "parsed_label": "1" if i == 1 else None,
                          "selection_correct": i == 1} for i in (1, 2)]
            for task, rows in (("generation", generation), ("selection", selection)):
                (run / f"{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            original = file_hash(run / "generation.jsonl")
            with patch("summarize_cmhg_main.ROOT", root), redirect_stdout(StringIO()):
                summarize(experiment, run)
                summarize(experiment, run)
            self.assertEqual(read_json(run / "completion.json")["expected_predictions"], 4)
            self.assertEqual(read_json(run / "summary.json")["languages"]["bo"]["selection"]["invalid_label_count"], 1)
            self.assertEqual(len(read_json(run / "review_draft.json")), 2)
            self.assertTrue(all("unreviewed" in r["status"] for r in read_json(run / "review_draft.json")))
            self.assertEqual(file_hash(run / "generation.jsonl"), original)


if __name__ == "__main__":
    unittest.main()
