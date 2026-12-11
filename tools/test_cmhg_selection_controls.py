"""Causal-control integrity tests; no model or private data needed."""

import copy
import unittest

from cmhg_selection_controls import control_messages, prediction_identity, rotate_choices, summarize_cells, validate_baseline


def example():
    return {"language": "bo", "article_id": "target", "article": "UNIQUE_ARTICLE_BODY_全角",
            "correct_label": "3", "choices": [
                {"label": str(i + 1), "article_id": aid, "role": "correct" if aid == "target" else "negative", "title": "title " + aid}
                for i, aid in enumerate(("a", "b", "target", "d"))]}


class ControlTests(unittest.TestCase):
    def test_rotation_covers_all_positions_and_does_not_modify_original(self):
        entry = example()
        old = copy.deepcopy(entry)
        labels = []
        for shift in range(4):
            rotated, label = rotate_choices(entry["choices"], shift, entry["article_id"])
            labels.append(label)
            self.assertEqual(prediction_identity(rotated, label), (label, "target"))
            self.assertEqual({c["title"] for c in rotated}, {c["title"] for c in entry["choices"]})
        self.assertEqual(set(labels), set("1234"))
        self.assertEqual(entry, old)

    def test_without_article_changes_only_body_slot(self):
        entry = example()
        full, choices, label, body = control_messages(entry, "with_article", 2)
        absent, absent_choices, absent_label, absent_body = control_messages(entry, "without_article", 2)
        self.assertEqual(full[0], absent[0])
        self.assertEqual(choices, absent_choices)
        self.assertEqual(label, absent_label)
        self.assertEqual(full[1]["content"].replace(body, ""), absent[1]["content"])
        self.assertEqual(absent_body, "")
        self.assertNotIn(entry["article"], str(absent))

    def test_invalid_answer_is_never_recovered_by_a_digit_search(self):
        for answer in ("Answer: 3", "3.", "３", "2 or 3"):
            self.assertEqual(prediction_identity(example()["choices"], answer), (None, None))

    def test_baseline_reuse_checks_seed_options_and_completeness(self):
        entry = example()
        config = {"model_id": "model", "model_revision": "rev", "seed": 42, "do_sample": False,
                  "enable_thinking": False, "quantization": "4bit NF4", "max_new_tokens": 8}
        row = {**config, "task": "selection", "run_identity": "old", "language": "bo", "article_id": "target",
               "clipped": False, "choices": entry["choices"], "correct_label": "3", "prediction": "3",
               "parsed_label": "3", "selection_correct": True}
        self.assertEqual(len(validate_baseline([row], [entry], config, "old")), 1)
        for bad in ({**row, "seed": 7}, {**row, "correct_label": "2"}, {**row, "prediction": "Answer: 3"}):
            with self.assertRaises(ValueError):
                validate_baseline([bad], [entry], config, "old")
        with self.assertRaises(ValueError):
            validate_baseline([], [entry], config, "old")

    def _cells(self):
        result = []
        for article_id, valid in (("target", True), ("other", False)):
            entry = example()
            entry["article_id"] = article_id
            entry["choices"][2]["article_id"] = article_id
            for condition in ("with_article", "without_article"):
                for shift in range(4):
                    choices, label = rotate_choices(entry["choices"], shift, article_id)
                    prediction = label if condition == "with_article" and valid else ("invalid" if condition == "with_article" else "1")
                    parsed, selected = prediction_identity(choices, prediction)
                    result.append({"language": "bo", "article_id": article_id, "condition": condition, "shift": shift,
                        "prediction": prediction, "parsed_label": parsed, "selected_candidate_id": selected,
                        "correct_label": label, "selection_correct": parsed == label, "title_substring_in_body": not valid})
        return result

    def test_article_blocks_not_shifted_rows_are_analysis_units(self):
        summary = summarize_cells(self._cells(), ["bo"], 2, seed=42, resamples=100)["languages"]["bo"]
        self.assertEqual(summary["n_articles"], 2)
        self.assertEqual(summary["n_cells"], 16)
        self.assertEqual(summary["with_article_mean_accuracy"]["mean"], .5)
        self.assertEqual(summary["without_article_mean_accuracy"]["mean"], .25)
        self.assertEqual(summary["paired_article_input_difference"]["mean"], .25)
        self.assertEqual(summary["paired_article_input_difference"]["ci95"], [-.25, .75])
        self.assertEqual(summary["order_diagnostics"]["with_article"]["same_selected_candidate_rate"], .5)
        self.assertEqual(summary["order_diagnostics"]["without_article"]["same_selected_candidate_rate"], 0)
        self.assertEqual(summary["order_diagnostics"]["with_article"]["invalid_cells"], 4)
        self.assertTrue(all(v["n_articles"] == 2 for v in summary["by_correct_position"]["with_article"].values()))

    def test_partial_duplicate_or_wrong_position_blocks_cannot_be_scored(self):
        rows = self._cells()
        for bad in (rows[:-1], rows + [rows[0]], [{**r, "correct_label": "1", "selection_correct": r["parsed_label"] == "1"} for r in rows]):
            with self.assertRaises(ValueError):
                summarize_cells(bad, ["bo"], 2, resamples=10)

    def test_resume_preserves_mapping_and_rejects_changed_or_partial_records(self):
        from run_cmhg_selection_controls import load_new_rows
        import tempfile
        import json
        from pathlib import Path
        entry = example()
        _, choices, label, _ = control_messages(entry, "without_article", 1)
        parsed, candidate = prediction_identity(choices, label)
        row = {"language": "bo", "article_id": "target", "condition": "without_article", "shift": 1,
               "run_identity": "fixed", "prediction": label, "parsed_label": parsed, "selected_candidate_id": candidate,
               "selection_correct": True, "correct_label": label,
               "candidate_order": [c["article_id"] for c in choices]}
        expected = {("bo", "target", "without_article", 1)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            line = json.dumps(row) + "\n"
            path.write_text(line, encoding="utf-8")
            self.assertEqual(len(load_new_rows(path, expected, "fixed", [entry])), 1)
            for value in (line + line, line.rstrip(), json.dumps({**row, "selected_candidate_id": "wrong"}) + "\n",
                          json.dumps({**row, "candidate_order": list(reversed(row["candidate_order"]))}) + "\n"):
                path.write_text(value, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_new_rows(path, expected, "fixed", [entry])


if __name__ == "__main__":
    unittest.main()
