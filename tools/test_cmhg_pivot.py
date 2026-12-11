"""Translation-gate integrity checks, with no model or private data required."""

import unittest

from cmhg_pivot_common import (decimal_numbers, distinct_choices, generation_messages, prefix_within_budget,
                               split_lossless, translation_flags, translation_messages)


class PivotTests(unittest.TestCase):
    def test_chunks_preserve_every_character_including_combining_and_newlines(self):
        text = "\nབོད། café cafe\u0301\nᠮᠣᠩᠭᠣᠯ᠃ ئۇيغۇر؟ ١٢٣\n" * 9
        chunks = split_lossless(text, 40, len)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(0 < len(c) <= 40 for c in chunks))

    def test_single_character_over_budget_fails_instead_of_looping(self):
        with self.assertRaises(ValueError):
            split_lossless("a", 1, lambda x: 2 * len(x))

    def test_empty_article_fails(self):
        with self.assertRaises(ValueError):
            split_lossless("", 20, len)

    def test_token_control_is_original_prefix_without_silent_normalization(self):
        original = "cafe\u0301\n본문 བོད"
        prefix = prefix_within_budget(original, 8, len)
        self.assertTrue(original.startswith(prefix))
        self.assertLessEqual(len(prefix), 8)
        self.assertEqual(prefix_within_budget(original, 100, len), original)
        self.assertEqual(prefix_within_budget(original, 0, len), "")

    def test_target_instruction_matches_across_source_and_translated_articles(self):
        for language in ("bo", "mn", "ug"):
            source = generation_messages("source", language)
            translated = generation_messages("中文", language)
            self.assertEqual(source[0], translated[0])
            self.assertNotIn("same language as", translated[0]["content"])
        self.assertIn("not Cyrillic", generation_messages("body", "mn")[0]["content"])

    def test_translation_prompt_has_only_source_not_reference_or_choices(self):
        messages = translation_messages("unique source passage", "bo")
        self.assertIn("unique source passage", messages[1]["content"])
        self.assertIn("Do not summarize", messages[0]["content"])
        self.assertNotIn("Candidate headlines", str(messages))
        self.assertNotIn("reference_title", str(messages))

    def test_failed_translation_is_flagged_without_hiding_chunks(self):
        good = [{"prediction": "中文译文", "stop_reason": "eos"}]
        self.assertEqual(translation_flags(good, "中文译文", len, 100), [])
        bad = [{"prediction": "", "stop_reason": "eos"}, {"prediction": "中文", "stop_reason": "max_new_tokens"}]
        flags = translation_flags(bad, "中文", len, 1)
        self.assertIn("empty_chunk_output", flags)
        self.assertIn("no_han_in_chunk", flags)
        self.assertIn("non_eos_chunk_stop", flags)
        self.assertIn("translated_article_over_budget", flags)

    def test_unicode_decimal_counts_are_diagnostics_only(self):
        self.assertEqual(decimal_numbers("༢༠༢༦ ٢٠٢٦ 2026"), {"2026": 3})
        self.assertEqual(decimal_numbers("二〇二六"), {})

    def test_duplicate_development_options_are_not_accepted(self):
        choices = [{"label": str(i), "article_id": str(i), "title": f"title {i}"} for i in range(1, 5)]
        self.assertTrue(distinct_choices(choices))
        choices[3]["article_id"] = choices[2]["article_id"]
        self.assertFalse(distinct_choices(choices))
        choices[3]["article_id"] = "4"
        choices[3]["title"] = "title   3"
        self.assertFalse(distinct_choices(choices))

    def test_resume_rejects_duplicate_foreign_and_truncated_events(self):
        from run_cmhg_pivot_gate import event_key, read_events
        from pathlib import Path
        import tempfile
        import json
        event = {"stage": "translation_chunk", "language": "bo", "article_id": "1", "chunk_index": 0, "run_identity": "fixed"}
        expected = {event_key(event)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            line = json.dumps(event) + "\n"
            path.write_text(line, encoding="utf-8")
            self.assertEqual(len(read_events(path, expected, "fixed")), 1)
            for bad in (line + line, line.rstrip(), json.dumps({**event, "run_identity": "other"}) + "\n"):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_events(path, expected, "fixed")

    def test_operational_success_never_certifies_semantic_quality(self):
        self._check_gate_export(failed=False)

    def test_failed_translation_is_reported_and_not_silently_dropped(self):
        self._check_gate_export(failed=True)

    def _check_gate_export(self, failed):
        import json
        import tempfile
        from pathlib import Path
        from contextlib import redirect_stdout
        from io import StringIO
        from cmhg_main_common import read_json
        from cmhg_pivot_common import CONDITIONS
        from run_cmhg_pivot_gate import event_key, write_gate_summary
        config = {"config_id": "fixture", "purpose": "development only", "languages": ["bo"], "limitations": []}
        inputs = [{"language": "bo", "article_id": "1", "chunks": ["source"]}]
        chunk = {"stage": "translation_chunk", "language": "bo", "article_id": "1", "chunk_index": 0, "seconds": 1.0}
        complete = {"stage": "article_complete", "language": "bo", "article_id": "1", "chunk_index": None,
                    "translation_flags": ["non_eos_chunk_stop"] if failed else [],
                    "source_tokens": 10, "translated_tokens": 2, "missing_decimal_number_count": 0}
        events = {event_key(r): r for r in (chunk, complete)}
        if not failed:
            for condition in CONDITIONS:
                for task in ("selection", "generation"):
                    row = {"stage": condition + ":" + task, "language": "bo", "article_id": "1", "chunk_index": None,
                           "seconds": 1.0, "stop_reason": "eos", "parsed_label": "1" if task == "selection" else None}
                    events[event_key(row)] = row
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events.values()), encoding="utf-8")
            with redirect_stdout(StringIO()):
                write_gate_summary(path, config, inputs, events, "fixed")
            summary = read_json(path / "gate_summary.json")
            self.assertFalse(summary["ready_for_main"])
            self.assertEqual(summary["semantic_translation_quality"], "unconfirmed")
            self.assertEqual(summary["operational_gate_passed"], not failed)
            self.assertEqual(summary["languages"]["bo"]["articles"], 1)
            self.assertEqual(summary["languages"]["bo"]["articles_with_operational_translation_flags"], int(failed))
            for values in summary["languages"]["bo"]["downstream"].values():
                self.assertEqual(values["n"], 0 if failed else 1)


if __name__ == "__main__":
    unittest.main()
