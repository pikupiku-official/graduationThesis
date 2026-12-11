"""Bounded tests for review evidence extraction; no model/data needed."""

import unittest

from analyze_cmhg_representatives import decimal_occurrences, locate, tandem_repeat, script_counts


class RepresentativeTests(unittest.TestCase):
    def test_numbers_match_whole_sequences_and_preserve_offsets(self):
        text = "༧༢༧ / 727 / 1727 / ٧٢٧"
        self.assertEqual(len(locate(text, "decimal", "727")), 3)
        for a, b in locate(text, "decimal", "727"):
            self.assertEqual(len(text[a:b]), 3)
        self.assertEqual(decimal_occurrences("no digits"), [])

    def test_repetition_requires_three_adjacent_copies(self):
        unit = "abcdefghijk"
        repeated = tandem_repeat("prefix " + unit * 5 + " tail")
        self.assertEqual(repeated["copies"], 5)
        self.assertEqual(repeated["covered_characters"], 55)
        self.assertIsNone(tandem_repeat(unit + " interruption " + unit))

    def test_script_counts_are_observations_not_language_judgments(self):
        counts = script_counts("བོད ABC Ж 123", "bo")
        self.assertEqual(counts["target_block_codepoints"], 3)
        self.assertEqual(counts["latin_letters"], 3)
        self.assertEqual(counts["cyrillic_letters"], 1)

    def test_literal_evidence_does_not_silently_remove_spaces(self):
        self.assertEqual(locate("a b", "literal", "ab"), [])
        self.assertEqual(locate("a b", "literal", "a b"), [(0, 3)])


if __name__ == "__main__":
    unittest.main()
