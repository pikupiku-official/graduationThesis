"""Synthetic checks for leakage paths, deterministic splits and loss masks."""

import random
import unittest

from cmhg_main_common import grams, json_hash, near_pairs, text_hash
from cmhg_qlora_data import encode_supervision, select_components, title_in_body


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}
        assert messages[1]["content"] == "body"
        return {"input_ids": [1, 2, 3]}

    def encode(self, value, add_special_tokens):
        assert value == "title" and not add_special_tokens
        return [7, 8]


def node(name, protected=False, language="x", urls=()):
    return {"id": name, "protected": protected, "language": language, "rank": name,
            "normalized_content_sha256": text_hash(name), "title_sha256": text_hash("title:" + name),
            "url_hashes": list(urls)}


def spec(train=1, validation=1):
    return {"languages": ["x"], "seed": 42, "train_per_language": train, "validation_per_language": validation}


class RulesTests(unittest.TestCase):
    def test_prompt_is_masked_and_eos_is_supervised(self):
        encoded = encode_supervision(Tokenizer(), " body ", " title ")
        self.assertEqual(encoded["input_ids"], [1, 2, 3, 7, 8, 99])
        self.assertEqual(encoded["labels"], [-100, -100, -100, 7, 8, 99])
        self.assertEqual(encoded["sequence_tokens"], 6)

    def test_title_leakage_includes_nfc_and_removed_whitespace(self):
        self.assertTrue(title_in_body("prefix cafe\u0301 a b suffix", "café ab"))
        self.assertFalse(title_in_body("unrelated article", "headline"))
        self.assertFalse(title_in_body("article", ""))

    def test_transitive_path_to_protected_excludes_every_candidate(self):
        nodes = [node("p", True), node("a"), node("b"), node("c"), node("d")]
        chosen, audit = select_components(nodes, [(0, 1, .8), (1, 2, .9)], spec())
        self.assertEqual({n["id"] for n in chosen}, {"c", "d"})
        self.assertEqual(audit["candidate_nodes_rejected_in_protected_components"]["x"], 2)

    def test_all_url_aliases_link_components(self):
        nodes = [node("p", True, urls=["old-url"]), node("a", urls=["new-url", "old-url"]), node("b"), node("c")]
        chosen, _ = select_components(nodes, [], spec())
        self.assertEqual({n["id"] for n in chosen}, {"b", "c"})

    def test_shared_title_or_url_does_not_cross_split(self):
        nodes = [node("a", urls=["u"]), node("b", urls=["u"]), node("c"), node("d")]
        chosen, _ = select_components(nodes, [], spec())
        self.assertEqual(len(chosen), 2)
        self.assertFalse({"a", "b"} <= {n["id"] for n in chosen})
        self.assertEqual({n["split"] for n in chosen}, {"train", "validation"})

    def test_order_does_not_change_selected_ids_or_split(self):
        nodes = [node("a"), node("b"), node("c")]
        first, _ = select_components(nodes, [], spec())
        second, _ = select_components(list(reversed(nodes)), [], spec())
        self.assertEqual({(n["id"], n["split"]) for n in first}, {(n["id"], n["split"]) for n in second})

    def test_insufficient_pool_fails(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            select_components([node("a")], [], spec())

    def test_threshold_join_matches_independent_brute_force(self):
        rng = random.Random(19)
        sets = [set(rng.sample(range(18), rng.randint(4, 16))) for _ in range(60)]
        sets += [{1, 2, 3, 4}, {1, 2, 3, 4, 5}]
        actual = {tuple(sorted((a, b))) for a, b, _ in near_pairs(sets)}
        expected = {(a, b) for a in range(len(sets)) for b in range(a+1, len(sets))
                    if len(sets[a] & sets[b]) * 5 >= len(sets[a] | sets[b]) * 4}
        self.assertEqual(actual, expected)
        self.assertIn((60, 61), actual)


if __name__ == "__main__":
    unittest.main()
