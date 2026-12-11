"""CPU-only integrity tests; synthetic responses establish no model quality."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cmhg_main_common import ROOT, file_hash, json_hash, read_json, text_hash, write_json
from cmhg_qlora_eval import (paired_statistics, prepare_prompts, read_predictions,
                            validate_row, validate_selection)


class Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['enable_thinking'] is False
        return {'input_ids': self.encode(json.dumps(messages, ensure_ascii=False))}


def fixture():
    inputs = []
    for article_id in ('a', 'b'):
        choices = [{'label': str(i), 'title': 'title'+str(i), 'article_id': str(i),
                    'role': 'correct' if i == 1 else 'negative'} for i in range(1, 5)]
        inputs.append({'language': 'bo', 'article_id': article_id, 'article': 'cafe\u0301',
            'reference_title': 'title1', 'choices': choices, 'correct_label': '1',
            'cohort': {'content_tokens': 5}})
    config = {'article_token_budget': 8192, 'max_new_tokens': {'generation': 384, 'selection': 8}}
    specs, summary = prepare_prompts(config, inputs, Tokenizer(), 100000)
    before, after = {}, {}
    for key, spec in specs.items():
        for condition, target in [('before', before), ('after', after)]:
            prediction = '1' if key[0] == 'selection' else 'title1'
            target[key] = {**spec, 'run_identity': 'pair', 'condition': condition,
                'reference_title': 'title1', 'prediction': prediction,
                'choices': inputs[0]['choices'] if key[0] == 'selection' else None,
                'parsed_label': '1' if key[0] == 'selection' else None,
                'selection_correct': True if key[0] == 'selection' else None,
                'generated_tokens': 1, 'stop_reason': 'eos', 'clipped': False}
    return config, inputs, specs, summary, before, after


class EvaluationTests(unittest.TestCase):
    def test_cpu_prompt_freeze_and_nfc_body(self):
        config, inputs, specs, summary, before, after = fixture()
        self.assertEqual(summary['prompts'], 4)
        self.assertEqual(text_hash('caf\u00e9'), specs[('generation', 'bo', 'a')]['normalized_content_sha256'])
        for key in before:
            self.assertEqual(validate_row(before[key], specs, 'pair', 'before'), key)
            self.assertEqual(before[key]['prompt_token_sha256'], after[key]['prompt_token_sha256'])
        inputs[0]['cohort']['content_tokens'] = 4
        with self.assertRaises(ValueError):
            prepare_prompts(config, inputs, Tokenizer(), 100000)

    def test_strict_invalids_and_paired_delta(self):
        _, _, specs, _, before, after = fixture()
        for key, row in after.items():
            if key[0] == 'selection':
                row.update(prediction='Answer 1', parsed_label=None, selection_correct=False)
            else:
                row['prediction'] = ''
            validate_row(row, specs, 'pair', 'after')
        after = dict(reversed(list(after.items())))
        result = paired_statistics(before, after, {'seed': 42, 'resamples': 100})['bo']
        for metric in ('selection_accuracy', 'mean_article_chrF', 'char_lcs_f1'):
            self.assertEqual(result[metric]['after_minus_before']['mean'], -1)
            self.assertEqual(result[metric]['after_minus_before']['ci95'], [-1, -1])
        self.assertEqual(result['invalid_choice_rate']['after'], 1)
        self.assertEqual(result['empty_generation_rate']['after'], 1)

    def test_wrong_body_prompt_reference_and_candidate_order_rejected(self):
        _, _, specs, _, before, _ = fixture()
        original = before[('selection', 'bo', 'a')]
        for field in ('normalized_content_sha256', 'prompt_token_sha256', 'reference_sha256', 'choices_sha256', 'condition'):
            row = copy.deepcopy(original)
            row[field] = 'changed'
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_row(row, specs, 'pair', 'before')
        for mutation in ('choices', 'reference_title', 'parsed_label', 'stop_reason'):
            row = copy.deepcopy(original)
            if mutation == 'choices': row[mutation].reverse()
            elif mutation == 'reference_title': row[mutation] = 'wrong'
            elif mutation == 'parsed_label': row[mutation] = None
            else: row[mutation] = 'manual_stop'
            with self.subTest(field=mutation), self.assertRaises(ValueError):
                validate_row(row, specs, 'pair', 'before')

    def test_partial_duplicate_foreign_and_incomplete_condition_rejected(self):
        _, _, specs, _, before, _ = fixture()
        lines = [json.dumps(r)+'\n' for r in before.values()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.jsonl'
            path.write_text(''.join(lines), encoding='utf-8')
            self.assertEqual(set(read_predictions(path, specs, 'pair', 'before', True)), set(specs))
            for text in (''.join(lines)+lines[0], ''.join(lines).rstrip('\n')):
                path.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError): read_predictions(path, specs, 'pair', 'before')
            path.write_text(lines[0], encoding='utf-8')
            self.assertEqual(len(read_predictions(path, specs, 'pair', 'before')), 1)
            with self.assertRaises(ValueError): read_predictions(path, specs, 'pair', 'before', True)
            with self.assertRaises(ValueError): read_predictions(path, specs, 'different', 'before')

    def test_checkpoint_rule_rejects_incomplete_or_main_selected_checkpoint(self):
        spec = {'maximum_optimizer_updates': 300, 'optimizer_updates_per_epoch': 150, 'epochs': 2}
        validations = {str(e): {'macro_mean_example_nll': score} for e, score in enumerate([1., 2., 2.])}
        state = {'identity': 'train', 'global_update': 300, 'next_epoch': 2, 'next_micro_index': 0, 'validations': validations}
        completion = {'identity': 'train', 'optimizer_updates': 300, 'validation': validations,
                      'selected_epoch': 1, 'selected_checkpoint': 'checkpoints/update_00150'}
        self.assertEqual(validate_selection(completion, state, spec, 'train'), 1)
        for epoch in (0, 2):
            bad = {**completion, 'selected_epoch': epoch, 'selected_checkpoint': f'checkpoints/update_{epoch*150:05d}'}
            with self.assertRaises(ValueError): validate_selection(bad, state, spec, 'train')
        with self.assertRaises(ValueError): validate_selection(completion, {**state, 'global_update': 290}, spec, 'train')

    def test_pairing_rejects_missing_keys_or_changed_prompt(self):
        _, _, _, _, before, after = fixture()
        with self.assertRaises(ValueError): paired_statistics(before, {}, {'seed': 42, 'resamples': 10})
        after[next(iter(after))]['prompt_token_sha256'] = 'different'
        with self.assertRaises(ValueError): paired_statistics(before, after, {'seed': 42, 'resamples': 10})

    def test_unfinished_training_blocks_loader_for_both_conditions(self):
        import run_cmhg_qlora_eval as runner
        prepared = ({}, [], {}, 'train', {}, None, {}, {})
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / 'train'
            train.mkdir()
            for condition in ('before', 'after'):
                with patch.object(runner, 'TRAIN', train), patch.object(runner, 'RUN', Path(directory)/'eval'), \
                     patch.object(runner, 'selected_adapter', side_effect=ValueError('not complete')), \
                     patch.object(runner, 'load_inference_model') as loader:
                    with self.assertRaises(ValueError): runner.run_condition(condition, prepared)
                    loader.assert_not_called()


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    names = ['cmhg_qlora_eval.py', 'run_cmhg_qlora_eval.py', 'summarize_cmhg_qlora_eval.py', 'test_cmhg_qlora_eval.py']
    record = {'date_jst': '2026-12-07', 'tests_passed': result.testsRun, 'all_passed': True,
        'scope': 'synthetic CPU integrity/pairing/selection-gate checks; no generator or quality evaluation',
        'code_sha256': {'tools/'+name: file_hash(ROOT/'tools'/name) for name in names}}
    path = ROOT/'results/cmhg_qlora_eval_tests_v2.json'
    if path.exists():
        if read_json(path) != record: raise ValueError('Preserve existing test evidence; use a new version')
    else: write_json(path, record)
