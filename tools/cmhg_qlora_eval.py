"""Integrity and paired statistics for the prospective adaptation comparison."""

import json
from collections import Counter

from cmhg_main_common import ROOT, file_hash, json_hash, mean_ci, normalize, read_json, strict_choice, text_hash
from cmhg_qlora_training import scan_checkpoints, selected_epoch
from evaluate_cmhg_outputs import chrf_score, lcs_f1
from run_cmhg_main import load_inputs, messages_for, validate_prompt_length, verify_frozen

DIRECTORY = ROOT / 'experiments/cmhg_qlora_eval_v1'
TRAIN = ROOT / 'outputs/cmhg_qlora_train_v1'
RUN = ROOT / 'outputs/cmhg_qlora_eval_v1'
TASKS = ('selection', 'generation')


def fixed_context():
    config = read_json(ROOT / 'experiments/cmhg_main_v1/protocol.json')
    main_dir = ROOT / 'experiments/cmhg_main_v1'
    verify_frozen(main_dir)
    implementation_path = ROOT / 'experiments/cmhg_qlora_train_v1/implementation_freeze.json'
    implementation = read_json(implementation_path)
    design_path = ROOT / 'experiments/cmhg_qlora_train_v1/freeze.json'
    design = read_json(design_path)
    train_spec = read_json(design_path.parent / 'protocol.json')
    if (file_hash(design_path) != implementation['design_freeze_sha256']
            or file_hash(design_path.parent / 'protocol.json') != design['protocol_sha256']
            or file_hash(ROOT / 'results/cmhg_qlora_resource_gate_v1.json') != design['resource_report_sha256']
            or file_hash(ROOT / 'experiments/cmhg_qlora_data_v2/freeze.json') != design['data_freeze_sha256']):
        raise ValueError('Training design changed')
    for name, digest in implementation['code_sha256'].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError('Frozen training code changed')
    if train_spec['model_revision'] != config['model_revision']:
        raise ValueError('Training/evaluation base revision mismatch')
    inputs = load_inputs(config, read_json(main_dir / 'cohort.json'), read_json(main_dir / 'selection.json'), read_json(main_dir / 'audit.json'))
    return config, inputs, train_spec, json_hash(implementation)


def prepare_prompts(config, inputs, tokenizer, context_limit):
    """CPU-only tokenization: retain digests, never load a generator."""
    specs = {}
    maxima = {task: 0 for task in TASKS}
    for entry in inputs:
        count = len(tokenizer.encode(entry['article'], add_special_tokens=False))
        if count != entry['cohort']['content_tokens'] or count > config['article_token_budget']:
            raise ValueError('Body tokenization changed')
        for task in TASKS:
            encoded = tokenizer.apply_chat_template(messages_for(task, entry['article'], entry['choices']),
                tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True)
            size = validate_prompt_length(encoded, config['max_new_tokens'][task], context_limit)
            key = (task, entry['language'], entry['article_id'])
            if key in specs:
                raise ValueError('Duplicate prompt key')
            specs[key] = {'task': task, 'language': entry['language'], 'article_id': entry['article_id'],
                'normalized_content_sha256': text_hash(entry['article']), 'reference_sha256': text_hash(entry['reference_title']),
                'choices_sha256': json_hash(entry['choices']) if task == 'selection' else None,
                'correct_label': entry['correct_label'] if task == 'selection' else None,
                'prompt_token_sha256': json_hash(encoded['input_ids']), 'actual_prompt_tokens': size,
                'max_new_tokens': config['max_new_tokens'][task], 'raw_article_tokens': count}
            maxima[task] = max(maxima[task], size)
    return specs, {'prompts': len(specs), 'max_prompt_tokens': maxima,
                   'prompt_manifest_sha256': json_hash([specs[k] for k in sorted(specs)])}


def validate_row(row, specs, identity, condition):
    key = (row['task'], row['language'], row['article_id'])
    if key not in specs or row['run_identity'] != identity or row['condition'] != condition:
        raise ValueError('Foreign prediction or condition')
    expected = specs[key]
    if any(row.get(name) != value for name, value in expected.items()):
        raise ValueError('Prediction input/provenance mismatch')
    if text_hash(row['reference_title']) != expected['reference_sha256'] or row.get('clipped') is not False:
        raise ValueError('Reference changed or input clipped')
    if (json_hash(row['choices']) if row['task'] == 'selection' else None) != expected['choices_sha256']:
        raise ValueError('Candidate content or ordering changed')
    parsed = strict_choice(row['prediction']) if row['task'] == 'selection' else None
    correct = parsed == expected['correct_label'] if row['task'] == 'selection' else None
    if row['parsed_label'] != parsed or row['selection_correct'] != correct:
        raise ValueError('Strict parsing mismatch')
    if (not isinstance(row['generated_tokens'], int) or not 0 <= row['generated_tokens'] <= expected['max_new_tokens']
            or row['stop_reason'] not in ('eos', 'max_new_tokens')
            or (row['stop_reason'] == 'max_new_tokens' and row['generated_tokens'] != expected['max_new_tokens'])):
        raise ValueError('Invalid token/stop metadata')
    return key


def read_predictions(path, specs, identity, condition, require_complete=False):
    result = {}
    if path.exists():
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                if not line.endswith('\n'):
                    raise ValueError('Incomplete trailing record; preserve it before repair')
                row = json.loads(line)
                key = validate_row(row, specs, identity, condition)
                if key in result:
                    raise ValueError('Duplicate prediction')
                result[key] = row
    if require_complete and set(result) != set(specs):
        raise ValueError('Incomplete condition')
    return result


def validate_selection(completion, state, spec, identity):
    epoch = selected_epoch(state['validations'])
    if (completion['identity'] != identity or state['identity'] != identity
            or completion['optimizer_updates'] != spec['maximum_optimizer_updates']
            or state['global_update'] != spec['maximum_optimizer_updates']
            or state['next_epoch'] != spec['epochs'] or state['next_micro_index'] != 0
            or set(state['validations']) != {'0', '1', '2'}
            or completion['validation'] != state['validations'] or completion['selected_epoch'] != epoch
            or completion['selected_checkpoint'] != f"checkpoints/update_{epoch*spec['optimizer_updates_per_epoch']:05d}"):
        raise ValueError('Training is incomplete or checkpoint selection differs from validation rule')
    return epoch


def selected_adapter(spec, identity):
    completion = read_json(TRAIN / 'completion.json')
    entries = scan_checkpoints(TRAIN, identity)
    if not entries:
        raise ValueError('No completed training checkpoint')
    validate_selection(completion, entries[-1][1], spec, identity)
    path = TRAIN / completion['selected_checkpoint']
    digest = file_hash(path / 'commit.json')
    if digest != completion['selected_commit_sha256']:
        raise ValueError('Selected checkpoint commit changed')
    for name, expected in read_json(path / 'commit.json')['files'].items():
        if file_hash(path / name) != expected:
            raise ValueError('Selected adapter or resume state changed')
    return path / 'adapter', digest, completion


def paired_statistics(before, after, bootstrap):
    if not before or set(before) != set(after):
        raise ValueError('Pairing requires identical complete keys')
    values = {}
    for key in sorted(before):
        b, a = before[key], after[key]
        for name in ('normalized_content_sha256', 'reference_sha256', 'choices_sha256', 'prompt_token_sha256', 'max_new_tokens'):
            if a[name] != b[name]:
                raise ValueError('Paired inputs differ')
        task, lang, _ = key
        if task == 'selection':
            measures = {'selection_accuracy': (float(b['selection_correct']), float(a['selection_correct'])),
                        'invalid_choice_rate': (float(b['parsed_label'] is None), float(a['parsed_label'] is None))}
        else:
            measures = {'mean_article_chrF': (chrf_score(b['prediction'], b['reference_title']), chrf_score(a['prediction'], a['reference_title'])),
                        'char_lcs_f1': (lcs_f1(b['prediction'], b['reference_title']), lcs_f1(a['prediction'], a['reference_title'])),
                        'empty_generation_rate': (float(not normalize(b['prediction'])), float(not normalize(a['prediction']))),
                        'generation_token_limit_rate': (float(b['generated_tokens'] == b['max_new_tokens']), float(a['generated_tokens'] == a['max_new_tokens']))}
        for metric, pair in measures.items():
            values.setdefault(lang, {}).setdefault(metric, []).append(pair)
    return {lang: {metric: {'n': len(pairs), 'before': sum(p[0] for p in pairs)/len(pairs),
                'after': sum(p[1] for p in pairs)/len(pairs),
                'after_minus_before': mean_ci([p[1]-p[0] for p in pairs], bootstrap['seed'], bootstrap['resamples'])}
            for metric, pairs in metrics.items()} for lang, metrics in values.items()}
