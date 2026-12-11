"""Prepare on CPU; run each paired condition only after completed training."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, json_hash, read_json, strict_choice, write_json
from cmhg_qlora_eval import (DIRECTORY, RUN, TRAIN, TASKS, fixed_context, prepare_prompts,
                            read_predictions, selected_adapter, validate_row)
from run_cmhg_main import messages_for, run_lock


def preflight(prepare=False):
    config, inputs, training, train_identity = fixed_context()
    protocol = read_json(DIRECTORY / 'protocol.json')
    cache = ROOT / '.cache/huggingface/hub' / ('models--'+config['model_id'].replace('/', '--'))
    if cache.exists():
        os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoConfig, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['tokenizer_id'], revision=config['tokenizer_revision'], local_files_only=True)
    model_config = AutoConfig.from_pretrained(config['model_id'], revision=config['model_revision'], local_files_only=True)
    specs, summary = prepare_prompts(config, inputs, tokenizer, model_config.max_position_embeddings)
    if len(specs) != protocol['expected_predictions_per_condition']:
        raise ValueError('Unexpected evaluation size')
    if (config['max_new_tokens'] != {'selection': 8, 'generation': 384}
            or protocol['generate'] != {'do_sample': False, 'enable_thinking': False, 'generation_max_new_tokens': 384, 'selection_max_new_tokens': 8}):
        raise ValueError('Generation budget differs from fixed training/evaluation design')
    test_path = ROOT / 'results/cmhg_qlora_eval_tests_v2.json'
    test = read_json(test_path)
    for name, digest in test['code_sha256'].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError('CPU test evidence does not match current code')
    if test['tests_passed'] < 5 or not test['all_passed']:
        raise ValueError('Required evaluation integrity tests have not passed')
    sources = ['cmhg_qlora_eval.py', 'run_cmhg_qlora_eval.py', 'summarize_cmhg_qlora_eval.py',
               'test_cmhg_qlora_eval.py', 'cmhg_main_common.py', 'cmhg_qlora_training.py',
               'run_cmhg_main.py', 'evaluate_cmhg_outputs.py']
    frozen = {'config_id': protocol['config_id'], 'protocol_sha256': file_hash(DIRECTORY / 'protocol.json'),
        'training_implementation_sha256': file_hash(ROOT / 'experiments/cmhg_qlora_train_v1/implementation_freeze.json'),
        'main_freeze_sha256': file_hash(ROOT / 'experiments/cmhg_main_v1/freeze.json'),
        'test_evidence_sha256': file_hash(test_path), 'inputs': summary,
        'code_sha256': {'tools/'+name: file_hash(ROOT / 'tools' / name) for name in sources}}
    path = DIRECTORY / 'freeze.json'
    if path.exists():
        if read_json(path) != frozen:
            raise ValueError('Evaluation code or inputs changed; use a new configuration ID')
    elif prepare:
        write_json(path, frozen)
    else:
        raise ValueError('Run CPU tests and --prepare before generator execution')
    if prepare:
        report = {'date_jst': '2026-12-07', 'config_id': protocol['config_id'],
            'status': 'cpu_preparation_passed_generator_not_loaded', 'freeze_sha256': file_hash(path),
            'inputs': summary, 'cpu_tests_passed': test['tests_passed'],
            'expected_conditions': 2, 'expected_predictions_total': len(specs)*2,
            'training_completion_required_for_generation': True, 'quality_status': 'not evaluated'}
        report_path = ROOT / 'results/cmhg_qlora_eval_v1_preparation.json'
        if report_path.exists():
            if read_json(report_path) != report:
                raise ValueError('Existing preparation evidence differs')
        else:
            write_json(report_path, report)
    return config, inputs, training, train_identity, protocol, tokenizer, specs, frozen


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Existing immutable record differs: '+str(path))
    else:
        write_json(path, value)


def load_inference_model(config, adapter):
    """Same fresh inference base for both conditions. No k-bit preparation."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    model = AutoModelForCausalLM.from_pretrained(config['model_id'], revision=config['model_revision'],
        local_files_only=True, device_map={'': 0}, dtype=torch.bfloat16, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False), low_cpu_mem_usage=True)
    base_parameters = [(p, p.dtype) for p in model.parameters()]
    counts = Counter()
    for parameter, dtype in base_parameters:
        counts[str(dtype)] += parameter.numel()
    if model.get_input_embeddings().weight.dtype != torch.bfloat16 or model.get_output_embeddings().weight.dtype != torch.bfloat16:
        raise ValueError('Inference embeddings unexpectedly promoted')
    signature = {'base_parameter_numel_by_dtype': dict(counts), 'attention': model.config._attn_implementation,
        'generation_config': model.generation_config.to_dict(), 'base_model_revision': config['model_revision'],
        'base_route': 'NF4/bfloat16/no training preparation/double quant false/use_cache true'}
    if signature['attention'] != 'sdpa':
        raise ValueError('Attention differs from paired route')
    if adapter is not None:
        import peft
        model = peft.PeftModel.from_pretrained(model, adapter, is_trainable=False,
            autocast_adapter_dtype=True, strict_adapter_check='error')
        lora = [p for n, p in model.named_parameters() if 'lora_' in n]
        if not lora or any(p.dtype != torch.float32 for p in lora):
            raise ValueError('Expected FP32 adapter parameters')
    if any(p.dtype != dtype for p, dtype in base_parameters):
        raise ValueError('Adapter loading changed base dtypes')
    model.config.use_cache = True
    model.eval()
    model.requires_grad_(False)
    return model, signature


def run_condition(condition, prepared):
    config, inputs, training, train_identity, protocol, tokenizer, specs, frozen = prepared
    run = RUN / condition
    run.mkdir(parents=True, exist_ok=True)
    # A trainer holds this same lock. Neither condition runs alongside training.
    with run_lock(TRAIN / 'run.lock'), run_lock(RUN / 'run.lock'):
        adapter, selected_digest, completion = selected_adapter(training, train_identity)
        sys.path.insert(0, str(ROOT / '.cache/qlora_gate_deps'))
        import torch
        from transformers import set_seed
        dependencies = read_json(ROOT / 'results/cmhg_qlora_resource_gate_v1.json')['settings']['dependencies']
        for name, version in dependencies.items():
            if importlib.metadata.version(name) != version:
                raise ValueError('Dependency changed: '+name)
        environment = {'dependencies': dependencies, 'python': platform.python_version(),
                       'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}
        identity_data = {'evaluation_freeze_sha256': file_hash(DIRECTORY / 'freeze.json'),
                         'training_identity': train_identity, 'selected_commit_sha256': selected_digest,
                         'environment': environment}
        identity = json_hash(identity_data)
        manifest = {**identity_data, 'run_identity': identity, 'condition': condition,
                    'adapter_attached': condition == 'after', 'selected_epoch': completion['selected_epoch']}
        immutable_json(run / 'run_manifest.json', manifest)
        rows = read_predictions(run / 'predictions.jsonl', specs, identity, condition)
        done = run / 'completion.json'
        if done.exists():
            saved = read_json(done)
            if (len(rows) != len(specs) or saved['run_identity'] != identity
                    or saved['prediction_sha256'] != file_hash(run / 'predictions.jsonl')):
                raise ValueError('Completed condition changed')
            print(json.dumps({'already_complete': condition, 'predictions': len(rows)}), flush=True)
            return
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12*1024**3:
            raise RuntimeError('Require CUDA and 12 GiB free GPU before loading evaluation model')
        set_seed(config['seed'])
        model, signature = load_inference_model(config, adapter if condition == 'after' else None)
        immutable_json(run / 'inference_signature.json', signature)
        with (run / 'predictions.jsonl').open('a', encoding='utf-8', newline='\n') as handle:
            for entry in inputs:
                for task in TASKS:
                    key = (task, entry['language'], entry['article_id'])
                    if key in rows:
                        continue
                    tokens = tokenizer.apply_chat_template(messages_for(task, entry['article'], entry['choices']),
                        tokenize=True, add_generation_prompt=True, enable_thinking=False,
                        return_tensors='pt', return_dict=True)
                    if json_hash(tokens['input_ids'][0].tolist()) != specs[key]['prompt_token_sha256']:
                        raise ValueError('Execution prompt differs from prepared prompt')
                    tokens = tokens.to(model.device)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**tokens, max_new_tokens=config['max_new_tokens'][task],
                            do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize()
                    ids = generated[0, tokens['input_ids'].shape[1]:].tolist()
                    eos = model.generation_config.eos_token_id
                    eos_ids = [eos] if isinstance(eos, int) else (eos or [])
                    prediction = tokenizer.decode(ids, skip_special_tokens=True).strip()
                    parsed = strict_choice(prediction) if task == 'selection' else None
                    record = {**specs[key], 'config_id': protocol['config_id'], 'run_identity': identity,
                        'condition': condition, 'reference_title': entry['reference_title'], 'prediction': prediction,
                        'choices': entry['choices'] if task == 'selection' else None,
                        'parsed_label': parsed, 'selection_correct': parsed == entry['correct_label'] if task == 'selection' else None,
                        'clipped': False, 'generated_tokens': len(ids),
                        'stop_reason': 'eos' if ids and ids[-1] in eos_ids else 'max_new_tokens',
                        'seconds': time.perf_counter()-start, 'completed_at_utc': datetime.now(timezone.utc).isoformat()}
                    validate_row(record, specs, identity, condition)
                    handle.write(json.dumps(record, ensure_ascii=False)+'\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                    rows[key] = record
                    progress = {'condition': condition, 'completed': len(rows), 'expected': len(specs),
                                'updated_at_utc': record['completed_at_utc']}
                    try:
                        temporary = run / 'progress.tmp'
                        temporary.write_text(json.dumps(progress)+'\n', encoding='utf-8')
                        os.replace(temporary, run / 'progress.json')
                    except OSError as error:
                        print(json.dumps({'advisory_progress_error': type(error).__name__}), flush=True)
                    print(json.dumps(progress), flush=True)
        read_predictions(run / 'predictions.jsonl', specs, identity, condition, require_complete=True)
        immutable_json(done, {'run_identity': identity, 'condition': condition, 'predictions': len(rows),
            'prediction_sha256': file_hash(run / 'predictions.jsonl'),
            'inference_signature_sha256': file_hash(run / 'inference_signature.json')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true', help='Freeze CPU-verified implementation; no GPU/model load')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--condition', choices=['before', 'after'])
    args = parser.parse_args()
    prepared = preflight(prepare=args.prepare)
    print(json.dumps({'preflight': 'passed', **prepared[-1]['inputs'], 'generator_loaded': False}), flush=True)
    if args.prepare or args.preflight_only:
        return
    if args.condition is None:
        parser.error('--condition is required for GPU evaluation')
    run_condition(args.condition, prepared)


if __name__ == '__main__':
    main()
