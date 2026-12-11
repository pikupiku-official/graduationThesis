"""Sequence the frozen comparison in fresh processes; stop on any failure.

This launcher does not change the frozen inference code, data or settings.
The first stage checks adapter loading only, without any model generation.
"""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, read_json, write_json
from cmhg_qlora_eval import DIRECTORY, RUN, TRAIN, fixed_context, selected_adapter
from run_cmhg_main import run_lock


def commands():
    return [('adapter_route_check', ['tools/run_cmhg_qlora_eval_pipeline.py', '--check-route']),
            ('before', ['tools/run_cmhg_qlora_eval.py', '--condition', 'before']),
            ('after', ['tools/run_cmhg_qlora_eval.py', '--condition', 'after']),
            ('summarize', ['tools/summarize_cmhg_qlora_eval.py'])]


def sequence(stages, invoke, event):
    for name, arguments in stages:
        event(name, 'started')
        code = invoke(arguments)
        if code != 0:
            event(name, 'failed')
            raise RuntimeError(f'Stage {name} exited with code {code}; later stages were not run')
        event(name, 'completed')


def route_check(report_path):
    from run_cmhg_qlora_eval import preflight, load_inference_model
    prepared = preflight()
    config, _, training, train_identity, _, _, _, frozen = prepared
    with run_lock(TRAIN / 'run.lock'), run_lock(RUN / 'run.lock'):
        adapter, digest, completion = selected_adapter(training, train_identity)
        sys.path.insert(0, str(ROOT / '.cache/qlora_gate_deps'))
        import torch
        from transformers import set_seed
        dependencies = read_json(ROOT / 'results/cmhg_qlora_resource_gate_v1.json')['settings']['dependencies']
        for name, version in dependencies.items():
            if importlib.metadata.version(name) != version:
                raise ValueError('Dependency changed: '+name)
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12*1024**3:
            raise RuntimeError('Require CUDA and 12 GiB free before route check')
        set_seed(config['seed'])
        started = time.perf_counter()
        model, signature = load_inference_model(config, adapter)
        report = {'status': 'selected_adapter_load_and_dtype_checks_passed',
            'completed_at_utc': datetime.now(timezone.utc).isoformat(),
            'selected_epoch': completion['selected_epoch'], 'selected_commit_sha256': digest,
            'evaluation_freeze_sha256': file_hash(DIRECTORY / 'freeze.json'),
            'inference_signature': signature, 'seconds': time.perf_counter()-started,
            'scope': 'loading only; no forward, generation or model quality evaluation',
            'base_dtypes_unchanged': True, 'adapter_dtype': 'torch.float32'}
        write_json(report_path, report)
        print(json.dumps({'adapter_route_check': 'passed', 'selected_epoch': completion['selected_epoch']}), flush=True)
        del model
        torch.cuda.empty_cache()


def progress(value):
    try:
        temporary = RUN / f'pipeline_progress_{os.getpid()}.tmp'
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        os.replace(temporary, RUN / 'pipeline_progress.json')
    except OSError as error:
        print(json.dumps({'advisory_pipeline_progress_error': type(error).__name__}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-route', action='store_true')
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.check_route:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        route_check(RUN / f'adapter_route_check_{stamp}.json')
        return
    with run_lock(RUN / 'pipeline.lock'):
        _, _, training, identity = fixed_context()
        _, selected_digest, _ = selected_adapter(training, identity)
        freeze = read_json(DIRECTORY / 'freeze.json')
        for name, digest in freeze['code_sha256'].items():
            if file_hash(ROOT / name) != digest:
                raise ValueError('Frozen evaluation code changed: '+name)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        attempt = RUN / 'pipeline_attempts' / stamp
        attempt.mkdir(parents=True)
        plan = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
            'launcher_sha256': file_hash(ROOT / 'tools/run_cmhg_qlora_eval_pipeline.py'),
            'evaluation_freeze_sha256': file_hash(DIRECTORY / 'freeze.json'),
            'training_completion_sha256': file_hash(TRAIN / 'completion.json'),
            'selected_commit_sha256': selected_digest, 'stages': commands(),
            'policy': 'sequential fresh processes; stop on first failure; retain all artifacts; no automatic retry or condition changes'}
        write_json(attempt / 'plan.json', plan)
        finished = []

        def event(name, state):
            value = {'stage': name, 'status': state, 'pid': os.getpid(),
                     'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                     'attempt': str(attempt.relative_to(ROOT)).replace('\\', '/')}
            if state == 'completed':
                finished.append(name)
                write_json(attempt / (name+'_completed.json'), value)
            progress({**value, 'completed_stages': finished.copy()})
            print(json.dumps(value), flush=True)

        try:
            sequence(commands(), lambda arguments: subprocess.run([sys.executable, '-u', *arguments], cwd=ROOT).returncode, event)
            result_path = ROOT / 'results/cmhg_qlora_eval_v1_results.json'
            value = {'status': 'pipeline_complete', 'completed_stages': finished,
                     'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'result_sha256': file_hash(result_path)}
            write_json(attempt / 'completion.json', value)
            progress(value)
        except BaseException as error:
            failure = {'status': 'pipeline_failed', 'completed_stages': finished,
                       'failed_at_utc': datetime.now(timezone.utc).isoformat(),
                       'error_type': type(error).__name__, 'error': str(error)}
            write_json(attempt / 'failure.json', failure)
            progress(failure)
            raise


if __name__ == '__main__':
    main()
