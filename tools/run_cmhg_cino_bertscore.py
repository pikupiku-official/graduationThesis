"""Score completed generations on CPU with a pinned contextual similarity metric."""

import argparse
import importlib.metadata
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from cmhg_main_common import ROOT, file_hash, json_hash, mean_ci, normalize, read_json, text_hash, write_json
from cmhg_qlora_eval import fixed_context
from run_cmhg_main import run_lock

DIRECTORY = ROOT/'experiments/cmhg_cino_bertscore_v1'
RUN = ROOT/'outputs/cmhg_cino_bertscore_v1'
MODEL = ROOT/'.cache/cino_hf/hub/models--hfl--cino-base-v2/snapshots/4e4eb5114da7a9eef6e3bcdeb997c20090afb4e8'
DEPENDENCIES = ROOT/'.cache/cino_metric_deps'


def setup():
    sys.path.insert(0, str(DEPENDENCIES))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['MPLCONFIGDIR'] = str(ROOT/'.cache/cino_metric_deps/mpl')
    os.environ['OMP_NUM_THREADS'] = '2'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=False, model_max_length=512)
    return tokenizer


def source_rows(condition):
    config, inputs, _, _ = fixed_context()
    directory = ROOT/'outputs/cmhg_main_v1_direct' if condition == 'historical_direct' else ROOT/'outputs/cmhg_qlora_eval_v1'/condition
    path = directory/('generation.jsonl' if condition == 'historical_direct' else 'predictions.jsonl')
    done = read_json(directory/'completion.json')
    digest = file_hash(path)
    expected_digest = done['prediction_sha256']['generation.jsonl'] if condition == 'historical_direct' else done['prediction_sha256']
    if digest != expected_digest:
        raise ValueError('Source prediction file changed')
    expected = {(r['language'], r['article_id']): r for r in inputs}
    values = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.endswith('\n'):
                raise ValueError('Incomplete source line')
            row = json.loads(line)
            if row['task'] != 'generation':
                continue
            key = (row['language'], row['article_id'])
            if key not in expected or key in values or row['run_identity'] != done['run_identity']:
                raise ValueError('Foreign or duplicate generation')
            original = expected[key]
            if (row['normalized_content_sha256'] != original['cohort']['normalized_content_sha256']
                    or text_hash(row['reference_title']) != text_hash(original['reference_title']) or row['clipped']):
                raise ValueError('Generation/source alignment differs')
            values[key] = {**row, 'prediction': normalize(row['prediction']), 'reference_title': normalize(row['reference_title'])}
    if set(values) != set(expected):
        raise ValueError('Require the complete 1500-example generation cohort')
    return [values[k] for k in sorted(values)], {'condition': condition, 'source_sha256': digest,
        'completion_sha256': file_hash(directory/'completion.json'), 'source_identity': done['run_identity']}


def token_lengths(rows, tokenizer, limit):
    lengths = {}
    for row in rows:
        if not row['reference_title']:
            raise ValueError('Empty reference')
        values = {name: len(tokenizer.encode(row[name], add_special_tokens=True, truncation=False))
                  for name in ['prediction', 'reference_title']}
        if any(n > limit for n in values.values()):
            raise ValueError('CINO input exceeds fixed limit; do not silently truncate')
        lengths[(row['language'], row['article_id'])] = values
    return lengths


def prepare(tokenizer):
    spec = read_json(DIRECTORY/'protocol.json')
    rows, source = source_rows('historical_direct')
    lengths = token_lengths(rows, tokenizer, spec['max_tokens_including_special'])
    versions = {name: importlib.metadata.version(name) for name in [
        'bert-score','sentencepiece','protobuf','torch','transformers','tokenizers','numpy','pandas','matplotlib','requests']}
    if versions['bert-score'] != spec['bert_score_distribution_version']:
        raise ValueError('BERTScore package differs')
    files = {p.name: file_hash(p) for p in MODEL.iterdir() if p.is_file()}
    names = ['run_cmhg_cino_bertscore.py', 'summarize_cmhg_cino_paired.py', 'cmhg_main_common.py', 'cmhg_qlora_eval.py', 'run_cmhg_main.py']
    frozen = {'config_id': spec['config_id'], 'protocol_sha256': file_hash(DIRECTORY/'protocol.json'),
        'model_file_sha256': files, 'dependencies': versions,
        'library_core_sha256': {name: file_hash(DEPENDENCIES/'bert_score'/name) for name in ['__init__.py','scorer.py','utils.py']},
        'main_freeze_sha256': file_hash(ROOT/'experiments/cmhg_main_v1/freeze.json'),
        'code_sha256': {'tools/'+name: file_hash(ROOT/'tools'/name) for name in names},
        'historical_preflight': {'source': source, 'n': len(rows),
            'max_tokens': max(n for values in lengths.values() for n in values.values()), 'truncated': 0}}
    path = DIRECTORY/'freeze.json'
    if path.exists():
        if read_json(path) != frozen:
            raise ValueError('Frozen CINO evaluation changed; use a new configuration ID')
    else:
        write_json(path, frozen)
    return spec, frozen


def scorer_for(spec):
    import torch
    from bert_score import BERTScorer
    torch.set_num_threads(spec['torch_threads'])
    torch.manual_seed(spec['seed'])
    scorer = BERTScorer(model_type=str(MODEL.relative_to(ROOT)), num_layers=spec['num_layers'],
        batch_size=spec['batch_size'], device='cpu', idf=False, rescale_with_baseline=False, use_fast_tokenizer=False)
    scorer._tokenizer.model_max_length = spec['max_tokens_including_special']
    scorer._model.float().eval()
    if torch.cuda.is_initialized():
        raise RuntimeError('CINO metric must not initialize CUDA during ongoing generation')
    return scorer


def score_batch(scorer, candidates, references):
    # Explicit empty policy; do not let a special-token-only embedding create a score.
    result = [(0., 0., 0.) for _ in candidates]
    nonempty = [i for i, text in enumerate(candidates) if text]
    if nonempty:
        p, r, f = scorer.score([candidates[i] for i in nonempty], [references[i] for i in nonempty], batch_size=scorer.batch_size)
        for index, a, b, c in zip(nonempty, p.tolist(), r.tolist(), f.tolist()):
            if not all(__import__('math').isfinite(x) for x in (a, b, c)):
                raise ValueError('Nonfinite CINO score')
            result[index] = (a, b, c)
    return result


def controls(scorer, rows, spec, directory):
    examples = []
    for lang in sorted({r['language'] for r in rows}):
        pool = sorted([r for r in rows if r['language'] == lang], key=lambda r: json_hash([spec['control_seed'],lang,r['article_id']]))[:10]
        for index, row in enumerate(pool):
            ref = row['reference_title']
            examples.append({'language':lang,'article_id':row['article_id'],'control':'identity','candidate':ref,'reference':ref})
            examples.append({'language':lang,'article_id':row['article_id'],'control':'wrong_reference','candidate':ref,'reference':pool[(index+1)%len(pool)]['reference_title']})
            match = __import__('re').search(r'[0-9]+',ref)
            if match:
                changed = ref[:match.start()]+str(int(match.group())+1)+ref[match.end():]
                examples.append({'language':lang,'article_id':row['article_id'],'control':'number_string_changed','candidate':changed,'reference':ref})
    results = score_batch(scorer,[r['candidate'] for r in examples],[r['reference'] for r in examples])
    detail = [{**row,'P':p,'R':r,'F1':f} for row,(p,r,f) in zip(examples,results)]
    if any(abs(row['F1']-1)>1e-5 for row in detail if row['control']=='identity'):
        raise ValueError('Identity-pair numerical sanity check failed')
    empty = score_batch(scorer,[''],[rows[0]['reference_title']])[0]
    if empty != (0.,0.,0.):
        raise ValueError('Empty policy failed')
    sample = rows[0]['reference_title']
    one = score_batch(scorer,[sample],[sample])[0]
    two = score_batch(scorer,[sample,sample],[sample,sample])[0]
    if any(abs(a-b)>1e-5 for a,b in zip(one,two)):
        raise ValueError('Batch consistency check failed')
    write_json(directory/'controls.json',{'scope':'synthetic diagnostics, not human validation; no setting selection from these scores',
        'identity_empty_batch_checks_passed':True,'records':detail})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--condition',choices=['historical_direct','before','after'],default='historical_direct')
    args = parser.parse_args()
    tokenizer = setup()
    spec, frozen = prepare(tokenizer)
    if args.prepare_only:
        print(json.dumps({'preflight':'passed','n':1500,'max_tokens':frozen['historical_preflight']['max_tokens'],'gpu_loaded':False}),flush=True)
        return
    rows, source = source_rows(args.condition)
    lengths = token_lengths(rows,tokenizer,spec['max_tokens_including_special'])
    directory = RUN/args.condition
    directory.mkdir(parents=True,exist_ok=True)
    with run_lock(RUN/'run.lock'):
        manifest = {'metric_freeze_sha256':file_hash(DIRECTORY/'freeze.json'),'source':source,'condition':args.condition}
        identity = json_hash(manifest)
        path = directory/'manifest.json'
        if path.exists():
            if read_json(path) != manifest: raise ValueError('Metric run changed')
        else: write_json(path,manifest)
        saved = {}
        output = directory/'scores.jsonl'
        expected = {(r['language'],r['article_id']):r for r in rows}
        if output.exists():
            for line in output.read_text(encoding='utf-8').splitlines(keepends=True):
                if not line.endswith('\n'): raise ValueError('Partial metric record; preserve before repair')
                row = json.loads(line); key=(row['language'],row['article_id'])
                if key not in expected or key in saved or row['identity']!=identity:
                    raise ValueError('Foreign/duplicate metric record')
                if row['prediction_sha256']!=text_hash(expected[key]['prediction']) or row['reference_sha256']!=text_hash(expected[key]['reference_title']):
                    raise ValueError('Scored text changed')
                saved[key]=row
        if len(saved)<len(rows) or not (directory/'controls.json').exists():
            scorer = scorer_for(spec)
            if not (directory/'controls.json').exists(): controls(scorer,rows,spec,directory)
            missing = [r for r in rows if (r['language'],r['article_id']) not in saved]
            with output.open('a',encoding='utf-8',newline='\n') as handle:
                for offset in range(0,len(missing),spec['batch_size']):
                    batch=missing[offset:offset+spec['batch_size']]
                    scores=score_batch(scorer,[r['prediction'] for r in batch],[r['reference_title'] for r in batch])
                    for row,(p,r,f) in zip(batch,scores):
                        key=(row['language'],row['article_id'])
                        value={'identity':identity,'language':key[0],'article_id':key[1],
                            'prediction_sha256':text_hash(row['prediction']),'reference_sha256':text_hash(row['reference_title']),
                            'P':p,'R':r,'F1':f,'tokens':lengths[key],'empty_prediction':not bool(row['prediction'])}
                        handle.write(json.dumps(value,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno())
                        saved[key]=value
                    print(json.dumps({'condition':args.condition,'completed':len(saved),'expected':len(rows)}),flush=True)
        if set(saved)!=set(expected): raise ValueError('Incomplete metric cohort')
        summary={'config_id':spec['config_id'],'condition':args.condition,'identity':identity,'source':source,
            'metric_freeze_sha256':file_hash(DIRECTORY/'freeze.json'),'score_file_sha256':file_hash(output),
            'interpretation':spec['interpretation'],'languages':{}}
        for lang in sorted({r['language'] for r in rows}):
            values=[r for r in saved.values() if r['language']==lang]
            summary['languages'][lang]={'n':len(values),'P_mean':sum(r['P'] for r in values)/len(values),
                'R_mean':sum(r['R'] for r in values)/len(values),
                'F1':mean_ci([r['F1'] for r in values],spec['bootstrap']['seed'],spec['bootstrap']['resamples']),
                'empty_predictions':sum(r['empty_prediction'] for r in values),'truncated':0}
        destination=ROOT/'results'/f"cmhg_cino_bertscore_v1_{args.condition}.json"
        if destination.exists():
            if read_json(destination)!=summary: raise ValueError('Existing metric report differs')
        else: write_json(destination,summary)
        print(json.dumps({'complete':args.condition,'scores':len(saved)}),flush=True)


if __name__=='__main__':
    main()
