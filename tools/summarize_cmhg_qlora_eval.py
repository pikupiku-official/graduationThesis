"""Export only complete, provenance-matched paired results; never select adapters."""

import json

from cmhg_main_common import ROOT, file_hash, read_json
from cmhg_qlora_eval import RUN, paired_statistics, read_predictions, selected_adapter
from run_cmhg_qlora_eval import immutable_json, preflight


def summarize():
    config, inputs, training, train_identity, protocol, tokenizer, specs, frozen = preflight()
    _, selected_digest, completion = selected_adapter(training, train_identity)
    manifests, rows, signatures, hashes = {}, {}, {}, {}
    for condition in ('before', 'after'):
        run = RUN / condition
        manifest = read_json(run / 'run_manifest.json')
        done = read_json(run / 'completion.json')
        if (manifest['condition'] != condition or manifest['adapter_attached'] != (condition == 'after')
                or manifest['selected_commit_sha256'] != selected_digest
                or manifest['training_identity'] != train_identity
                or manifest['evaluation_freeze_sha256'] != file_hash(ROOT / 'experiments/cmhg_qlora_eval_v1/freeze.json')
                or done['run_identity'] != manifest['run_identity'] or done['predictions'] != len(specs)
                or done['condition'] != condition):
            raise ValueError('Completed run provenance differs')
        hashes[condition] = file_hash(run / 'predictions.jsonl')
        if (hashes[condition] != done['prediction_sha256']
                or file_hash(run / 'inference_signature.json') != done['inference_signature_sha256']):
            raise ValueError('Completed inference artifacts changed')
        rows[condition] = read_predictions(run / 'predictions.jsonl', specs, manifest['run_identity'], condition, True)
        manifests[condition] = manifest
        signatures[condition] = read_json(run / 'inference_signature.json')
    if manifests['before']['run_identity'] != manifests['after']['run_identity'] or signatures['before'] != signatures['after']:
        raise ValueError('Paired inference route or environment differs')
    result = {'config_id': protocol['config_id'], 'run_identity': manifests['before']['run_identity'],
        'prediction_sha256': hashes, 'selected_epoch': completion['selected_epoch'],
        'selected_commit_sha256': selected_digest, 'validation': completion['validation'],
        'metric_note': protocol['primary_metrics'], 'comparison': protocol['comparison'],
        'languages': paired_statistics(rows['before'], rows['after'], protocol['bootstrap']),
        'semantic_review_status': 'not performed; string similarity does not establish content correctness',
        'limitations': ['one fixed model/adapter/cohort and seed; no training-seed uncertainty',
                       'article bootstrap on this fixed cohort; no causal localization of understanding versus generation',
                       'fresh paired before differs in implementation provenance from historical direct outputs']}
    immutable_json(ROOT / 'results/cmhg_qlora_eval_v1_results.json', result)
    print(json.dumps({'status': 'complete_paired_results_exported', 'selected_epoch': result['selected_epoch']}), flush=True)
    return result


if __name__ == '__main__':
    summarize()
