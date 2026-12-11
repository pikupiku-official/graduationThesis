"""Summarize the prespecified CINO controls without changing metric settings."""
from collections import Counter
from statistics import mean

from cmhg_main_common import ROOT, file_hash, read_json, write_json


def main():
    path = ROOT/'outputs/cmhg_cino_bertscore_v1/historical_direct/controls.json'
    controls = read_json(path)
    source = ROOT/'results/cmhg_cino_bertscore_v1_historical_direct.json'
    result = read_json(source)
    scores = ROOT/'outputs/cmhg_cino_bertscore_v1/historical_direct/scores.jsonl'
    assert file_hash(scores) == result['score_file_sha256']
    assert controls['identity_empty_batch_checks_passed'] is True
    report = dict(config_id='cmhg_cino_bertscore_v1', date_jst='2026-12-09',
        controls_sha256=file_hash(path), historical_summary_sha256=file_hash(source),
        exporter_sha256=file_hash(__file__), languages={},
        interpretation='High off-diagonal reference similarity and weak response to three decimal-string perturbations; descriptive controls, not validated factuality discrimination. No layer/IDF/rescaling changes made after observing these scores.')
    for lang in ['bo', 'mn', 'ug']:
        rows = [r for r in controls['records'] if r['language'] == lang]
        out = {}
        for control in sorted({r['control'] for r in rows}):
            values = [r['F1'] for r in rows if r['control'] == control]
            out[control] = dict(n=len(values), F1_mean=mean(values), F1_min=min(values), F1_max=max(values))
        assert out['identity']['n'] == out['wrong_reference']['n'] == 10
        report['languages'][lang] = out
    assert sum(v.get('number_string_changed', {}).get('n', 0) for v in report['languages'].values()) == 3
    destination = ROOT/'results/cmhg_cino_bertscore_v1_diagnostics.json'
    if destination.exists():
        assert read_json(destination) == report, 'Preserve prior diagnostics'
    else:
        write_json(destination, report)
    print('CINO diagnostics exported: 30 identity, 30 shifted-reference and 3 decimal-string perturbation pairs')


if __name__ == '__main__':
    main()
