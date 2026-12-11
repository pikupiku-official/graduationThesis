"""CPU-only manuscript/source consistency audit; no GPU or semantic judgments."""

import argparse
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cmhg_main_common import ROOT, file_hash, read_json, write_json

PAPER = ROOT / 'paper/卒業論文草稿.md'
LANGUAGES = [('bo', 'チベット語'), ('mn', '伝統モンゴル語'), ('ug', 'ウイグル語')]


def audit():
    text = PAPER.read_text(encoding='utf-8')
    sources = {name: read_json(ROOT / 'results' / (name+'.json')) for name in [
        'cmhg_main_v1_direct_summary', 'cmhg_selection_controls_v1_summary',
        'cmhg_pivot_gate_v1_summary', 'cmhg_main_v1_tokenization_audit', 'cmhg_qlora_train_v1_completion']}
    main = sources['cmhg_main_v1_direct_summary']
    controls = sources['cmhg_selection_controls_v1_summary']
    token = sources['cmhg_main_v1_tokenization_audit']
    checked_values = 0
    checks = []

    def table(start, end):
        section = text.split(start, 1)[1].split(end, 1)[0]
        return {cells[0]: cells for line in section.splitlines() if line.startswith('| ')
                and (cells := [c.strip() for c in line.split('|')[1:-1]])}

    def expect(cell, numbers):
        nonlocal checked_values
        actual = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', cell)]
        if actual != numbers:
            raise ValueError(f'Manuscript numeric mismatch: {cell!r} != {numbers}')
        checked_values += len(numbers)

    direct = table('## 4. 直接条件の本評価結果', '### 4.1.')
    paired = table('### 4.1.', '### 4.2.')
    order = table('### 4.2.', '### 4.3.')
    tokens = table('### 4.4.', '## 5.')
    pivot = table('## 5. 翻訳媒介', '## 6.')
    for language, label in LANGUAGES:
        item = main['languages'][language]
        row = direct[label]
        expect(row[1], [item['n']])
        score = item['selection_accuracy_bootstrap']
        expect(row[2], [round(100*score['mean'], 1), *[round(100*v, 1) for v in score['ci95']]])
        score = item['chrF_bootstrap']
        expect(row[3], [round(score['mean'], 3), *[round(v, 3) for v in score['ci95']]])
        count = item['generation']['hit_max_new_tokens_count']
        expect(row[4], [count, round(100*count/item['n'], 1)])
        c = controls['languages'][language]
        row = paired[label]
        expect(row[1], [round(100*c['with_article_mean_accuracy']['mean'], 2)])
        expect(row[2], [round(100*c['without_article_mean_accuracy']['mean'], 2)])
        expect(row[3], [round(100*c['paired_article_input_difference']['mean'], 2)])
        expect(row[4], [round(100*v, 2) for v in c['paired_article_input_difference']['ci95']])
        row = order[label]
        for position in range(1, 5):
            expect(row[position], [round(100*c['by_correct_position']['with_article'][str(position)]['accuracy'], 1)])
        d = c['order_diagnostics']['with_article']
        expect(row[5], [d['same_selected_candidate_all_four'], 500, round(100*d['same_selected_candidate_rate'], 1)])
        expect(row[6], [d['all_four_correct'], 500])
        t = token['languages'][language]
        row = tokens[label]
        expect(row[1], [round(t['body']['tokens_per_codepoint']['median'], 3)])
        expect(row[2], [round(t['reference']['tokens_per_codepoint']['median'], 3)])
        expect(row[3], [round(t['raw_reference_tokens']['median'], 1), round(t['raw_reference_tokens']['p95'], 1)])
        expect(row[4], [t['reference_text_over_budget_count'], 500])
        expect(row[5], [t['hit_limit_count'], 500, round(100*t['hit_limit_rate'], 1)])
        p = sources['cmhg_pivot_gate_v1_summary']['languages'][language]
        row = pivot[language]
        expect(row[1], [p['articles']])
        expect(row[2], [p['articles_with_operational_translation_flags']])
        expect(row[3], [p['downstream']['direct_explicit_target:generation']['n']])
    checks.append('all displayed numeric values in direct, controls, order, tokenization and translation tables match completed source reports')

    training = sources['cmhg_qlora_train_v1_completion']
    for epoch in range(3):
        score = training['validation'][str(epoch)]['macro_mean_example_nll']
        assert f'epoch{epoch}が{score:.6f}' in text
    assert 'epoch1・150更新' in text and training['selected_epoch'] == 1
    checks.append('training validation values and selected epoch match completion evidence; paired quality results remain pending')
    for name, digest in main['prediction_sha256'].items():
        assert file_hash(ROOT/'outputs/cmhg_main_v1_direct'/name) == digest
    assert file_hash(ROOT/'outputs/cmhg_selection_controls_v1/predictions.jsonl') == controls['prediction_sha256']
    assert file_hash(ROOT/'results/cmhg_main_v1_direct_summary.json') == token['main_summary_sha256']
    assert file_hash(ROOT/'outputs/cmhg_main_v1_direct/generation.jsonl') == token['prediction_sha256']
    assert file_hash(ROOT/'experiments/cmhg_main_v1/cohort.json') == token['cohort_sha256']
    assert file_hash(ROOT/'tools/analyze_cmhg_main_tokenization.py') == token['code_sha256']
    records_path = ROOT/'outputs/cmhg_main_v1_tokenization_audit/records.json'
    assert file_hash(records_path) == token['numeric_records_sha256']
    records = read_json(records_path)
    assert len(records) == 1500
    assert len({(r['language'], r['article_id']) for r in records}) == 1500
    for language, _ in LANGUAGES:
        items = [r for r in records if r['language'] == language]
        assert len(items) == 500
        t = token['languages'][language]
        for field in ['body', 'reference']:
            assert statistics.median(r[field]['tokens_per_codepoint'] for r in items) == t[field]['tokens_per_codepoint']['median']
        assert statistics.median(r['raw_reference_tokens'] for r in items) == t['raw_reference_tokens']['median']
        assert sum(r['raw_reference_tokens'] > 384 for r in items) == t['reference_text_over_budget_count']
        assert sum(r['generated_tokens_including_eos'] == 384 for r in items) == t['hit_limit_count']
    checks.append('source prediction hashes and tokenization provenance verified; medians and counts independently recalculated from 1500 numeric records')

    bibliography = (ROOT/'references/references.bib').read_text(encoding='utf-8')
    keys = re.findall(r'@\w+\{([^,]+),', bibliography)
    assert len(keys) == len(set(keys))
    references = text.split('## 参考文献', 1)[1].split('## 作業用の再現資料', 1)[0]
    dois = re.findall(r'https://doi\.org/([^\s]+)', references)
    for doi in dois:
        assert doi.rstrip('.') in bibliography
    checks.append('reference-list DOI entries are present in BibTeX and BibTeX keys are unique; internal consistency only')
    links = 0
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if '://' in target or target.startswith('#'):
            continue
        path = target.split('#')[0]
        assert not path or (PAPER.parent/path).exists(), target
        links += 1
    checks.append('all local manuscript link targets exist')
    assert '正解の参照見出しを別の入力項目として提示しなかった' in text
    assert '人・専門読者による生成・翻訳内容の評価は本研究では実施しない' in text
    assert '比較結果はまだない' in text
    checks.append('manuscript distinguishes reference-field omission from embedded reference text, AI analysis from human review, and completed training from pending paired quality evaluation')
    return {'audit_id': 'cmhg_manuscript_audit_v1', 'date_jst': datetime.now(timezone(timedelta(hours=9))).date().isoformat(),
        'scope': 'CPU consistency and editorial audit; no new model output, semantic judgment or full external literature verification',
        'manuscript_sha256': file_hash(PAPER), 'audit_code_sha256': file_hash(Path(__file__)),
        'source_report_sha256': {name: file_hash(ROOT/'results'/(name+'.json')) for name in sources},
        'bibtex_sha256': file_hash(ROOT/'references/references.bib'), 'numeric_table_values_checked': checked_values,
        'unique_bibtex_keys': len(keys), 'reference_dois_matched': len(dois), 'local_link_targets_checked': links,
        'status': 'declared_consistency_checks_passed', 'checks': checks,
        'remaining': ['formal university format/requirements', 'full paired adaptation evaluation',
                      'additional external literature coverage', 'final manuscript review after all results'],
        'human_or_expert_evaluation': 'outside study scope; not replaced by this audit'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', default='results/cmhg_manuscript_audit_v1.json')
    args = parser.parse_args()
    result = audit()
    path = (ROOT/args.report).resolve()
    path.relative_to((ROOT/'results').resolve())
    if path.exists():
        if read_json(path) != result:
            raise ValueError('Preserve prior audit snapshot; use a new --report filename')
    else:
        write_json(path, result)
    print(f"Consistency audit passed: {result['numeric_table_values_checked']} table values; {result['local_link_targets_checked']} local links")


if __name__ == '__main__':
    main()
