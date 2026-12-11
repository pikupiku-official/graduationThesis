"""Post-hoc input coverage/distribution audit; no rescoring or parameter tuning."""
import json
import math
from statistics import mean, median

from cmhg_main_common import ROOT, file_hash, read_json, write_json
from evaluate_cmhg_outputs import chrf_score
from run_cmhg_cino_bertscore import RUN, prepare, setup, source_rows


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + 1 + end) / 2
        start = end
    return result


def correlation(a, b):
    x, y = ranks(a), ranks(b)
    mx, my = mean(x), mean(y)
    divisor = math.sqrt(sum((v-mx)**2 for v in x) * sum((v-my)**2 for v in y))
    return sum((u-mx)*(v-my) for u, v in zip(x, y)) / divisor if divisor else None


def quantile(values, probability):
    values = sorted(values)
    p = (len(values)-1) * probability
    low = int(p)
    return values[low] + (values[min(low+1, len(values)-1)]-values[low]) * (p-low)


def main():
    tokenizer = setup()
    prepare(tokenizer)  # Require the unchanged metric/model/dependency freeze.
    rows, source = source_rows('historical_direct')
    summary_path = ROOT/'results/cmhg_cino_bertscore_v1_historical_direct.json'
    summary = read_json(summary_path)
    scores_path = RUN/'historical_direct/scores.jsonl'
    assert file_hash(scores_path) == summary['score_file_sha256']
    scores = [json.loads(line) for line in scores_path.read_text(encoding='utf-8').splitlines()]
    keyed = {(r['language'], r['article_id']): r for r in scores}
    assert len(scores) == len(keyed) == len(rows) == 1500
    result = dict(config_id='cmhg_cino_bertscore_v1', date_jst='2026-12-09',
        scope='Post-hoc tokenizer coverage, distributions and rank association; not a development-side adoption gate or semantic validation',
        source=source, summary_sha256=file_hash(summary_path),
        audit_code_sha256=file_hash(__file__), chrf_code_sha256=file_hash(ROOT/'tools/evaluate_cmhg_outputs.py'),
        tokenizer_class=type(tokenizer).__name__, unk_token_id=tokenizer.unk_token_id,
        languages={})
    for lang in ['bo', 'mn', 'ug']:
        subset = [r for r in rows if r['language'] == lang]
        token_data = {}
        for field in ['prediction', 'reference_title']:
            ids = [tokenizer.encode(r[field], add_special_tokens=False, truncation=False) for r in subset]
            counts = [sum(t == tokenizer.unk_token_id for t in seq) for seq in ids]
            total = sum(map(len, ids))
            token_data[field] = dict(n=len(ids), non_special_tokens=total, unknown_tokens=sum(counts),
                unknown_token_fraction=sum(counts)/total if total else 0,
                texts_containing_unknown=sum(v > 0 for v in counts),
                empty_token_sequences=sum(not v for v in ids))
        f1 = [keyed[(lang, r['article_id'])]['F1'] for r in subset]
        chrf = [chrf_score(r['prediction'], r['reference_title']) for r in subset]
        assert abs(mean(f1) - summary['languages'][lang]['F1']['mean']) < 1e-12
        result['languages'][lang] = dict(n=len(subset), tokenizer=token_data,
            F1_distribution=dict(min=min(f1), p05=quantile(f1, .05), median=median(f1), p95=quantile(f1, .95), max=max(f1)),
            spearman_chrf_cino_F1=correlation(chrf, f1))
    destination = ROOT/'results/cmhg_cino_bertscore_v1_audit.json'
    if destination.exists():
        assert read_json(destination) == result, 'Preserve earlier audit'
    else:
        write_json(destination, result)
    print(json.dumps({l: dict(spearman=v['spearman_chrf_cino_F1'], tokenizer=v['tokenizer']) for l,v in result['languages'].items()}))


if __name__ == '__main__':
    main()
