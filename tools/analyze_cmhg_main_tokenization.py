"""Post-hoc CPU-only tokenization audit of the frozen, completed main run.

No model weights, GPU calls, new generations, or changes to fixed experiments.
Public reports contain aggregates; article-level numeric records stay ignored.
"""

import argparse
import importlib.metadata
import json
import os
import statistics
from pathlib import Path

from analyze_cmhg_lengths import percentile
from cmhg_main_common import ROOT, file_hash, normalize, read_json, text_hash, write_json
from run_cmhg_main import load_inputs, verify_frozen
from summarize_cmhg_main import validate_predictions


def distribution(values):
    if not values:
        return None
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "p95": percentile(values, 95),
            "min": min(values), "max": max(values)}


def text_measures(text, tokenizer):
    clean = normalize(text)
    characters = len(clean)
    nonspace = sum(not char.isspace() for char in clean)
    tokens = len(tokenizer.encode(clean, add_special_tokens=False).ids)
    if not characters or not nonspace:
        raise ValueError("Unexpected empty source text")
    return {"codepoints": characters, "nonspace_codepoints": nonspace,
            "tokens": tokens, "tokens_per_codepoint": tokens/characters,
            "tokens_per_nonspace_codepoint": tokens/nonspace}


def save_unchanged_or_new(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Different existing audit; use a new name: {path}")
    else:
        write_json(path, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args()
    directory = ROOT/'experiments/cmhg_main_v1'
    verify_frozen(directory)
    config = read_json(directory/'protocol.json')
    summary_path = ROOT/'results/cmhg_main_v1_direct_summary.json'
    summary = read_json(summary_path)
    predictions_path = ROOT/'outputs/cmhg_main_v1_direct/generation.jsonl'
    if file_hash(predictions_path) != summary['prediction_sha256']['generation.jsonl']:
        raise ValueError('Completed main generation hash mismatch')
    records = [json.loads(line) for line in predictions_path.read_text(encoding='utf-8').splitlines()]
    cohort = read_json(directory/'cohort.json')
    validate_predictions(config, cohort, records, 'generation', summary['run_identity'])
    source = load_inputs(config, cohort, read_json(directory/'selection.json'),
                         read_json(directory/'audit.json'))
    predictions = {(row['language'], row['article_id']): row for row in records}
    if args.tokenizer_json:
        tokenizer_path = args.tokenizer_json
    else:
        relative = Path('models--'+config['tokenizer_id'].replace('/', '--'))/'snapshots'/config['tokenizer_revision']/'tokenizer.json'
        roots = [ROOT/'.cache/huggingface/hub', Path.home()/'.cache/huggingface/hub']
        tokenizer_path = next((base/relative for base in roots if (base/relative).is_file()), None)
        if tokenizer_path is None:
            raise FileNotFoundError('Pinned cached tokenizer JSON missing; supply --tokenizer-json')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    numeric_rows = []
    limit = config['max_new_tokens']['generation']
    for entry in source:
        key = (entry['language'], entry['article_id'])
        pred = predictions[key]
        raw_body_tokens = len(tokenizer.encode(entry['article'], add_special_tokens=False).ids)
        raw_reference_tokens = len(tokenizer.encode(entry['reference_title'], add_special_tokens=False).ids)
        if raw_body_tokens != entry['cohort']['content_tokens'] or raw_body_tokens != pred['raw_article_tokens']:
            raise ValueError('Tokenizer differs from frozen body token counts')
        if (pred['normalized_content_sha256'] != text_hash(entry['article'])
                or text_hash(pred['reference_title']) != text_hash(entry['reference_title'])
                or pred['max_new_tokens'] != limit or pred['clipped'] is not False):
            raise ValueError('Source/prediction alignment mismatch')
        if (pred['stop_reason'] not in ('eos', 'max_new_tokens')
                or (pred['stop_reason'] == 'max_new_tokens' and pred['generated_tokens'] != limit)):
            raise ValueError('Unexpected stopping metadata')
        row = {'language': key[0], 'article_id': key[1],
               'raw_body_tokens': raw_body_tokens, 'raw_reference_tokens': raw_reference_tokens,
               'body': text_measures(entry['article'], tokenizer),
               'reference': text_measures(entry['reference_title'], tokenizer),
               'prediction': text_measures(pred['prediction'], tokenizer),
               'generated_tokens_including_eos': pred['generated_tokens'],
               'stop_reason': pred['stop_reason']}
        numeric_rows.append(row)
    if len(numeric_rows) != 1500:
        raise ValueError('Unexpected main sample size')
    languages = {}
    for lang in config['languages']:
        rows = [row for row in numeric_rows if row['language'] == lang]
        if len(rows) != 500:
            raise ValueError('Unexpected language sample size')
        hit = [row for row in rows if row['stop_reason'] == 'max_new_tokens']
        known_hit_count = summary['languages'][lang]['generation_stop_reasons'].get('max_new_tokens', 0)
        if len(hit) != known_hit_count:
            raise ValueError('Stop count differs from published main summary')
        lang_summary = {'n': len(rows),
                        'raw_body_tokens': distribution([r['raw_body_tokens'] for r in rows]),
                        'raw_reference_tokens': distribution([r['raw_reference_tokens'] for r in rows]),
                        'reference_text_over_budget_count': sum(r['raw_reference_tokens'] > limit for r in rows),
                        'reference_text_plus_one_eos_over_budget_count': sum(r['raw_reference_tokens']+1 > limit for r in rows),
                        'hit_limit_count': len(hit), 'hit_limit_rate': len(hit)/len(rows),
                        'hit_limit_reference_text_fits_budget_count': sum(r['raw_reference_tokens'] <= limit for r in hit),
                        'hit_limit_reference_text_plus_eos_fits_budget_count': sum(r['raw_reference_tokens']+1 <= limit for r in hit)}
        for field in ('body', 'reference', 'prediction'):
            lang_summary[field] = {metric: distribution([r[field][metric] for r in rows])
                                  for metric in ('codepoints', 'nonspace_codepoints', 'tokens',
                                                 'tokens_per_codepoint', 'tokens_per_nonspace_codepoint')}
        lang_summary['stopping_subgroups'] = {}
        for reason in ('eos', 'max_new_tokens'):
            group = [r for r in rows if r['stop_reason'] == reason]
            lang_summary['stopping_subgroups'][reason] = {
                'n': len(group),
                'raw_reference_tokens': distribution([r['raw_reference_tokens'] for r in group]),
                'reference_tokens_per_codepoint': distribution([r['reference']['tokens_per_codepoint'] for r in group]),
                'prediction_codepoints': distribution([r['prediction']['codepoints'] for r in group]),
                'prediction_reference_codepoint_ratio': distribution([r['prediction']['codepoints']/r['reference']['codepoints'] for r in group])}
        languages[lang] = lang_summary
        print(json.dumps({'language': lang, 'body_tokens_per_codepoint_median': lang_summary['body']['tokens_per_codepoint']['median'],
                          'reference_tokens_per_codepoint_median': lang_summary['reference']['tokens_per_codepoint']['median'],
                          'reference_tokens_median': lang_summary['raw_reference_tokens']['median'],
                          'reference_tokens_p95': lang_summary['raw_reference_tokens']['p95'],
                          'reference_text_over_budget_count': lang_summary['reference_text_over_budget_count'],
                          'hit_limit_count': len(hit), 'hit_limit_rate': len(hit)/len(rows),
                          'hit_limit_reference_text_plus_eos_fits_budget_count': lang_summary['hit_limit_reference_text_plus_eos_fits_budget_count']}), flush=True)
    audit = {'analysis_id': 'cmhg_main_v1_tokenization_audit_v1',
             'purpose': 'Post-hoc descriptive audit; not a causal test, new generation, or quality validation',
             'audit_date_jst': '2026-12-08', 'dataset_revision': config['dataset_revision'],
             'tokenizer_model': config['tokenizer_id'], 'tokenizer_revision': config['tokenizer_revision'],
             'tokenizer_json_sha256': file_hash(tokenizer_path),
             'tokenizers_version': importlib.metadata.version('tokenizers'),
             'code_sha256': file_hash(Path(__file__)), 'main_run_identity': summary['run_identity'],
             'prediction_sha256': file_hash(predictions_path), 'main_summary_sha256': file_hash(summary_path),
             'cohort_sha256': file_hash(directory/'cohort.json'), 'generation_budget': limit,
             'metric_definition': 'Tokenize standalone NFC/whitespace-collapsed/stripped text, no special tokens; Unicode codepoints, not grapheme clusters. Article-level ratios summarized by language. Nonspace variant changes only the denominator.',
             'validation': {'main_freeze_verified': True, 'source_csv_hashes_verified': True,
                            'prediction_hash_verified': True, 'nfc_source_alignment_verified': True,
                            'all_1500_body_token_counts_match_original_and_cohort': True,
                            'all_stop_counts_match_published_summary': True,
                            'gpu_model_loaded': False, 'new_generations': 0},
             'languages': languages,
             'limitations': ['Codepoints do not represent equal semantic content across languages, nor equal visual characters.',
                             'Language groups differ in document genre, article/title lengths and content; this is not parallel text.',
                             'The fixed main set excludes bodies over 8192 tokens and is not representative of all CMHG articles.',
                             'Reference text plus one EOS is a standalone budget diagnostic, not a guarantee about the model-generated title or chat-boundary tokenization.',
                             'Output text retokenization excludes EOS and may differ from original generation token counts.',
                             'Associations do not establish tokenization as the cause of stopping or quality differences.']}
    numeric_path = ROOT/'outputs/cmhg_main_v1_tokenization_audit/records.json'
    save_unchanged_or_new(numeric_path, numeric_rows)
    audit['numeric_records_sha256'] = file_hash(numeric_path)
    report_path = ROOT/'results/cmhg_main_v1_tokenization_audit.json'
    save_unchanged_or_new(report_path, audit)
    names = {'bo': 'チベット語', 'mn': 'モンゴル語', 'ug': 'ウイグル語'}
    lines = ['# 本評価1500記事のトークン化・出力上限監査', '',
             '確認日：2026年12月8日。本評価の固定集合・保存済み生成を事後的にCPUで分析した。新たな生成、GPU実験、固定設定の変更は行っていない。', '',
             f"tokenizer：{config['tokenizer_id']}、revision `{config['tokenizer_revision']}`。tokenizers {audit['tokenizers_version']}。", '',
             '本文・参照見出しはNFC正規化、連続空白統一、前後空白除去後の文字列を、特殊tokenなしでtokenizeした。文字はUnicodeコードポイント数で、見た目の文字や情報量の等価性は意味しない。比率は各記事のtoken数÷文字数の中央値。元見出しtoken数の列は入力時と同じ前後空白除去のみで数えた。', '',
             '| 言語 | n | 本文 token/文字 中央値 | 元見出し token/文字 中央値 | 元見出しtoken数 中央値 / p95 | 元見出し384token超 | 生成上限到達 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for lang, r in languages.items():
        lines.append(f"| {names[lang]} | {r['n']} | {r['body']['tokens_per_codepoint']['median']:.3f} | {r['reference']['tokens_per_codepoint']['median']:.3f} | {r['raw_reference_tokens']['median']:.1f} / {r['raw_reference_tokens']['p95']:.1f} | {r['reference_text_over_budget_count']} | {r['hit_limit_count']} ({r['hit_limit_rate']:.1%}) |")
    lines += ['', '## 上限到達例と元見出しの長さ', '']
    for lang, r in languages.items():
        lines.append(f"- {names[lang]}：生成上限到達{r['hit_limit_count']}件のうち、元見出し単独＋終了記号1個が384token以内に収まるものは{r['hit_limit_reference_text_plus_eos_fits_budget_count']}件。")
    lines += ['', '元見出しの長さは、生成が同じ長さで終わるはずという仮定を意味しない。上限延長で自然終了するかは未検証であり、これだけで停止失敗や意味的誤りと確定しない。', '',
              '## 確認した来歴', '',
              '- 固定設定・cohort・候補・監査と原CSVハッシュを照合。本文・参照はNFC正規化ハッシュで対応確認した。',
              '- 生成1500件のファイルハッシュ・ID完全性・重複なし・run identityを確認した。',
              '- 固定14B tokenizer.jsonで再計算した本文1500件のtoken数は、cohortと実行時記録の両方に全件一致した。',
              '- 上限到達件数は既存の本評価集計60・70・3件と一致した。', '',
              '## 解釈と限界', '',
              'token/文字の差と元見出し自体の長さは、同じ384token上限が言語間で同等の余裕を与えない可能性を点検する材料である。言語差には資料種別・記事長・内容・情報密度も交絡する。本文8192token以下に選んだ集合であり、他言語の等価な翻訳文を比較した実験ではないため、言語固有の効率順位や上限到達の因果原因は確定しない。', '',
              '空白を除いた文字数を分母にする感度集計、平均・中央値・p95、EOS停止／上限停止別の集計はJSONに保存した。生成文字列の再tokenize値はEOSを含まず、元の生成token数とは区別する。', '',
              '詳細数値のみの記録はGit対象外の `outputs/cmhg_main_v1_tokenization_audit/records.json`。本文・見出し・生成文は公開集計へ複製していない。', '',
              '```powershell', '.\\.venv\\Scripts\\python.exe tools/analyze_cmhg_main_tokenization.py', '```', '']
    markdown = '\n'.join(lines)
    md_path = ROOT/'results/cmhg_main_v1_tokenization_audit.md'
    if md_path.exists():
        if md_path.read_text(encoding='utf-8') != markdown:
            raise ValueError('Different existing Markdown audit; use a new name')
    else:
        md_path.write_text(markdown, encoding='utf-8')


if __name__ == '__main__':
    main()
