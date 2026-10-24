"""Evaluate CMHG generation and selection prediction JSONL files.

The metrics are intentionally lightweight and dependency-free so the evaluation
pipeline can run in the thesis environment without adding packages.

Generation metrics are string-similarity diagnostics, not semantic correctness:
- chrF-style character n-gram F-score, beta=2
- character LCS F1 against the reference headline
- invalid/format indicators
Selection metrics are exact option-label accuracy and invalid-label rate.
"""

import argparse
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def normalize_text(value):
    value = unicodedata.normalize("NFC", value or "")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def char_ngrams(value, n):
    chars = list(value)
    if len(chars) < n:
        return Counter()
    return Counter("".join(chars[i:i + n]) for i in range(len(chars) - n + 1))


def chrf_score(pred, ref, max_n=6, beta=2.0):
    pred = normalize_text(pred)
    ref = normalize_text(ref)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    precisions = []
    recalls = []
    for n in range(1, max_n + 1):
        p_grams = char_ngrams(pred, n)
        r_grams = char_ngrams(ref, n)
        if not p_grams or not r_grams:
            continue
        overlap = sum((p_grams & r_grams).values())
        precisions.append(overlap / sum(p_grams.values()))
        recalls.append(overlap / sum(r_grams.values()))
    if not precisions or not recalls:
        return 0.0
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    if precision == 0 and recall == 0:
        return 0.0
    beta2 = beta * beta
    return (1 + beta2) * precision * recall / (beta2 * precision + recall)


def lcs_len(a, b):
    # two-row DP over characters
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def lcs_f1(pred, ref):
    pred = normalize_text(pred)
    ref = normalize_text(ref)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    lcs = lcs_len(pred, ref)
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision == 0 and recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def has_latin_or_cyrillic(text):
    return bool(re.search(r"[A-Za-z\u0400-\u04FF]", text or ""))


def summarize_numbers(values):
    if not values:
        return {"n": 0}
    values = sorted(values)
    def pct(p):
        if len(values) == 1:
            return values[0]
        rank = (len(values) - 1) * p / 100
        lo = math.floor(rank)
        hi = math.ceil(rank)
        if lo == hi:
            return values[lo]
        return values[lo] + (values[hi] - values[lo]) * (rank - lo)
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "median": statistics.median(values),
        "p90": pct(90),
        "min": values[0],
        "max": values[-1],
    }


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def evaluate_generation(rows, selection_records=None):
    selection_by_key = {}
    if selection_records:
        selection_by_key = {
            (str(row.get("language")), str(row.get("article_id"))): row
            for row in selection_records
        }

    by_lang = defaultdict(list)
    records = []
    for row in rows:
        pred = normalize_text(row.get("prediction", ""))
        ref = normalize_text(row.get("reference_title", ""))
        chrf = chrf_score(pred, ref)
        lcs = lcs_f1(pred, ref)
        length_ratio = (len(pred) / len(ref)) if ref else None
        key = (str(row.get("language")), str(row.get("article_id")))
        selection = selection_by_key.get(key, {})
        rec = {
            "language": row["language"],
            "article_id": row["article_id"],
            "chrf": chrf,
            "char_lcs_f1": lcs,
            "chrf_minus_lcs": chrf - lcs,
            "empty": not bool(pred),
            "hit_max_new_tokens": row.get("generated_tokens") == row.get("max_new_tokens"),
            "clipped_input": bool(row.get("clipped")),
            "generated_tokens": row.get("generated_tokens"),
            "reference_characters": len(ref),
            "prediction_characters": len(pred),
            "prediction_reference_char_ratio": length_ratio,
            "has_latin_or_cyrillic": has_latin_or_cyrillic(pred),
            "seconds": row.get("seconds"),
            "selection_correct": selection.get("selection_correct"),
            "selection_parsed_label": selection.get("parsed_label"),
            "selection_correct_label": selection.get("correct_label"),
            "reference_title": ref,
            "prediction": pred,
        }
        records.append(rec)
        by_lang[row["language"]].append(rec)
    summary = {}
    for lang, items in by_lang.items():
        summary[lang] = {
            "n": len(items),
            "chrF": summarize_numbers([x["chrf"] for x in items]),
            "char_lcs_f1": summarize_numbers([x["char_lcs_f1"] for x in items]),
            "chrf_minus_lcs": summarize_numbers([x["chrf_minus_lcs"] for x in items]),
            "prediction_reference_char_ratio": summarize_numbers([x["prediction_reference_char_ratio"] for x in items if x["prediction_reference_char_ratio"] is not None]),
            "empty_count": sum(x["empty"] for x in items),
            "hit_max_new_tokens_count": sum(x["hit_max_new_tokens"] for x in items),
            "clipped_input_count": sum(x["clipped_input"] for x in items),
            "latin_or_cyrillic_count": sum(x["has_latin_or_cyrillic"] for x in items),
            "selection_correct_generation_low_chrf_count": sum(x.get("selection_correct") is True and x["chrf"] < 0.30 for x in items),
            "generated_tokens": summarize_numbers([x["generated_tokens"] for x in items if x["generated_tokens"] is not None]),
            "seconds": summarize_numbers([x["seconds"] for x in items if x["seconds"] is not None]),
        }
    return {"task": "generation", "summary": summary, "records": records}


def compact_example(rec):
    keep = [
        "language", "article_id", "chrf", "char_lcs_f1", "chrf_minus_lcs",
        "prediction_reference_char_ratio", "generated_tokens", "hit_max_new_tokens",
        "has_latin_or_cyrillic", "selection_correct", "selection_parsed_label",
        "selection_correct_label", "reference_title", "prediction",
    ]
    return {key: rec.get(key) for key in keep}


def select_generation_examples(records, k=5):
    by_lang = defaultdict(list)
    for rec in records:
        by_lang[rec["language"]].append(rec)

    examples = {}
    for lang, items in by_lang.items():
        items = list(items)
        by_chrf = sorted(items, key=lambda x: x["chrf"])
        mid = sorted(items, key=lambda x: abs(x["chrf"] - statistics.median([r["chrf"] for r in items])))
        examples[lang] = {
            "high_chrf": [compact_example(x) for x in by_chrf[-k:][::-1]],
            "middle_chrf": [compact_example(x) for x in mid[:k]],
            "low_chrf": [compact_example(x) for x in by_chrf[:k]],
            "chrf_high_lcs_low_gap": [compact_example(x) for x in sorted(items, key=lambda x: x["chrf_minus_lcs"], reverse=True)[:k]],
            "lcs_high_chrf_low_gap": [compact_example(x) for x in sorted(items, key=lambda x: x["chrf_minus_lcs"])[:k]],
            "selection_correct_low_chrf": [compact_example(x) for x in sorted([r for r in items if r.get("selection_correct") is True and r["chrf"] < 0.30], key=lambda x: x["chrf"])[:k]],
            "hit_max_new_tokens": [compact_example(x) for x in sorted([r for r in items if r["hit_max_new_tokens"]], key=lambda x: x["chrf"])[:k]],
            "latin_or_cyrillic": [compact_example(x) for x in sorted([r for r in items if r["has_latin_or_cyrillic"]], key=lambda x: x["chrf"])[:k]],
            "long_prediction_ratio": [compact_example(x) for x in sorted([r for r in items if r["prediction_reference_char_ratio"] is not None], key=lambda x: x["prediction_reference_char_ratio"], reverse=True)[:k]],
        }
    return examples


def evaluate_selection(rows):
    by_lang = defaultdict(list)
    records = []
    for row in rows:
        parsed = row.get("parsed_label")
        correct = row.get("correct_label")
        rec = {
            "language": row["language"],
            "article_id": row["article_id"],
            "parsed_label": parsed,
            "correct_label": correct,
            "valid_label": parsed in {"1", "2", "3", "4"},
            "correct": parsed == correct,
            "clipped_input": bool(row.get("clipped")),
            "prompt_tokens": row.get("actual_prompt_tokens"),
            "seconds": row.get("seconds"),
        }
        records.append(rec)
        by_lang[row["language"]].append(rec)
    summary = {}
    for lang, items in by_lang.items():
        valid = sum(x["valid_label"] for x in items)
        correct = sum(x["correct"] for x in items)
        summary[lang] = {
            "n": len(items),
            "accuracy": correct / len(items) if items else None,
            "correct_count": correct,
            "invalid_label_count": len(items) - valid,
            "clipped_input_count": sum(x["clipped_input"] for x in items),
            "prompt_tokens": summarize_numbers([x["prompt_tokens"] for x in items if x["prompt_tokens"] is not None]),
            "seconds": summarize_numbers([x["seconds"] for x in items if x["seconds"] is not None]),
        }
    return {"task": "selection", "summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["generation", "selection"], required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection-predictions", help="Optional selection JSONL to join with generation records")
    parser.add_argument("--examples-output", help="Optional JSON file for representative generation examples")
    parser.add_argument("--examples-per-language", type=int, default=5)
    args = parser.parse_args()

    rows = list(read_jsonl(Path(args.predictions)))
    if args.task == "generation":
        selection_rows = list(read_jsonl(Path(args.selection_predictions))) if args.selection_predictions else None
        result = evaluate_generation(rows, selection_rows)
    else:
        result = evaluate_selection(rows)
    result["source_predictions"] = args.predictions
    if args.selection_predictions:
        result["source_selection_predictions"] = args.selection_predictions

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.examples_output:
        if args.task != "generation":
            raise SystemExit("--examples-output is only supported for --task generation")
        examples = {
            "source_predictions": args.predictions,
            "source_selection_predictions": args.selection_predictions,
            "examples_per_language": args.examples_per_language,
            "examples": select_generation_examples(result["records"], args.examples_per_language),
        }
        examples_output = Path(args.examples_output)
        examples_output.parent.mkdir(parents=True, exist_ok=True)
        examples_output.write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {examples_output}")

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
