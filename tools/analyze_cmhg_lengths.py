"""Analyze CMHG article/title lengths before fixing truncation rules.

This script does not run a generation model. It reads the preselected evaluation
candidates or the annotated high-score files, optionally tokenizes them with a
specified tokenizer, and writes a compact JSON report under results/.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(values):
    return {
        "min": min(values),
        "p25": percentile(values, 25),
        "median": statistics.median(values),
        "p75": percentile(values, 75),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def read_csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_rows(root, revision, source):
    base = root / "data/raw/cmhg" / revision
    if source == "eval_candidates":
        candidates = json.loads((root / "experiments/cmhg_eval_candidates.json").read_text(encoding="utf-8"))
        rows_by_language = {}
        for language, spec in candidates["languages"].items():
            selected_ids = {row["id"] for row in spec["selected"]}
            high = read_csv_rows(base / language / "average_score_4_or_higher.csv")
            rows_by_language[language] = [row for row in high if row["id"] in selected_ids]
        return rows_by_language, candidates["dataset_revision"]
    if source == "high_score":
        return {
            language: read_csv_rows(base / language / "average_score_4_or_higher.csv")
            for language in ("bo", "mn", "ug")
        }, revision
    raise ValueError(f"Unknown source: {source}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["eval_candidates", "high_score"], default="eval_candidates")
    parser.add_argument("--revision", default="71e854248c3af4f12ad04abfb85848a0d648ae9e")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--budgets", default="1024,1536,2048,3072,4096")
    parser.add_argument("--output", default="results/cmhg_length_analysis.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    rows_by_language, dataset_revision = load_rows(root, args.revision, args.source)
    budgets = [int(item.strip()) for item in args.budgets.split(",") if item.strip()]

    tokenizer = None
    tokenizer_error = None
    try:
        from transformers import AutoTokenizer

        tokenizer_kwargs = {}
        if args.model_revision:
            tokenizer_kwargs["revision"] = args.model_revision
        tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
    except Exception as exc:  # keep character-only report usable
        tokenizer_error = repr(exc)

    report = {
        "purpose": "Length analysis for truncation-rule decisions; not a model-quality result",
        "dataset_id": "KEVVVV/CMHG",
        "dataset_revision": dataset_revision,
        "source": args.source,
        "tokenizer_model": args.model if tokenizer else None,
        "tokenizer_revision": args.model_revision,
        "tokenizer_error": tokenizer_error,
        "budgets": budgets,
        "languages": {},
    }

    for language, rows in rows_by_language.items():
        records = []
        for row in rows:
            content = row["content"].strip()
            title = row["title"].strip()
            record = {
                "id": row["id"].strip(),
                "content_characters": len(content),
                "title_characters": len(title),
            }
            if tokenizer:
                content_tokens = len(tokenizer.encode(content, add_special_tokens=False))
                title_tokens = len(tokenizer.encode(title, add_special_tokens=False))
                record.update({
                    "content_tokens": content_tokens,
                    "title_tokens": title_tokens,
                    "token_per_character": content_tokens / max(1, len(content)),
                })
            records.append(record)
        content_chars = [record["content_characters"] for record in records]
        title_chars = [record["title_characters"] for record in records]
        language_report = {
            "n": len(records),
            "content_characters": summarize(content_chars),
            "title_characters": summarize(title_chars),
            "longest_content_examples": sorted(
                [{"id": r["id"], "content_characters": r["content_characters"]} for r in records],
                key=lambda r: r["content_characters"],
                reverse=True,
            )[:10],
        }
        if tokenizer:
            content_tokens = [record["content_tokens"] for record in records]
            title_tokens = [record["title_tokens"] for record in records]
            language_report.update({
                "content_tokens": summarize(content_tokens),
                "title_tokens": summarize(title_tokens),
                "token_per_character": summarize([record["token_per_character"] for record in records]),
                "exceeds_budget_counts": {
                    str(budget): sum(record["content_tokens"] > budget for record in records)
                    for budget in budgets
                },
                "longest_token_examples": sorted(
                    [{"id": r["id"], "content_tokens": r["content_tokens"], "content_characters": r["content_characters"]} for r in records],
                    key=lambda r: r["content_tokens"],
                    reverse=True,
                )[:10],
            })
        report["languages"][language] = language_report

    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    console = {
        language: {
            key: value for key, value in summary.items()
            if key in {"n", "content_characters", "content_tokens", "exceeds_budget_counts"}
        }
        for language, summary in report["languages"].items()
    }
    print(json.dumps(console, ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
