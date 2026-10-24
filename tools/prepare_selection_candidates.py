"""Build fixed 4-choice CMHG headline-selection candidates.

For each preselected evaluation article, create one random negative and two
surface-similar hard negatives from the same language. This script must be run
before inspecting model outputs, because the candidate set is part of the fixed
evaluation design.
"""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path


def normalize_text(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def text_hash(value):
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def char_ngrams(value, n=3):
    compact = re.sub(r"\s+", "", normalize_text(value))
    if len(compact) <= n:
        return {compact} if compact else set()
    return {compact[i:i + n] for i in range(len(compact) - n + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--revision", default="71e854248c3af4f12ad04abfb85848a0d648ae9e")
    parser.add_argument("--output", default="experiments/cmhg_selection_candidates.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    eval_spec = json.loads((root / "experiments/cmhg_eval_candidates.json").read_text(encoding="utf-8"))
    if eval_spec["dataset_revision"] != args.revision:
        raise ValueError("Dataset revision mismatch")

    report = {
        "status": "fixed candidate set; generated before model-output inspection",
        "dataset_id": "KEVVVV/CMHG",
        "dataset_revision": args.revision,
        "source_eval_candidates": "experiments/cmhg_eval_candidates.json",
        "seed": args.seed,
        "task": "4-choice headline selection",
        "negative_design": {
            "correct": 1,
            "random_negative": 1,
            "hard_negative": 2,
            "hard_negative_similarity": "character trigram Jaccard over title + content prefix",
            "constraints": [
                "same language",
                "different article id",
                "different normalized title hash",
                "different normalized content hash",
            ],
        },
        "languages": {},
    }

    for language, language_spec in eval_spec["languages"].items():
        source = root / "data/raw/cmhg" / args.revision / language / "average_score_4_or_higher.csv"
        rows = read_rows(source)
        by_id = {row["id"].strip(): row for row in rows}
        selected_ids = [row["id"] for row in language_spec["selected"]]
        if any(article_id not in by_id for article_id in selected_ids):
            missing = [article_id for article_id in selected_ids if article_id not in by_id]
            raise ValueError(f"Missing selected IDs for {language}: {missing[:5]}")

        pool = []
        for row in rows:
            article_id = row["id"].strip()
            title = normalize_text(row["title"])
            content = normalize_text(row["content"])
            if not article_id or not title or not content:
                continue
            try:
                score = float(row.get("average_score", "nan"))
            except ValueError:
                continue
            if score <= 4:
                continue
            pool.append({
                "id": article_id,
                "title": title,
                "content_hash": text_hash(content),
                "title_hash": text_hash(title),
                "features": char_ngrams(title + " " + content[:500]),
            })
        pool_by_id = {row["id"]: row for row in pool}
        records = []
        position_counts = Counter()
        rng = random.Random(args.seed + sum(ord(ch) for ch in language))

        for index, article_id in enumerate(selected_ids):
            target = pool_by_id[article_id]
            excluded = {
                candidate["id"] for candidate in pool
                if candidate["id"] == article_id
                or candidate["title_hash"] == target["title_hash"]
                or candidate["content_hash"] == target["content_hash"]
            }
            available = [candidate for candidate in pool if candidate["id"] not in excluded]
            if len(available) < 3:
                raise ValueError(f"Too few negatives for {language}/{article_id}")

            random_negative = rng.choice(available)
            hard_pool = [candidate for candidate in available if candidate["id"] != random_negative["id"]]
            hard_ranked = sorted(
                hard_pool,
                key=lambda candidate: (
                    -jaccard(target["features"], candidate["features"]),
                    hashlib.sha256(f"{args.seed}|{language}|{article_id}|{candidate['id']}".encode("utf-8")).hexdigest(),
                ),
            )[:2]
            negatives = [
                {"role": "random_negative", "article_id": random_negative["id"], "title": random_negative["title"]},
                {"role": "hard_negative", "article_id": hard_ranked[0]["id"], "title": hard_ranked[0]["title"], "similarity": round(jaccard(target["features"], hard_ranked[0]["features"]), 6)},
                {"role": "hard_negative", "article_id": hard_ranked[1]["id"], "title": hard_ranked[1]["title"], "similarity": round(jaccard(target["features"], hard_ranked[1]["features"]), 6)},
            ]
            correct_position = index % 4
            choices = []
            negative_iter = iter(negatives)
            for position in range(4):
                if position == correct_position:
                    choices.append({"label": str(position + 1), "role": "correct", "article_id": article_id, "title": target["title"]})
                else:
                    neg = next(negative_iter)
                    choices.append({"label": str(position + 1), **neg})
            position_counts[str(correct_position + 1)] += 1
            records.append({
                "language": language,
                "article_id": article_id,
                "correct_label": str(correct_position + 1),
                "choices": choices,
            })
        report["languages"][language] = {
            "n": len(records),
            "correct_position_counts": dict(sorted(position_counts.items())),
            "records": records,
        }
        print(f"{language}: {len(records)} records; correct positions {dict(sorted(position_counts.items()))}")

    output = root / args.output
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
