"""Validate complete paired predictions and export metrics plus 12 review slots.

Detailed outputs stay under ignored outputs/. Nothing is treated as a human
semantic judgment; empty strata remain empty and all invalid answers count.
"""

import argparse
import json
import random
import statistics
from collections import Counter
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, mean_ci, read_csv, read_json, strict_choice, write_json
from evaluate_cmhg_outputs import evaluate_generation, evaluate_selection, read_jsonl


def validate_predictions(config, cohort, rows, task, identity):
    expected = {(language, s["id"]) for language in config["languages"]
                for s in cohort["languages"][language]["selected"]}
    seen = set()
    for row in rows:
        key = (row["language"], row["article_id"])
        if row["task"] != task or row["run_identity"] != identity or key not in expected or key in seen:
            raise ValueError("Unexpected task, identity, ID or duplicate prediction")
        if task == "selection":
            parsed = strict_choice(row["prediction"])
            if parsed != row["parsed_label"] or row["selection_correct"] != (parsed == row["correct_label"]):
                raise ValueError("Selection parsing mismatch")
        seen.add(key)
    if seen != expected:
        raise ValueError(f"Incomplete {task}: {len(seen)}/{len(expected)}")


def summarize(directory, run_dir):
    config = read_json(directory / "protocol.json")
    cohort = read_json(directory / "cohort.json")
    manifest = read_json(run_dir / "run_manifest.json")
    identity = manifest["run_identity"]
    rows = {task: list(read_jsonl(run_dir / f"{task}.jsonl")) for task in ("generation", "selection")}
    for task, values in rows.items():
        validate_predictions(config, cohort, values, task, identity)
    checksums = {f"{task}.jsonl": file_hash(run_dir / f"{task}.jsonl") for task in rows}
    completion_path = run_dir / "completion.json"
    if completion_path.exists():
        completion = read_json(completion_path)
        if completion["run_identity"] != identity or completion["prediction_sha256"] != checksums:
            raise ValueError("Completed predictions changed")
        print("Already complete; prediction hashes verified", flush=True)
        return
    generation = evaluate_generation(rows["generation"], rows["selection"])
    selection = evaluate_selection(rows["selection"])
    raw_generation = {(r["language"], r["article_id"]): r for r in rows["generation"]}
    compact = {"config_id": config["config_id"], "run_identity": identity,
               "n_per_language": config["n_per_language"],
               "metric_note": "chrF-style character 1-6gram beta2 on NFC/whitespace-normalized text; char-LCS is separate",
               "prediction_sha256": checksums, "languages": {}, "limitations": config["limitations"]}
    review = []
    rng = random.Random(config["bootstrap"]["seed"])
    for language in config["languages"]:
        items = [r for r in generation["records"] if r["language"] == language]
        n = len(items)
        boot = config["bootstrap"]
        summary = {"generation": generation["summary"][language], "selection": selection["summary"][language],
                   "chrF_bootstrap": mean_ci([r["chrf"] for r in items], boot["seed"], boot["resamples"]),
                   "selection_accuracy_bootstrap": mean_ci([float(r["selection_correct"]) for r in items], boot["seed"], boot["resamples"]),
                   "generation_stop_reasons": dict(Counter(raw_generation[(language, r["article_id"])]["stop_reason"] for r in items)),
                   "review_flags_chrf_below": {str(t): sum(r["chrf"] < t for r in items) for t in (.25, .30, .35)},
                   "title_in_body_subgroups": {}}
        for flag in (False, True):
            subset = [r for r in items if raw_generation[(language, r["article_id"])]["title_substring_in_body"] is flag]
            summary["title_in_body_subgroups"][str(flag)] = {"n": len(subset),
                "chrF_mean": statistics.mean(r["chrf"] for r in subset) if subset else None,
                "selection_accuracy": statistics.mean(float(r["selection_correct"]) for r in subset) if subset else None}
        median = statistics.median(r["chrf"] for r in items)
        slots = []
        source = ROOT / "data/raw/cmhg" / config["dataset_revision"] / language / "average_score_4_or_higher.csv"
        source_rows = {r["id"].strip(): r for r in read_csv(source)}
        for high in (False, True):
            for correct in (False, True):
                stratum = f"{'at_or_above' if high else 'below'}_median_selection_{'correct' if correct else 'incorrect'}"
                candidates = sorted((r for r in items if (r["chrf"] >= median) is high
                                     and r["selection_correct"] is correct), key=lambda r: r["article_id"])
                chosen = rng.choice(candidates) if candidates else None
                slots.append({"stratum": stratum, "available": len(candidates),
                              "article_id": chosen["article_id"] if chosen else None})
                if chosen:
                    review.append({"language": language, "stratum": stratum,
                                   "status": "ai_draft; semantic judgments unreviewed", "article_id": chosen["article_id"],
                                   "article": source_rows[chosen["article_id"]]["content"],
                                   "reference_title": chosen["reference_title"], "prediction": chosen["prediction"],
                                   "chrF": chosen["chrf"], "selection_correct": chosen["selection_correct"],
                                   "stop_reason": raw_generation[(language, chosen["article_id"])]["stop_reason"],
                                   "content_correspondence": "unreviewed", "named_entities_numbers": "unreviewed",
                                   "script": "unreviewed", "headline_form": "unreviewed", "evidence": []})
        summary["representative_review_slots"] = slots
        summary["n"] = n
        compact["languages"][language] = summary
    # An interrupted summary export can be regenerated only if existing files
    # match exactly; predictions and existing differing metrics are preserved.
    for name, value in (("generation_metrics.json", generation), ("selection_metrics.json", selection),
                        ("summary.json", compact), ("review_draft.json", review)):
        path = run_dir / name
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"Existing summary differs: {path}")
        else:
            write_json(path, value)
    completion = {"config_id": config["config_id"], "run_identity": identity,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "prediction_sha256": checksums, "expected_predictions": 2 * len(rows["generation"]),
                  "semantic_review_status": "draft only; not human confirmed"}
    write_json(completion_path, completion)
    print(json.dumps({"complete": True, "predictions": completion["expected_predictions"],
                      "review_draft_examples": len(review)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_main_v1")
    parser.add_argument("--run-dir", default="outputs/cmhg_main_v1_direct")
    args = parser.parse_args()
    summarize(ROOT / args.experiment, ROOT / args.run_dir)
