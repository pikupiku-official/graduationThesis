"""Integrity and article-level analysis for cyclic selection controls."""

from collections import defaultdict

from cmhg_main_common import ROOT, file_hash, mean_ci, read_json, strict_choice
from run_cmhg_main import messages_for, verify_frozen

CONDITIONS = ("with_article", "without_article")


def rotate_choices(choices, shift, article_id):
    if shift not in range(4) or len(choices) != 4:
        raise ValueError("Expected four candidates and shift 0..3")
    if len({str(c["article_id"]) for c in choices}) != 4:
        raise ValueError("Candidate identities must be unique")
    moved = choices[shift:] + choices[:shift]
    rotated = [{**c, "label": str(i + 1)} for i, c in enumerate(moved)]
    correct = [c for c in rotated if c["role"] == "correct"]
    if len(correct) != 1 or str(correct[0]["article_id"]) != str(article_id):
        raise ValueError("Incorrect candidate identity")
    return rotated, correct[0]["label"]


def control_messages(entry, condition, shift):
    if condition not in CONDITIONS:
        raise ValueError("Unknown control condition")
    choices, label = rotate_choices(entry["choices"], shift, entry["article_id"])
    body = entry["article"] if condition == "with_article" else ""
    return messages_for("selection", body, choices), choices, label, body


def prediction_identity(choices, prediction):
    parsed = strict_choice(prediction)
    return parsed, next((str(c["article_id"]) for c in choices if c["label"] == parsed), None)


def row_key(row):
    return row["language"], str(row["article_id"]), row["condition"], row["shift"]


def validate_baseline(rows, entries, config, base_identity):
    by_key = {}
    expected = {(e["language"], e["article_id"]): e for e in entries}
    for row in rows:
        key = row["language"], str(row["article_id"])
        if key not in expected or key in by_key:
            raise ValueError("Unexpected or duplicate baseline article")
        entry = expected[key]
        for field in ("model_id", "model_revision", "seed", "do_sample", "enable_thinking"):
            if row.get(field) != config[field]:
                raise ValueError(f"Baseline inference mismatch: {field}")
        if row.get("quantization") != config["quantization"] or row["max_new_tokens"] != config["max_new_tokens"]:
            raise ValueError("Baseline quantization or output budget mismatch")
        if row["task"] != "selection" or row["run_identity"] != base_identity or row["clipped"]:
            raise ValueError("Baseline provenance or clipping mismatch")
        original = [(str(c["article_id"]), c["label"], c["role"], c["title"]) for c in entry["choices"]]
        recorded = [(str(c["article_id"]), c["label"], c["role"], c["title"]) for c in row["choices"]]
        if original != recorded or row["correct_label"] != entry["correct_label"]:
            raise ValueError("Baseline options mismatch")
        parsed, selected = prediction_identity(entry["choices"], row["prediction"])
        if parsed != row["parsed_label"] or (parsed == row["correct_label"]) != row["selection_correct"]:
            raise ValueError("Baseline strict parsing mismatch")
        by_key[key] = {**row, "condition": "with_article", "shift": 0,
                       "selected_candidate_id": selected, "baseline_reused": True}
    if set(by_key) != set(expected):
        raise ValueError("Incomplete baseline")
    return by_key


def verify_sources(config, freeze=None):
    base = ROOT / config["base_experiment"]
    run = ROOT / config["base_run"]
    base_freeze = verify_frozen(base)
    completion = read_json(run / "completion.json")
    manifest = read_json(run / "run_manifest.json")
    if completion["run_identity"] != manifest["run_identity"]:
        raise ValueError("Base run identity mismatch")
    if file_hash(run / "selection.jsonl") != completion["prediction_sha256"]["selection.jsonl"]:
        raise ValueError("Baseline prediction checksum mismatch")
    if manifest["config"] != read_json(base / "protocol.json"):
        raise ValueError("Base configuration mismatch")
    # Exact shared templates are necessary for reusing the original condition.
    if file_hash(ROOT / "tools/run_cmhg_main.py") != manifest["code_sha256"]["tools/run_cmhg_main.py"]:
        raise ValueError("Base runner/template changed")
    provenance = {"base_freeze_sha256": file_hash(base / "freeze.json"),
                  "base_selection_sha256": file_hash(run / "selection.jsonl"),
                  "base_completion_sha256": file_hash(run / "completion.json"),
                  "base_generation_config_sha256": file_hash(run / "model_generation_config.json"),
                  "base_run_identity": completion["run_identity"], "base_frozen_files": base_freeze["files"]}
    if freeze and provenance != freeze["sources"]:
        raise ValueError("Frozen baseline sources changed")
    return provenance


def summarize_cells(rows, languages, n_per_language, seed=42, resamples=2000):
    cells = {}
    for row in rows:
        key = row_key(row)
        if key in cells or row["condition"] not in CONDITIONS or row["shift"] not in range(4):
            raise ValueError("Duplicate or unknown cell")
        if strict_choice(row["prediction"]) != row["parsed_label"]:
            raise ValueError("Strict answer mismatch")
        if row["selection_correct"] != (row["parsed_label"] == row["correct_label"]):
            raise ValueError("Correctness mismatch")
        cells[key] = row
    grouped = defaultdict(dict)
    for key, row in cells.items():
        grouped[key[:2]][key[2:]] = row
    expected_cells = {(condition, shift) for condition in CONDITIONS for shift in range(4)}
    if any(set(group) != expected_cells for group in grouped.values()):
        raise ValueError("Incomplete article block; do not score partial results")
    if set(language for language, _ in grouped) != set(languages):
        raise ValueError("Unexpected languages")
    result = {"analysis_unit": "article (eight dependent cells per article)", "languages": {}}
    for language in languages:
        blocks = [grouped[key] for key in sorted(grouped) if key[0] == language]
        if len(blocks) != n_per_language:
            raise ValueError("Unexpected article count")
        full_means = [sum(float(block[("with_article", k)]["selection_correct"]) for k in range(4)) / 4 for block in blocks]
        absent_means = [sum(float(block[("without_article", k)]["selection_correct"]) for k in range(4)) / 4 for block in blocks]
        differences = [a - b for a, b in zip(full_means, absent_means)]
        summary = {"n_articles": len(blocks), "n_cells": 8 * len(blocks),
            "with_article_mean_accuracy": mean_ci(full_means, seed, resamples),
            "without_article_mean_accuracy": mean_ci(absent_means, seed, resamples),
            "paired_article_input_difference": mean_ci(differences, seed, resamples),
            "baseline_original_order_accuracy": sum(block[("with_article", 0)]["selection_correct"] for block in blocks) / len(blocks),
            "by_correct_position": {}, "order_diagnostics": {}, "title_in_body_subgroups": {}}
        for condition in CONDITIONS:
            position_values = defaultdict(list)
            consistent = all_correct = invalid = 0
            for block in blocks:
                values = [block[(condition, k)] for k in range(4)]
                if {v["correct_label"] for v in values} != set("1234"):
                    raise ValueError("Each article must put correct candidate in all four positions")
                identities = [v["selected_candidate_id"] for v in values]
                consistent += all(v is not None for v in identities) and len(set(identities)) == 1
                all_correct += all(v["selection_correct"] for v in values)
                invalid += sum(v["parsed_label"] is None for v in values)
                for v in values:
                    position_values[v["correct_label"]].append(float(v["selection_correct"]))
            summary["by_correct_position"][condition] = {
                p: {"n_articles": len(v), "accuracy": sum(v) / len(v)} for p, v in sorted(position_values.items())}
            summary["order_diagnostics"][condition] = {"same_selected_candidate_all_four": consistent,
                "same_selected_candidate_rate": consistent / len(blocks), "all_four_correct": all_correct,
                "invalid_cells": invalid}
        for flag in (False, True):
            indices = [i for i, block in enumerate(blocks) if block[("with_article", 0)]["title_substring_in_body"] is flag]
            summary["title_in_body_subgroups"][str(flag)] = {"n_articles": len(indices),
                "paired_article_input_difference": mean_ci([differences[i] for i in indices], seed, resamples)}
        result["languages"][language] = summary
    return result
