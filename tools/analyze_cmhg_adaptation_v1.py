"""Describe paired changes on the frozen CMHG outputs. Run after the provenance audit."""
from collections import Counter
from pathlib import Path
import json
import math

from cmhg_main_common import ROOT, file_hash, mean_ci, normalize, read_json, strict_choice, write_json
from evaluate_cmhg_outputs import chrf_score


def classify(row):
    parsed = strict_choice(row["prediction"])
    assert parsed == row["parsed_label"]
    assert (parsed == row["correct_label"]) == row["selection_correct"]
    if parsed is None:
        return "I"
    return "C" if parsed == row["correct_label"] else "W"


def summarize_pairs(pairs):
    before = [x for x, _ in pairs]
    after = [y for _, y in pairs]
    delta = [y - x for x, y in pairs]
    return {"n": len(pairs), "before": sum(before) / len(pairs),
            "after": sum(after) / len(pairs), "after_minus_before": mean_ci(delta, 42, 2000)}


def check_mean(observed, expected):
    assert math.isclose(observed, expected, abs_tol=1e-12, rel_tol=0), (observed, expected)


def main():
    eval_dir = ROOT / "outputs/cmhg_qlora_eval_v1"
    cohort_file = ROOT / "experiments/cmhg_main_v1/cohort.json"
    summary_file = ROOT / "results/cmhg_qlora_eval_v1_results.json"
    saved = read_json(summary_file)
    assert file_hash(summary_file) == "f803ee2ff0ff5a9bb05c78a39676df8bcf9a54be200940de0c3cee8f5f8d5679"
    hashes = {"source": file_hash(Path(__file__)), "cohort": file_hash(cohort_file),
              "summary": file_hash(summary_file)}
    inputs = {}
    for condition in ("before", "after"):
        path = eval_dir / condition / "predictions.jsonl"
        hashes[condition] = file_hash(path)
        assert hashes[condition] == saved["prediction_sha256"][condition]
        rows = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = row["task"], row["language"], row["article_id"]
                assert key not in rows and row["condition"] == condition
                assert row["run_identity"] == saved["run_identity"]
                rows[key] = row
        assert len(rows) == 3000
        inputs[condition] = rows
    assert inputs["before"].keys() == inputs["after"].keys()
    report = {"analysis_id": "cmhg_adaptation_diagnostics_v1", "hashes": hashes,
              "run_identity": saved["run_identity"], "languages": {}}

    for lang, cohort in read_json(cohort_file)["languages"].items():
        selected = sorted(cohort["selected"], key=lambda entry: entry["id"])
        assert len(selected) == len({r["id"] for r in selected}) == 500
        transitions = Counter({x + y: 0 for x in "CWI" for y in "CWI"})
        invalid_stops = {c: {"eos": 0, "max_new_tokens": 0} for c in ("before", "after")}
        deltas = {k: [] for k in ("00", "01", "10", "11")}
        eos_at_limit = Counter({"before": 0, "after": 0})
        full, absent, no_space = [], [], []
        for entry in selected:
            key = lang, entry["id"]
            scores, compact, limits, states = [], [], [], []
            for condition in ("before", "after"):
                gen = inputs[condition]["generation", *key]
                sel = inputs[condition]["selection", *key]
                assert gen["normalized_content_sha256"] == sel["normalized_content_sha256"] == entry["normalized_content_sha256"]
                assert gen["reference_sha256"] == entry["title_sha256"] and gen["max_new_tokens"] == 384
                prediction, ref = normalize(gen["prediction"]), normalize(gen["reference_title"])
                scores.append(chrf_score(prediction, ref))
                compact.append(chrf_score(prediction.replace(" ", ""), ref.replace(" ", "")))
                at_limit = gen["generated_tokens"] == 384
                limits.append(str(int(at_limit)))
                eos_at_limit[condition] += int(at_limit and gen["stop_reason"] == "eos")
                state = classify(sel)
                states.append(state)
                if state == "I":
                    assert sel["max_new_tokens"] == 8
                    invalid_stops[condition][sel["stop_reason"]] += 1
            full.append(scores)
            no_space.append(compact)
            if not entry["title_substring_in_body"]:
                absent.append(scores)
            deltas["".join(limits)].append(scores[1] - scores[0])
            transitions["".join(states)] += 1

        original = saved["languages"][lang]
        primary = summarize_pairs(full)
        for field in ("before", "after"):
            check_mean(primary[field], original["mean_article_chrF"][field])
        for got, expected in zip(primary["after_minus_before"]["ci95"], original["mean_article_chrF"]["after_minus_before"]["ci95"]):
            check_mean(got, expected)
        cap = {}
        for key, ds in deltas.items():
            up = sum(v > 1e-12 for v in ds)
            down = sum(v < -1e-12 for v in ds)
            cap[key] = {"n": len(ds), "up": up, "tie": len(ds) - up - down, "down": down,
                        "mean_delta": sum(ds) / len(ds) if ds else None, "contribution": sum(ds) / 500}
        assert sum(c["n"] for c in cap.values()) == sum(transitions.values()) == 500
        check_mean(sum(c["contribution"] for c in cap.values()), original["mean_article_chrF"]["after_minus_before"]["mean"])
        for axis, condition in enumerate(("before", "after")):
            check_mean(sum(v["n"] for k, v in cap.items() if k[axis] == "1") / 500,
                       original["generation_token_limit_rate"][condition])
            for state, metric in (("C", "selection_accuracy"), ("I", "invalid_choice_rate")):
                check_mean(sum(n for k, n in transitions.items() if k[axis] == state) / 500, original[metric][condition])
            check_mean(sum(invalid_stops[condition].values()) / 500, original["invalid_choice_rate"][condition])
        assert len(absent) == {"bo": 469, "mn": 468, "ug": 425}[lang]
        report["languages"][lang] = {"all": primary, "cap_transitions": cap, "eos_at_limit": dict(eos_at_limit),
            "choice_transitions": dict(transitions), "invalid_stops": invalid_stops, "reference_absent": summarize_pairs(absent),
            "whitespace_removed": summarize_pairs(no_space)}

    target = ROOT / "results/cmhg_adaptation_diagnostics_v1.json"
    if target.exists():
        assert read_json(target) == report, "Preserve differing prior report"
    else:
        write_json(target, report)
    print("Verified paired diagnostics:", target.name)


if __name__ == "__main__":
    main()
