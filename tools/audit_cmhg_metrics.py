"""Compare frozen CMHG scores with pinned SacreBLEU without changing the run.

Install sacrebleu==2.5.1 in .cache/metric_audit_deps (isolated from .venv).
Only compact aggregates are exported; predictions remain under outputs/.
"""

import importlib.metadata
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/metric_audit_deps"))

import sacrebleu
from sacrebleu.metrics import CHRF

from cmhg_main_common import file_hash, read_json
from evaluate_cmhg_outputs import chrf_score, normalize_text, read_jsonl
from summarize_cmhg_main import validate_predictions


def metric(whitespace):
    return CHRF(char_order=6, word_order=0, beta=2, lowercase=False,
                whitespace=whitespace, eps_smoothing=False)


def audit():
    if sacrebleu.__version__ != "2.5.1":
        raise ValueError("This audit requires sacrebleu==2.5.1")
    directory = ROOT / "experiments/cmhg_main_v1"
    run = ROOT / "outputs/cmhg_main_v1_direct"
    config = read_json(directory / "protocol.json")
    cohort = read_json(directory / "cohort.json")
    manifest = read_json(run / "run_manifest.json")
    completion = read_json(run / "completion.json")
    rows = list(read_jsonl(run / "generation.jsonl"))
    validate_predictions(config, cohort, rows, "generation", manifest["run_identity"])
    if completion["run_identity"] != manifest["run_identity"]:
        raise ValueError("Run identity mismatch")
    for name, expected in completion["prediction_sha256"].items():
        if file_hash(run / name) != expected:
            raise ValueError(f"Prediction hash mismatch: {name}")
    saved = read_json(run / "generation_metrics.json")
    saved_scores = {(r["language"], r["article_id"]): r["chrf"]
                    for r in saved["records"]}
    row_keys = {(r["language"], r["article_id"]) for r in rows}
    if len(saved_scores) != len(saved["records"]) or saved_scores.keys() != row_keys:
        raise ValueError("Saved metric keys differ from complete generation rows")
    public_summary = read_json(ROOT / "results/cmhg_main_v1_direct_summary.json")
    run_summary = read_json(run / "summary.json")
    if any(public_summary[key] != run_summary[key] for key in
           ("run_identity", "prediction_sha256", "metric_note", "languages", "limitations")):
        raise ValueError("Public and run summaries differ")
    spaced, default = metric(True), metric(False)
    fixtures = []
    # Probe normalization, short strings, zero overlap, whitespace and empties.
    for label, pred, ref in [
        ("identical_short", "a", "a"), ("different_short", "a", "b"),
        ("whitespace", "ab cd", "abcd"), ("nfc", "e\u0301", "\u00e9"),
        ("collapse_whitespace", " a\t b\n", "a b"),
        ("one_empty", "", "abc"), ("both_empty", "", ""),
    ]:
        pred, ref = normalize_text(pred), normalize_text(ref)
        local = chrf_score(pred, ref)
        standard = spaced.sentence_score(pred, [ref]).score / 100
        expected_difference = label == "both_empty"
        if expected_difference:
            if (local, standard) != (1.0, 0.0):
                raise ValueError("Unexpected empty-string convention")
        elif abs(local - standard) > 1e-12:
            raise ValueError(f"Unexpected matched-settings fixture difference: {label}")
        fixtures.append({"case": label, "local": local,
                         "sacrebleu_whitespace_true": standard})
    report = {
        "audit_id": "cmhg_metric_audit_v1", "audit_date_jst": "2026-12-07",
        "scope": "posthoc rescoring of saved predictions; no inference or semantic evaluation",
        "run_identity": manifest["run_identity"],
        "sacrebleu_version": sacrebleu.__version__, "python": platform.python_version(),
        "dependencies": {name: importlib.metadata.version(name) for name in
                         ("sacrebleu", "numpy", "regex", "portalocker", "tabulate", "colorama", "lxml")},
        "common_preprocessing": "Unicode NFC, collapse whitespace, strip; case preserved",
        "common_parameters": {"char_order": 6, "word_order": 0, "beta": 2,
                              "lowercase": False, "eps_smoothing": False},
        "scale": "all scores divided by 100 for SacreBLEU; range 0..1",
        "input_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p)
                         for p in [run / "generation.jsonl", run / "selection.jsonl",
                                   run / "generation_metrics.json", run / "completion.json",
                                   directory / "protocol.json", directory / "cohort.json",
                                   ROOT / "tools/evaluate_cmhg_outputs.py", Path(__file__)]},
        "sacrebleu_source_sha256": file_hash(Path(sacrebleu.__file__).parent / "metrics/chrf.py"),
        "fixtures": fixtures, "languages": {},
    }
    for language in config["languages"]:
        subset = [r for r in rows if r["language"] == language]
        preds = [normalize_text(r["prediction"]) for r in subset]
        refs = [normalize_text(r["reference_title"]) for r in subset]
        local = [chrf_score(p, r) for p, r in zip(preds, refs)]
        if any(abs(score - saved_scores[(r["language"], r["article_id"])]) > 1e-12
               for score, r in zip(local, subset)):
            raise ValueError("Recomputed local metric differs from frozen scores")
        if abs(statistics.mean(local) - public_summary["languages"][language]["chrF_bootstrap"]["mean"]) > 1e-12:
            raise ValueError("Recomputed local mean differs from public summary")
        matched = [spaced.sentence_score(p, [r]).score / 100 for p, r in zip(preds, refs)]
        unspaced = [default.sentence_score(p, [r]).score / 100 for p, r in zip(preds, refs)]
        report["languages"][language] = {
            "n": len(subset), "empty_prediction": sum(not p for p in preds),
            "empty_reference": sum(not r for r in refs),
            "local_sentence_mean": statistics.mean(local),
            "sacrebleu_whitespace_true_sentence_mean": statistics.mean(matched),
            "matched_settings_max_abs_difference": max(abs(a-b) for a, b in zip(local, matched)),
            "sacrebleu_default_sentence_mean": statistics.mean(unspaced),
            "default_minus_local_mean": statistics.mean(unspaced) - statistics.mean(local),
            "sacrebleu_whitespace_true_corpus": spaced.corpus_score(preds, [refs]).score / 100,
            "sacrebleu_default_corpus": default.corpus_score(preds, [refs]).score / 100,
        }
    report["signatures"] = {"whitespace_true": str(spaced.get_signature()),
                            "default": str(default.get_signature())}
    output = ROOT / "results/cmhg_metric_audit_v1.json"
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if output.exists():
        if output.read_text(encoding="utf-8") != payload:
            raise ValueError("Existing audit differs; use a new audit ID")
    else:
        output.write_text(payload, encoding="utf-8")
    print(json.dumps(report["languages"], indent=2))
    print("Seven edge-case probes passed; frozen predictions and scores verified.")


if __name__ == "__main__":
    audit()
