"""Resume the immutable controls runner with a progress-file lock workaround.

Windows readers/AV can temporarily block Path.replace of progress.json. The
prediction log is fsynced before that nonessential display update. This launcher
only retries/defers that exact replacement; model calls, source/config hashes,
prediction writes and the frozen runner remain unchanged.
"""

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from cmhg_main_common import ROOT, file_hash, read_json, write_json


@contextmanager
def retry_progress_replace(run_dir, attempts=8, sleep=time.sleep, warning=None):
    run_dir = Path(run_dir).resolve()
    source = run_dir / "progress.tmp"
    target = run_dir / "progress.json"
    original = Path.replace
    warning = warning or (lambda message: print(message, file=sys.stderr, flush=True))
    counts = {"permission_retries": 0, "deferred_progress_updates": 0}

    def replace(path, destination):
        if path.resolve() != source or Path(destination).resolve() != target:
            return original(path, destination)
        for attempt in range(attempts):
            try:
                return original(path, destination)
            except PermissionError:
                counts["permission_retries"] += 1
                if attempt + 1 < attempts:
                    sleep(min(.05 * (2 ** attempt), .5))
        # Never hide a failure of the prediction log, manifests or any other
        # path. Only the derived progress display can be deferred to next row.
        counts["deferred_progress_updates"] += 1
        warning("Progress display update deferred after Windows PermissionError; prediction already saved.")
        return target

    with patch.object(Path, "replace", replace):
        yield counts


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--experiment", default="experiments/cmhg_selection_controls_v1")
    parser.add_argument("--run-dir", default="outputs/cmhg_selection_controls_v1")
    args, _ = parser.parse_known_args()
    run_dir = (ROOT / args.run_dir).resolve()
    run_dir.relative_to((ROOT / "outputs").resolve())
    manifest = read_json(run_dir / "run_manifest.json")
    for name, digest in manifest["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError("Frozen inference/analysis code changed; cannot resume using this launcher")
    from cmhg_selection_controls import CONDITIONS, validate_baseline, verify_sources
    from run_cmhg_main import load_inputs
    from run_cmhg_selection_controls import load_new_rows, main as original_main
    directory = ROOT / args.experiment
    config = read_json(directory / "protocol.json")
    freeze = read_json(directory / "freeze.json")
    sources = verify_sources(config, freeze)
    if manifest["config"] != config or sources != manifest["sources"]:
        raise ValueError("Resume config/source mismatch")
    base = ROOT / config["base_experiment"]
    entries = load_inputs(read_json(base / "protocol.json"), read_json(base / "cohort.json"),
                          read_json(base / "selection.json"), read_json(base / "audit.json"))
    with (ROOT / config["base_run"] / "selection.jsonl").open(encoding="utf-8") as handle:
        validate_baseline([json.loads(line) for line in handle if line.strip()], entries, config, sources["base_run_identity"])
    expected = {(e["language"], e["article_id"], condition, shift) for e in entries for condition in CONDITIONS for shift in range(4)
                if not (condition == "with_article" and shift == 0)}
    predictions = run_dir / "predictions.jsonl"
    rows = load_new_rows(predictions, expected, manifest["run_identity"], entries)
    original_bytes = predictions.read_bytes()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    recovery = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_identity": manifest["run_identity"], "validated_predictions_before_resume": len(rows),
                "prediction_bytes_before_resume": len(original_bytes),
                "prediction_prefix_sha256": hashlib.sha256(original_bytes).hexdigest(),
                "frozen_code_sha256": manifest["code_sha256"],
                "launcher_sha256": file_hash(Path(__file__)),
                "workaround": "retry only progress.tmp -> progress.json PermissionError; after 8 failures defer that display update",
                "inference_parameters_changed": False}
    write_json(run_dir / ("recovery_" + timestamp + ".json"), recovery)
    print(json.dumps({"resume_validated": len(rows), "remaining": len(expected) - len(rows),
                      "frozen_code_unchanged": True}), flush=True)
    with retry_progress_replace(run_dir) as counts:
        original_main()
    write_json(run_dir / ("recovery_outcome_" + timestamp + ".json"), {
        "run_identity": manifest["run_identity"], "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_prediction_prefix_preserved": hashlib.sha256(predictions.read_bytes()[:len(original_bytes)]).hexdigest() == recovery["prediction_prefix_sha256"],
        **counts})


if __name__ == "__main__":
    main()
