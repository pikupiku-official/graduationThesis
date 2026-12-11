"""Freeze a post-baseline 2x4 within-article selection-control design."""

import argparse
import json
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, read_json, write_json
from cmhg_selection_controls import validate_baseline, verify_sources
from run_cmhg_main import load_inputs


def prepare(directory):
    if (directory / "freeze.json").exists():
        raise FileExistsError("Controls already frozen; use a new config_id")
    config = read_json(directory / "protocol.json")
    sources = verify_sources(config)
    base = ROOT / config["base_experiment"]
    base_config = read_json(base / "protocol.json")
    if config["languages"] != base_config["languages"] or config["n_per_language"] != base_config["n_per_language"]:
        raise ValueError("Do not replace the baseline cohort")
    entries = load_inputs(base_config, read_json(base / "cohort.json"), read_json(base / "selection.json"), read_json(base / "audit.json"))
    with (ROOT / config["base_run"] / "selection.jsonl").open(encoding="utf-8") as handle:
        baseline = validate_baseline([json.loads(line) for line in handle if line.strip()], entries, config, sources["base_run_identity"])
    if len(baseline) * 7 != config["expected_new_predictions"]:
        raise ValueError("Unexpected output count")
    files = ["tools/cmhg_selection_controls.py", "tools/prepare_cmhg_selection_controls.py", "tools/run_cmhg_main.py", "tools/cmhg_main_common.py"]
    write_json(directory / "freeze.json", {"config_id": config["config_id"],
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {"protocol.json": file_hash(directory / "protocol.json")}, "sources": sources,
        "code_sha256": {name: file_hash(ROOT / name) for name in files},
        "n_articles": len(entries), "new_predictions": len(entries) * 7, "reused_predictions": len(entries)})
    print(json.dumps({"frozen": True, "articles": len(entries), "new_predictions": len(entries) * 7, "reused": len(entries)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_selection_controls_v1")
    prepare(ROOT / parser.parse_args().experiment)
