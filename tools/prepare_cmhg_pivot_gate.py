"""Freeze 30 development articles and lossless chunk hashes before translation."""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, json_hash, read_csv, read_json, text_hash, write_json
from cmhg_pivot_common import distinct_choices, split_lossless
from run_cmhg_main import verify_frozen


def prepare(directory):
    config = read_json(directory / "protocol.json")
    if any((directory / name).exists() for name in ("cohort.json", "freeze.json")):
        raise FileExistsError("Gate already frozen; use a new config_id")
    base = ROOT / config["base_experiment"]
    verify_frozen(base)
    base_cohort = read_json(base / "cohort.json")
    base_audit = read_json(base / "audit.json")
    config_main = read_json(base / "protocol.json")
    if config_main["dataset_revision"] != config["dataset_revision"]:
        raise ValueError("Base dataset revision mismatch")
    from transformers import AutoTokenizer
    cache = ROOT / ".cache/huggingface/hub" / ("models--" + config["model_id"].replace("/", "--"))
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_id"], revision=config["tokenizer_revision"], local_files_only=True)
    token_length = lambda value: len(tokenizer.encode(value, add_special_tokens=False))
    dev_rows = []
    with (ROOT / config["source_generation_dev"]).open(encoding="utf-8") as handle:
        dev_rows = [json.loads(line) for line in handle if line.strip()]
    with (ROOT / config["source_selection_dev"]).open(encoding="utf-8") as handle:
        choices = {(r["language"], str(r["article_id"])): r for r in map(json.loads, handle) if r}
    report = {"config_id": config["config_id"], "purpose": config["purpose"], "languages": {}}
    source_hashes = {config["source_generation_dev"]: file_hash(ROOT / config["source_generation_dev"]),
                     config["source_selection_dev"]: file_hash(ROOT / config["source_selection_dev"])}
    for language in config["languages"]:
        path = ROOT / "data/raw/cmhg" / config["dataset_revision"] / language / "average_score_4_or_higher.csv"
        relative = f"{language}/average_score_4_or_higher.csv"
        if file_hash(path) != base_audit["source_files"][relative]:
            raise ValueError("Raw source changed")
        source_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = file_hash(path)
        raw = list(read_csv(path))
        id_counts = Counter(r["id"].strip() for r in raw)
        raw_by_id = {r["id"].strip(): r for r in raw}
        main_ids = {r["id"] for r in base_cohort["languages"][language]["selected"]}
        main_bodies = {r["normalized_content_sha256"] for r in base_cohort["languages"][language]["selected"]}
        eligible = []
        exclusions = Counter()
        for row in dev_rows:
            if row["language"] != language:
                continue
            if row["dataset_revision"] != config["dataset_revision"]:
                raise ValueError("Development revision mismatch")
            article_id = str(row["article_id"])
            raw_row = raw_by_id[article_id]
            body = raw_row["content"].strip()
            if id_counts[article_id] != 1 or not body:
                continue
            count = token_length(body)
            if count > config["source_article_token_budget"]:
                continue
            if article_id in main_ids or text_hash(body) in main_bodies:
                raise ValueError("Main-evaluation leakage into development gate")
            option_rows = choices[(language, article_id)]["choices"]
            if (not distinct_choices(option_rows) or any(
                    id_counts[str(c["article_id"])] != 1
                    or text_hash(raw_by_id[str(c["article_id"])]["title"]) != text_hash(c["title"])
                    for c in option_rows)):
                exclusions["malformed_or_ambiguous_development_choices"] += 1
                continue
            for c in option_rows:
                option_id = str(c["article_id"])
                if option_id in main_ids or text_hash(raw_by_id[option_id]["content"]) in main_bodies:
                    raise ValueError("Main-evaluation option exposed in gate")
            eligible.append({"id": article_id, "normalized_content_sha256": text_hash(body),
                             "title_sha256": text_hash(raw_row["title"]), "content_tokens": count,
                             "correct_label": choices[(language, article_id)]["correct_label"],
                             "choices": [{k: c[k] for k in ("label", "article_id", "role")} for c in option_rows],
                             "rank": json_hash([config["config_id"], language, text_hash(body)])})
        if len({r["id"] for r in eligible}) != len(eligible):
            raise ValueError("Duplicate development generation IDs")
        by_length = sorted(eligible, key=lambda r: (r["content_tokens"], r["id"]))
        selected = [by_length[0], by_length[-1]]
        used = {r["id"] for r in selected}
        selected += sorted((r for r in eligible if r["id"] not in used), key=lambda r: r["rank"])[:config["n_per_language"] - 2]
        if len(selected) != config["n_per_language"]:
            raise ValueError("Not enough development examples")
        for entry in selected:
            body = raw_by_id[entry["id"]]["content"].strip()
            chunks = split_lossless(body, config["translation_chunk_token_budget"], token_length)
            entry["chunks"] = [{"index": i, "sha256": __import__("hashlib").sha256(c.encode("utf-8")).hexdigest(),
                                "characters": len(c), "tokens": token_length(c)} for i, c in enumerate(chunks)]
        report["languages"][language] = {"selected": selected, "selected_count": len(selected),
            "translation_chunks": sum(len(r["chunks"]) for r in selected), "main_id_overlap": 0, "main_body_overlap": 0,
            "eligible_count": len(eligible), "development_pool_exclusions": dict(exclusions)}
        print(json.dumps({"language": language, "articles": len(selected),
                          "chunks": report["languages"][language]["translation_chunks"],
                          "min_body_tokens": min(r["content_tokens"] for r in selected),
                          "max_body_tokens": max(r["content_tokens"] for r in selected)}), flush=True)
    write_json(directory / "cohort.json", report)
    code = ["tools/prepare_cmhg_pivot_gate.py", "tools/cmhg_pivot_common.py", "tools/cmhg_main_common.py"]
    write_json(directory / "freeze.json", {"config_id": config["config_id"],
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "purpose": config["purpose"],
        "files": {name: file_hash(directory / name) for name in ("protocol.json", "cohort.json")},
        "source_sha256": source_hashes,
        "code_sha256": {name: file_hash(ROOT / name) for name in code},
        "base_freeze_sha256": file_hash(base / "freeze.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_pivot_gate_v1")
    prepare(ROOT / parser.parse_args().experiment)
