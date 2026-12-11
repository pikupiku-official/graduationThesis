"""Independently verify frozen data against CSVs, prompt/target tokens and Jaccard.

The near-duplicate check uses size-filtered brute-force intersections, not the
prefix join used during preparation. It does not load model weights or a GPU.
"""

import argparse
import bisect
import gc
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

from cmhg_main_common import ROOT, file_hash, grams, normalize, read_csv, read_json, text_hash, write_json
from run_cmhg_main import messages_for
from prepare_cmhg_qlora_data import canonical_url, raw_hash


def main(experiment="experiments/cmhg_qlora_data_v2"):
    directory = ROOT / experiment
    freeze = read_json(directory / "freeze.json")
    for name, digest in freeze["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError("Frozen data artifact changed")
    for name, digest in freeze["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError("Frozen preparation code changed")
    spec, audit, cohort = [read_json(directory / n) for n in ["protocol.json", "audit.json", "cohort.json"]]
    if (spec["near_duplicate"]["jaccard_numerator"], spec["near_duplicate"]["jaccard_denominator"]) != (4, 5):
        raise ValueError("Independent verifier requires the declared 4/5 threshold")
    records = cohort["records"]
    by_key = {(r["language"], r["id"]): r for r in records}
    if len(by_key) != len(records):
        raise ValueError("Duplicate selected source key")
    private = {}
    for name, info in freeze["processed_files"].items():
        if file_hash(ROOT / name) != info["sha256"]:
            raise ValueError("Token file hash mismatch")
        with (ROOT / name).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = row["language"], row["id"]
                if key in private or key not in by_key or any(row[k] != v for k, v in by_key[key].items()):
                    raise ValueError("Public/token metadata mismatch")
                private[key] = row
    if private.keys() != by_key.keys():
        raise ValueError("Token dataset is incomplete")
    counts = Counter((r["language"], r["split"]) for r in records)
    for lang in spec["languages"]:
        if counts[(lang, "train")] != spec["train_per_language"] or counts[(lang, "validation")] != spec["validation_per_language"]:
            raise ValueError("Unexpected split counts")
    for field in ["normalized_content_sha256", "title_sha256", "component_sha256"]:
        if len({r[field] for r in records}) != len(records):
            raise ValueError(f"Duplicate selected {field}")
    owners = {}
    for row in records:
        for uk in row["url_hashes"]:
            key = row["language"], row["id"]
            if uk in owners and owners[uk] != key:
                raise ValueError("Selected source URL reuse")
            owners[uk] = key
    main_spec = read_json(ROOT / "experiments/cmhg_main_v1/protocol.json")
    base = ROOT / "data/raw/cmhg" / spec["dataset_revision"]
    protected, titles = {}, set()
    for language in spec["languages"]:
        for name in ["average_score_4_or_higher.csv", "average_score_below_4.csv"]:
            relative = f"{language}/{name}"
            if file_hash(base / relative) != audit["source_sha256"][relative]:
                raise ValueError("Annotated source changed")
            for row in read_csv(base / relative):
                if normalize(row["content"]):
                    protected[text_hash(row["content"])] = row["content"]
                if normalize(row["title"]):
                    titles.add(text_hash(row["title"]))
    selected_hashes = {r["normalized_content_sha256"] for r in records}
    if selected_hashes.intersection(protected) or {r["title_sha256"] for r in records}.intersection(titles):
        raise ValueError("Exact protected text overlap")
    observed_urls, protected_urls, hydrated = defaultdict(set), set(), {}
    for language in spec["languages"]:
        relative = f"{language}/{main_spec['full_source_files'][language]}"
        if file_hash(base / relative) != audit["source_sha256"][relative]:
            raise ValueError("Full source changed")
        wanted = {r["row_index"]: r for r in records if r["language"] == language}
        for i, raw in enumerate(read_csv(base / relative)):
            bh = text_hash(raw["content"])
            uk = canonical_url(raw.get("url", ""))
            if bh in protected and uk:
                protected_urls.add(uk)
            if bh in selected_hashes and uk:
                observed_urls[bh].add(uk)
            if i in wanted:
                row = wanted[i]
                if (raw["id"].strip() != row["id"] or bh != row["normalized_content_sha256"]
                        or text_hash(raw["title"]) != row["title_sha256"]
                        or raw_hash(raw["content"]) != row["raw_content_sha256"]
                        or raw_hash(raw["title"]) != row["raw_title_sha256"]):
                    raise ValueError("Selected CSV row mismatch")
                hydrated[(language, row["id"])] = raw
        print(json.dumps({"stage": "source_roundtrip", "language": language, "hydrated": len(wanted)}), flush=True)
    if hydrated.keys() != by_key.keys() or protected_urls.intersection(owners):
        raise ValueError("Missing selected source or protected URL collision")
    for row in records:
        if set(row["url_hashes"]) != observed_urls[row["normalized_content_sha256"]]:
            raise ValueError("Source URL aliases are incomplete")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cache = ROOT / ".cache/huggingface/hub" / ("models--" + spec["tokenizer_id"].replace("/", "--"))
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer_id"], revision=spec["tokenizer_revision"], local_files_only=True)
    selected_grams = []
    for row in records:
        key = row["language"], row["id"]
        raw, data = hydrated[key], private[key]
        rendered = tokenizer.apply_chat_template(messages_for("generation", raw["content"].strip()),
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        target = tokenizer.encode(raw["title"].strip(), add_special_tokens=False) + [tokenizer.eos_token_id]
        if (data["input_ids"] != prompt + target or data["labels"] != [-100]*len(prompt) + target
                or len(data["input_ids"]) > spec["max_sequence_tokens"]
                or len(prompt) != row["prompt_tokens"] or len(target)-1 != row["target_tokens"]
                or len(data["input_ids"]) != row["sequence_tokens"]
                or tokenizer.decode(target[:-1], clean_up_tokenization_spaces=False) != raw["title"].strip()):
            raise ValueError("Prompt/target/EOS/mask roundtrip failed")
        selected_grams.append({sys.intern(g) for g in grams(raw["content"], spec["near_duplicate"]["character_n"])})
    order = sorted(range(len(records)), key=lambda i: len(selected_grams[i]))
    sizes = [len(selected_grams[i]) for i in order]
    comparisons = 0
    # Necessary size bounds for Jaccard >= 4/5, then direct set intersections.
    def check_one(features, exclude_index=None, later_only=False):
        nonlocal comparisons
        size = len(features)
        lower, upper = (size*4 + 4)//5, size*5//4
        for place in range(bisect.bisect_left(sizes, lower), bisect.bisect_right(sizes, upper)):
            i = order[place]
            if i == exclude_index or later_only and i <= exclude_index:
                continue
            other = selected_grams[i]
            overlap = len(features & other)
            comparisons += 1
            if overlap*5 >= (size + len(other) - overlap)*4:
                raise ValueError("Independent brute-force near-duplicate check found overlap")
    for index, text in enumerate(protected.values()):
        check_one(grams(text, spec["near_duplicate"]["character_n"]))
        if (index+1) % 2000 == 0:
            print(json.dumps({"stage": "independent_near_check", "protected_bodies": index+1, "comparisons": comparisons}), flush=True)
    for i, features in enumerate(selected_grams):
        check_one(features, i, True)
    result = {"config_id": spec["config_id"], "date_jst": "2026-12-07", "scope": "data integrity only; no training or quality evaluation",
        "records_verified": len(records), "train": sum(r["split"] == "train" for r in records),
        "validation": sum(r["split"] == "validation" for r in records),
        "protected_unique_bodies_checked": len(protected), "independent_size_filtered_jaccard_comparisons": comparisons,
        "checks": {"frozen_files_and_source_hashes": "passed", "raw_csv_and_url_alias_roundtrip": "passed",
                   "independent_rendered_prompt_target_eos_and_mask_roundtrip": "passed",
                   "selected_vs_protected_near_pairs": 0, "selected_vs_selected_near_pairs": 0,
                   "exact_body_title_url_component_reuse": 0},
        "verifier_sha256": file_hash(__file__), "freeze_sha256": file_hash(directory / "freeze.json")}
    output = ROOT / "results" / (spec["config_id"] + "_verification.json")
    if output.exists():
        if read_json(output) != result:
            raise ValueError("Existing verification differs")
    else:
        write_json(output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_qlora_data_v2")
    main(parser.parse_args().experiment)
