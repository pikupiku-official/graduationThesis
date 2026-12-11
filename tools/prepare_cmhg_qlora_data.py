"""Freeze a bounded train/validation pool against every annotated CMHG body.

Articles, targets and token IDs stay in ignored data/processed/. Public files
contain only provenance, IDs, hashes, counts and token lengths. No GPU is used.
"""

import argparse
import gc
import hashlib
import heapq
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from cmhg_main_common import ROOT, file_hash, grams, json_hash, near_pairs, normalize, read_csv, read_json, text_hash, write_json
from cmhg_qlora_data import encode_supervision, metadata, select_components, title_in_body
from prepare_cmhg_main import development_ids
from run_cmhg_main import verify_frozen


def raw_hash(value):
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest()


def canonical_url(value):
    try:
        parts = urlsplit(value.strip())
        if not parts.hostname:
            return None
        return hashlib.sha256(urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, "")).encode("utf-8")).hexdigest()
    except ValueError:
        return None


def exclusive_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare(experiment="experiments/cmhg_qlora_data_v2"):
    started = time.perf_counter()
    directory = ROOT / experiment
    spec = read_json(directory / "protocol.json")
    if any((directory / name).exists() for name in ["cohort.json", "audit.json", "freeze.json"]):
        raise FileExistsError("Frozen preparation exists; use a new config_id")
    main_dir = ROOT / "experiments/cmhg_main_v1"
    verify_frozen(main_dir)
    main = read_json(main_dir / "protocol.json")
    if (spec["dataset_revision"], spec["tokenizer_id"], spec["tokenizer_revision"]) != (
            main["dataset_revision"], main["tokenizer_id"], main["tokenizer_revision"]):
        raise ValueError("Dataset/tokenizer revision differs from the fixed baseline")
    code_paths = [ROOT / "tools" / name for name in ["prepare_cmhg_qlora_data.py", "cmhg_qlora_data.py",
        "test_cmhg_qlora_data.py", "cmhg_main_common.py", "prepare_cmhg_main.py", "run_cmhg_main.py"]]
    code_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p) for p in code_paths}
    manifest = {r["file"]: r["sha256"] for r in read_csv(ROOT / "data/manifest.csv") if r["revision"] == spec["dataset_revision"]}
    base = ROOT / "data/raw/cmhg" / spec["dataset_revision"]
    source_hashes, annotated_ids, protected, all_titles = {}, defaultdict(set), {}, set()
    annotated_count = 0
    for language in spec["languages"]:
        names = ["average_score_4_or_higher.csv", "average_score_below_4.csv", main["full_source_files"][language]]
        for name in names:
            relative = f"{language}/{name}"
            digest = file_hash(base / relative)
            if digest != manifest.get(relative):
                raise ValueError(f"Source hash mismatch: {relative}")
            source_hashes[relative] = digest
        for name in names[:2]:
            for row in read_csv(base / language / name):
                annotated_count += 1
                annotated_ids[language].add(row["id"].strip())
                bh, th = text_hash(row["content"]), text_hash(row["title"])
                if normalize(row["title"]):
                    all_titles.add(th)
                if not normalize(row["content"]):
                    continue
                node = protected.setdefault(bh, {"protected": True, "language": language, "id": row["id"].strip(),
                    "normalized_content_sha256": bh, "body": row["content"], "title_hashes": set(), "url_hashes": set()})
                node["title_hashes"].add(th)
    dev_ids, extra_hashes, dev_sources = development_ids(main)
    for language in spec["languages"]:
        if not dev_ids[language] <= annotated_ids[language] or not extra_hashes[language] <= protected.keys():
            raise ValueError("A development exposure cannot be covered by the annotated protection set")
    print(json.dumps({"stage": "sources_verified", "annotated_rows": annotated_count, "unique_protected_bodies": len(protected)}), flush=True)
    aliases = defaultdict(set)
    heaps, stats, duplicates = {}, {}, {}
    for language in spec["languages"]:
        heap, counts, seen_bodies, seen_ids, duplicate_ids = [], Counter(), set(), set(), set()
        relative = f"{language}/{main['full_source_files'][language]}"
        for row_index, row in enumerate(read_csv(base / relative)):
            counts["full_rows"] += 1
            article_id, body, title = row["id"].strip(), normalize(row["content"]), normalize(row["title"])
            bh, th, uk = text_hash(body), text_hash(title), canonical_url(row.get("url", ""))
            if article_id in seen_ids:
                duplicate_ids.add(article_id)
            seen_ids.add(article_id)
            if body and uk:
                aliases[bh].add(uk)
            if not article_id or not body or not title or uk is None:
                counts["exclude_missing_field_or_url"] += 1
                continue
            if article_id in annotated_ids[language] or bh in protected or th in all_titles:
                counts["exclude_protected_id_body_or_title"] += 1
                continue
            if not spec["min_normalized_body_characters"] <= len(body) <= spec["max_normalized_body_characters"]:
                counts["exclude_character_bounds"] += 1
                continue
            if title_in_body(body, title):
                counts["exclude_own_title_in_body"] += 1
                continue
            if bh in seen_bodies:
                counts["exclude_eligible_body_duplicate"] += 1
                continue
            seen_bodies.add(bh)
            rank = json_hash([spec["seed"], language, bh])
            candidate = {"protected": False, "language": language, "id": article_id,
                "source_file": relative, "row_index": row_index, "normalized_content_sha256": bh, "title_sha256": th,
                "raw_content_sha256": raw_hash(row["content"]), "raw_title_sha256": raw_hash(row["title"]),
                "body": row["content"].strip(), "title": row["title"].strip(), "rank": rank}
            item = (-int(rank, 16), row_index, candidate)
            if len(heap) < spec["shortlist_per_language"]:
                heapq.heappush(heap, item)
            elif item[0] > heap[0][0]:
                heapq.heapreplace(heap, item)
        heaps[language], stats[language], duplicates[language] = heap, dict(counts), duplicate_ids
        print(json.dumps({"stage": "shortlist", "language": language, "retained": len(heap), "counts": dict(counts)}), flush=True)
    protected_urls = {u for bh in protected for u in aliases.get(bh, ())}
    for bh, node in protected.items():
        node["url_hashes"] = sorted(aliases.get(bh, ()))
        node["title_hashes"] = sorted(node["title_hashes"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    cache = ROOT / ".cache/huggingface/hub" / ("models--" + spec["tokenizer_id"].replace("/", "--"))
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    import transformers
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer_id"], revision=spec["tokenizer_revision"], local_files_only=True)
    special_pattern = re.compile("|".join(re.escape(t) for t in tokenizer.all_special_tokens))
    pool = []
    for language in spec["languages"]:
        counts, accepted = Counter(), []
        for _, _, row in sorted(heaps[language], key=lambda item: item[2]["rank"]):
            counts["shortlist_examined"] += 1
            row["url_hashes"] = sorted(aliases[row["normalized_content_sha256"]])
            if row["id"] in duplicates[language]:
                counts["exclude_ambiguous_id"] += 1
                continue
            if protected_urls.intersection(row["url_hashes"]):
                counts["exclude_protected_url_alias"] += 1
                continue
            if special_pattern.search(row["body"]) or special_pattern.search(row["title"]):
                counts["exclude_special_token_text"] += 1
                continue
            encoded = encode_supervision(tokenizer, row["body"], row["title"])
            row["article_tokens"] = len(tokenizer.encode(row["body"], add_special_tokens=False))
            if row["article_tokens"] < spec["min_article_tokens"]:
                counts["exclude_short_article"] += 1
                continue
            if not spec["min_target_tokens"] <= encoded["target_tokens"] <= spec["max_target_tokens"]:
                counts["exclude_target_token_bounds"] += 1
                continue
            if encoded["sequence_tokens"] > spec["max_sequence_tokens"]:
                counts["exclude_sequence_limit"] += 1
                continue
            row.update(encoded)
            accepted.append(row)
            if len(accepted) == spec["audit_pool_per_language"]:
                break
        if len(accepted) != spec["audit_pool_per_language"]:
            raise ValueError(f"Insufficient token-eligible audit pool for {language}: {len(accepted)}")
        stats[language]["token_inspection"] = dict(counts)
        stats[language]["audit_pool"] = len(accepted)
        pool.extend(accepted)
        print(json.dumps({"stage": "token_pool", "language": language, "accepted": len(accepted), "counts": dict(counts)}), flush=True)
    del heaps, aliases
    gc.collect()
    nodes = [protected[k] for k in sorted(protected)] + pool
    sets = []
    for i, node in enumerate(nodes):
        sets.append({sys.intern(g) for g in grams(node["body"], spec["near_duplicate"]["character_n"])})
        if (i + 1) % 2000 == 0:
            print(json.dumps({"stage": "near_features", "nodes": i+1, "total": len(nodes)}), flush=True)
    print(json.dumps({"stage": "near_join", "nodes": len(nodes)}), flush=True)
    selected, graph = select_components(nodes, near_pairs(sets,
        spec["near_duplicate"]["jaccard_numerator"], spec["near_duplicate"]["jaccard_denominator"]), spec)
    print(json.dumps({"stage": "selected", "graph": graph}), flush=True)
    del sets
    gc.collect()
    for row in selected:
        if row["normalized_content_sha256"] in protected or row["title_sha256"] in all_titles or protected_urls.intersection(row["url_hashes"]):
            raise AssertionError("Protected exact-match leakage in selection")
        p, n = row["prompt_tokens"], row["sequence_tokens"]
        if n > spec["max_sequence_tokens"] or row["labels"][:p] != [-100]*p or row["labels"][p:] != row["input_ids"][p:]:
            raise AssertionError("Truncation or label mask mismatch")
    public = [metadata(row) for row in sorted(selected, key=lambda n: (n["language"], n["split"], n["rank"]))]
    cohort = {"config_id": spec["config_id"], "dataset_revision": spec["dataset_revision"], "records": public}
    output = ROOT / "data/processed" / spec["config_id"]
    for split in ["train", "validation"]:
        exclusive_jsonl(output / f"{split}.jsonl", [{**metadata(row), "input_ids": row["input_ids"], "labels": row["labels"]}
                        for row in sorted(selected, key=lambda n: (n["language"], n["rank"])) if row["split"] == split])
    audit = {"config_id": spec["config_id"], "scope": spec["limitations"], "annotated_rows": annotated_count,
        "unique_protected_bodies": len(protected), "development_ids_including_options": {lang: len(dev_ids[lang]) for lang in spec["languages"]},
        "all_development_exposures_covered_by_annotated_protection": True,
        "source_sha256": source_hashes, "development_source_sha256": dev_sources,
        "tokenizer_version": transformers.__version__, "tokenizer_chat_template_sha256": raw_hash(tokenizer.chat_template),
        "eos_token_id": tokenizer.eos_token_id, "candidate_statistics": stats, "component_audit": graph,
        "checks": {"selected_protected_component_overlap": 0, "selected_protected_body_title_observed_url_overlap": 0,
                   "selected_component_reuse": 0, "training_validation_component_overlap": 0,
                   "truncated_examples": 0, "prompt_mask_and_target_eos_alignment": "passed"},
        "token_statistics": {lang: {split: {"n": len(items), "max_sequence_tokens": max(r["sequence_tokens"] for r in items),
             "mean_sequence_tokens": sum(r["sequence_tokens"] for r in items)/len(items),
             "min_sequence_tokens": min(r["sequence_tokens"] for r in items)} for split in ["train", "validation"]
             for items in [[r for r in selected if r["language"] == lang and r["split"] == split]]} for lang in spec["languages"]}}
    for path, digest in code_hashes.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError("Preparation source changed during execution")
    write_json(directory / "cohort.json", cohort)
    write_json(directory / "audit.json", audit)
    freeze = {"config_id": spec["config_id"], "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "data fixed before CMHG adaptation; no quality result", "code_sha256": code_hashes,
        "files": {name: file_hash(directory / name) for name in ["protocol.json", "cohort.json", "audit.json"]},
        "processed_files": {str(path.relative_to(ROOT)).replace("\\", "/"): {"sha256": file_hash(path), "bytes": path.stat().st_size}
                            for path in [output / "train.jsonl", output / "validation.jsonl"]},
        "elapsed_seconds": time.perf_counter()-started}
    write_json(directory / "freeze.json", freeze)
    print(json.dumps({"complete": True, "train": spec["train_per_language"]*len(spec["languages"]),
                      "validation": spec["validation_per_language"]*len(spec["languages"]), "elapsed_seconds": freeze["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_qlora_data_v2")
    prepare(parser.parse_args().experiment)
