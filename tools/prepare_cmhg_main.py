"""Freeze an independently audited CMHG cohort without loading a generator.

Public artifacts contain IDs/hashes/statistics only. No source article text or
prediction is copied into Git-trackable artifacts. Existing artifacts are never
overwritten; use a new config_id for a changed protocol.
"""

import argparse
import gc
import hashlib
import os
import random
from collections import Counter, defaultdict
from urllib.parse import urlsplit, urlunsplit

from cmhg_main_common import (ROOT, Components, file_hash, first_line_title, grams,
                              json_hash, near_pairs, normalize, read_csv, read_json,
                              text_hash, write_json)


def development_ids(config):
    ids = defaultdict(set)
    body_hashes = defaultdict(set)
    smoke = read_json(ROOT / config["development_id_file"])
    if smoke["revision"] != config["dataset_revision"]:
        raise ValueError("Development dataset revision mismatch")
    for language, values in smoke["languages"].items():
        ids[language].update(map(str, values))
    sources = {}
    for name in config["development_prediction_files"]:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"Required development exclusion file missing: {name}")
        sources[name] = file_hash(path)
        with path.open(encoding="utf-8") as handle:
            import json
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                language = row.get("language")
                article_id = row.get("article_id", row.get("id"))
                if language not in config["languages"] or article_id is None:
                    raise ValueError(f"Cannot identify development article in {name}")
                ids[language].add(str(article_id))
                # Titles exposed as options were also seen during development.
                for choice in row.get("choices") or []:
                    if choice.get("article_id") is not None:
                        ids[language].add(str(choice["article_id"]))
                if row.get("normalized_content_sha256"):
                    body_hashes[language].add(row["normalized_content_sha256"])
    sources[config["development_id_file"]] = file_hash(ROOT / config["development_id_file"])
    return ids, body_hashes, sources


def link_sources(path, body_indices, components):
    """Only exact normalized body matches can attach an observed URL."""
    urls = defaultdict(set)
    url_owner = {}
    host_counts = Counter()
    for row in read_csv(path):
        body = row["content"]
        indices = body_indices.get(text_hash(body)) if body.strip() else None
        if not indices:
            continue
        parts = urlsplit(row.get("url", "").strip())
        if not parts.hostname:
            continue
        canonical = urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path,
                               parts.query, ""))
        url_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        for i in indices:
            urls[i].add((url_hash, parts.hostname.lower()))
            if url_hash in url_owner:
                components.join(i, url_owner[url_hash])
            else:
                url_owner[url_hash] = i
        host_counts[parts.hostname.lower()] += 1
    return urls, host_counts


def build_choices(language, selected, rows, seed):
    """Metadata only: hydrate titles from pinned raw CSV during execution."""
    from prepare_selection_candidates import char_ngrams, jaccard
    features = {s["id"]: char_ngrams(rows[s["id"]]["title"] + " " +
                                   normalize(rows[s["id"]]["content"])[:500]) for s in selected}
    rng = random.Random(seed + sum(map(ord, language)))
    records = []
    positions = [i % 4 for i in range(len(selected))]
    rng.shuffle(positions)
    for target, position in zip(selected, positions):
        available = [s for s in selected if s["component"] != target["component"]
                     and s["title_sha256"] != target["title_sha256"]]
        random_negative = rng.choice(available)
        hard = sorted((s for s in available if s["id"] != random_negative["id"]),
                      key=lambda s: (-jaccard(features[target["id"]], features[s["id"]]),
                                     json_hash([seed, language, target["id"], s["id"]])))[:2]
        negatives = [{"article_id": random_negative["id"], "role": "random_negative"}] + [
            {"article_id": s["id"], "role": "hard_negative",
             "similarity": round(jaccard(features[target["id"]], features[s["id"]]), 6)}
            for s in hard]
        choices = []
        for i in range(4):
            item = {"article_id": target["id"], "role": "correct"} if i == position else negatives.pop(0)
            choices.append({"label": str(i + 1), **item})
        if len({text_hash(rows[c["article_id"]]["title"]) for c in choices}) != 4:
            raise AssertionError("Duplicate normalized option title")
        records.append({"article_id": target["id"], "correct_label": str(position + 1), "choices": choices})
    return records


def prepare(config_path):
    config = read_json(config_path)
    directory = ROOT / "experiments" / config["config_id"]
    if any((directory / name).exists() for name in ("cohort.json", "selection.json", "audit.json", "freeze.json")):
        raise FileExistsError("Frozen preparation exists; use a new config_id")
    if config["n_per_language"] % 4:
        raise ValueError("Cohort size must be divisible by four")
    model_cache = ROOT / ".cache/huggingface/hub" / ("models--" + config["tokenizer_id"].replace("/", "--"))
    if model_cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_id"],
                    revision=config["tokenizer_revision"], local_files_only=True)
    dev_ids, extra_dev_hashes, development_sources = development_ids(config)
    manifest = {row["file"]: row["sha256"] for row in read_csv(ROOT / "data/manifest.csv")
                if row["revision"] == config["dataset_revision"]}
    base = ROOT / "data/raw/cmhg" / config["dataset_revision"]
    cohort = {"config_id": config["config_id"], "dataset_revision": config["dataset_revision"], "languages": {}}
    selections = {"config_id": config["config_id"], "languages": {}}
    audit = {"config_id": config["config_id"], "development_sources": development_sources,
             "source_files": {}, "limitations": config["limitations"], "languages": {}}
    for language in config["languages"]:
        print(f"{language}: verifying source hashes", flush=True)
        names = ["average_score_4_or_higher.csv", "average_score_below_4.csv", config["full_source_files"][language]]
        for name in names:
            key = f"{language}/{name}"
            digest = file_hash(base / key)
            if key not in manifest or digest != manifest[key]:
                raise ValueError(f"Raw source does not match manifest: {key}")
            audit["source_files"][key] = digest
        high = list(read_csv(base / language / names[0]))
        low = list(read_csv(base / language / names[1]))
        rows = high + low
        id_counts = Counter(r["id"].strip() for r in rows)
        components = Components(len(rows))
        body_indices = defaultdict(list)
        for i, row in enumerate(rows):
            body_indices[text_hash(row["content"])].append(i)
        for indices in body_indices.values():
            for i in indices[1:]:
                components.join(indices[0], i)
        dev_hashes = {text_hash(r["content"]) for r in rows if r["id"].strip() in dev_ids[language]}
        dev_hashes.update(extra_dev_hashes[language])
        print(f"{language}: exact character-5gram Jaccard join over {len(rows)} annotated articles", flush=True)
        feature_sets = [grams(r["content"], config["near_duplicate_rule"]["character_shingle_n"]) for r in rows]
        pairs = []
        for a, b, similarity in near_pairs(feature_sets, config["near_duplicate_rule"]["jaccard_numerator"],
                                          config["near_duplicate_rule"]["jaccard_denominator"]):
            components.join(a, b)
            pairs.append({"row_a": a, "row_b": b, "jaccard": round(similarity, 6)})
        del feature_sets
        gc.collect()
        urls, host_counts = link_sources(base / language / names[2], body_indices, components)
        forbidden = {components.find(i) for i, r in enumerate(rows)
                     if i >= len(high) or r["id"].strip() in dev_ids[language]
                     or text_hash(r["content"]) in dev_hashes}
        eligible = []
        excluded = Counter()
        for i, row in enumerate(high):
            article_id = row["id"].strip()
            body, title = row["content"].strip(), row["title"].strip()
            reason = None
            if not article_id or not body or not title:
                reason = "missing_field"
            elif id_counts[article_id] != 1:
                reason = "duplicate_id"
            elif float(row["average_score"]) <= 4:
                reason = "score_at_or_below_4"
            elif components.find(i) in forbidden:
                reason = "development_or_low_score_component"
            elif first_line_title(row):
                reason = "embedded_first_line_title"
            if reason:
                excluded[reason] += 1
                continue
            tokens = len(tokenizer.encode(body, add_special_tokens=False))
            if tokens > config["article_token_budget"]:
                excluded["body_tokens_over_budget"] += 1
                continue
            digest = text_hash(body)
            eligible.append({"id": article_id, "row_index": i, "component": components.find(i),
                             "normalized_content_sha256": digest, "title_sha256": text_hash(title),
                             "content_tokens": tokens,
                             "title_substring_in_body": normalize(title) in normalize(body),
                             "observed_url_sha256": sorted({v[0] for v in urls[i]}),
                             "source_hosts": sorted({v[1] for v in urls[i]}),
                             "document_genre": "unverified",
                             "rank": json_hash([config["config_id"], language, digest])})
        selected, used_components, used_titles = [], set(), set()
        for row in sorted(eligible, key=lambda r: (r["rank"], r["id"])):
            if row["component"] in used_components or row["title_sha256"] in used_titles:
                continue
            selected.append(row)
            used_components.add(row["component"])
            used_titles.add(row["title_sha256"])
            if len(selected) == config["n_per_language"]:
                break
        if len(selected) != config["n_per_language"]:
            raise ValueError(f"Insufficient independent articles for {language}: {len(selected)}")
        assert not {s["id"] for s in selected} & dev_ids[language]
        assert not {s["normalized_content_sha256"] for s in selected} & dev_hashes
        by_id = {r["id"].strip(): r for r in high if id_counts[r["id"].strip()] == 1}
        choices = build_choices(language, selected, by_id, config["candidate_seed"])
        cohort["languages"][language] = {"selected_count": len(selected), "selected": selected}
        selections["languages"][language] = {"records": choices}
        audit["languages"][language] = {
            "annotated_rows": len(rows), "development_exposed_ids_including_options": len(dev_ids[language]),
            "near_duplicate_pairs": len(pairs), "near_pairs": pairs,
            "exclusions_in_filter_order": dict(excluded), "eligible_before_component_title_dedup": len(eligible),
            "selected_count": len(selected), "dev_id_overlap": 0, "dev_body_overlap": 0,
            "selected_unique_components": len(used_components),
            "selected_with_observed_url": sum(bool(s["observed_url_sha256"]) for s in selected),
            "selected_title_substring_in_body": sum(s["title_substring_in_body"] for s in selected),
            "matched_full_rows_host_counts": dict(host_counts),
            "correct_position_counts": dict(Counter(r["correct_label"] for r in choices)),
            "training_split_status": "not prepared; full-data near-duplicate audit deferred until QLoRA"}
        print(f"{language}: selected {len(selected)}; eligible={len(eligible)}; excluded={dict(excluded)}", flush=True)
    write_json(directory / "cohort.json", cohort)
    write_json(directory / "selection.json", selections)
    write_json(directory / "audit.json", audit)
    import subprocess
    from datetime import datetime, timezone
    code_files = ["tools/prepare_cmhg_main.py", "tools/cmhg_main_common.py", "tools/prepare_selection_candidates.py"]
    freeze = {"config_id": config["config_id"], "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "fixed before main-model output inspection",
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "code_sha256": {name: file_hash(ROOT / name) for name in code_files},
              "files": {name: file_hash(directory / name) for name in ("protocol.json", "cohort.json", "selection.json", "audit.json")}}
    write_json(directory / "freeze.json", freeze)
    print(f"Frozen {config['config_id']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/cmhg_main_v1/protocol.json")
    prepare(ROOT / parser.parse_args().config)
