"""Read-only exact-overlap readiness audit, not a train/validation split.

All annotated high/low rows are protected using NFC-normalized body/title
hashes. URLs are observable only through exact body matches in full CSVs.
Near-duplicate and training token-budget checks are explicitly not certified.
"""

import importlib.metadata
import importlib.util
import json
import platform
import shutil
from collections import Counter
from urllib.parse import urlsplit, urlunsplit

from cmhg_main_common import ROOT, file_hash, normalize, read_csv, read_json, text_hash


def url_key(value):
    try:
        parts = urlsplit(value.strip())
        if not parts.hostname:
            return None
        return text_hash(urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, "")))
    except ValueError:
        return None


def audit():
    output = ROOT / "results/cmhg_qlora_readiness_v1.json"
    if output.exists():
        raise FileExistsError("Keep prior readiness snapshot; use a new version")
    config_path = ROOT / "experiments/cmhg_main_v1/protocol.json"
    cohort_path = ROOT / "experiments/cmhg_main_v1/cohort.json"
    config, cohort = read_json(config_path), read_json(cohort_path)
    freeze = read_json(ROOT / "experiments/cmhg_main_v1/freeze.json")
    for name, expected in freeze["files"].items():
        if file_hash(ROOT / "experiments/cmhg_main_v1" / name) != expected:
            raise ValueError("Frozen evaluation files changed")
    old_audit = read_json(ROOT / "results/cmhg_full_audit.json")
    manifest = {r["file"]: r["sha256"] for r in read_csv(ROOT / "data/manifest.csv")
                if r["revision"] == config["dataset_revision"]}
    report = {"audit_id": "cmhg_qlora_readiness_v1", "date_jst": "2026-12-07",
              "dataset_revision": config["dataset_revision"], "python": platform.python_version(),
              "scope": "exact-match feasibility inventory only; no training dataset exported or approved",
              "normalization": "NFC + collapse whitespace + strip; separate ID/body/title/observed-URL checks",
              "environment": {name: importlib.metadata.version(name) if importlib.util.find_spec(name) else None
                              for name in ["torch", "transformers", "accelerate", "bitsandbytes", "peft", "trl", "datasets"]},
              "disk_free_bytes_snapshot": shutil.disk_usage(ROOT).free,
              "input_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p)
                               for p in [config_path, cohort_path, ROOT / "data/manifest.csv", __import__('pathlib').Path(__file__)]},
              "source_sha256": {}, "languages": {},
              "pending_gates": ["near-duplicate exclusion against ALL annotated rows and development exposures",
                                "internal training/validation near-duplicate and URL component separation",
                                "fixed training/validation IDs, hyperparameters and checkpoint-selection rule",
                                "tokenize full training prompts/targets with fixed tokenizer and account for truncation",
                                "representative full-length model backward, peak memory and throughput",
                                "adapter save/reload equivalence and matched before/after generation/selection evaluation"],
              "training_quality_evaluated": False}
    # Lightweight normalization probes before reading the corpus.
    assert text_hash("e\u0301  x") == text_hash("\u00e9\tx")
    assert url_key("https://EXAMPLE.org/a#x") == url_key("https://example.org/a#y")
    assert url_key("") is None
    for language in config["languages"]:
        base = ROOT / "data/raw/cmhg" / config["dataset_revision"] / language
        names = ["average_score_4_or_higher.csv", "average_score_below_4.csv", config["full_source_files"][language]]
        for name in names:
            relative = f"{language}/{name}"
            digest = file_hash(base / name)
            if manifest.get(relative) != digest:
                raise ValueError(f"Raw source mismatch: {relative}")
            report["source_sha256"][relative] = digest
        ids, bodies, titles = set(), set(), set()
        annotated_count = 0
        for name in names[:2]:
            for row in read_csv(base / name):
                annotated_count += 1
                if row["id"].strip():
                    ids.add(row["id"].strip())
                if normalize(row["content"]):
                    bodies.add(text_hash(row["content"]))
                if normalize(row["title"]):
                    titles.add(text_hash(row["title"]))
        main_bodies = {s["normalized_content_sha256"] for s in cohort["languages"][language]["selected"]}
        if len(main_bodies) != 500 or not main_bodies <= bodies:
            raise ValueError("Main evaluation bodies do not match annotated protection set")
        source = base / names[2]
        protected_urls = set()
        for row in read_csv(source):
            if normalize(row["content"]) and text_hash(row["content"]) in bodies:
                key = url_key(row.get("url", ""))
                if key:
                    protected_urls.add(key)
        counts, exclusions = Counter(), Counter()
        seen_all_bodies, retained_bodies = set(), set()
        for row in read_csv(source):
            counts["full_rows"] += 1
            article_id = row["id"].strip()
            body, title = normalize(row["content"]), normalize(row["title"])
            bh, th = text_hash(body), text_hash(title)
            uk = url_key(row.get("url", ""))
            flags = {"missing_required_field": not article_id or not body or not title,
                     "annotated_id": article_id in ids,
                     "annotated_body": bool(body) and bh in bodies,
                     "annotated_title": bool(title) and th in titles,
                     "observed_annotated_url": bool(uk) and uk in protected_urls}
            for name, value in flags.items():
                counts[f"independent_{name}"] += int(value)
            counts["main_body_overlap_rows"] += int(bool(body) and bh in main_bodies)
            if body:
                counts["duplicate_normalized_body_rows_within_full"] += int(bh in seen_all_bodies)
                seen_all_bodies.add(bh)
            reason = next((name for name, value in flags.items() if value), None)
            if reason:
                exclusions[reason] += 1
            elif bh in retained_bodies:
                exclusions["duplicate_body_after_filters"] += 1
            else:
                retained_bodies.add(bh)
                counts["retained_unique_bodies_after_exact_filters_only"] += 1
                counts["retained_without_observable_url"] += int(uk is None)
        if sum(exclusions.values()) + len(retained_bodies) != counts["full_rows"]:
            raise ValueError("Exclusion counts do not partition full rows")
        previous = old_audit["languages"][language]
        if (counts["full_rows"] != previous["rows"] or
                counts["independent_annotated_body"] != previous["full_rows_matching_annotated_normalized_content"]):
            raise ValueError("Current exact overlap differs from previous source audit")
        report["languages"][language] = {"annotated_rows_protected": annotated_count,
            "annotated_unique_body_hashes": len(bodies), "observed_protected_url_keys": len(protected_urls),
            "counts": dict(counts), "sequential_exclusion_order": list(flags) + ["duplicate_body_after_filters"],
            "sequential_exclusions": dict(exclusions)}
        print(json.dumps({"language": language, **dict(counts)}, ensure_ascii=True), flush=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    audit()
