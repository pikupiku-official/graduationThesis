"""Re-link observed hosts via NFC/whitespace-normalized body hashes. No network."""
from collections import Counter, defaultdict
from itertools import combinations
from urllib.parse import urlsplit

from cmhg_main_common import read_csv, normalize, read_json, text_hash, file_hash, write_json, ROOT
from score_cmhg_reference_checks_v1 import MAIN, LANGS, RESULTS, check

TRAIN = ROOT / "experiments/cmhg_qlora_data_v2"


def check_file(path, digest):
    check(file_hash(path) == digest, "unexpected SHA-256: " + path.name)


def table(records):
    hosts = Counter(h for r in records for h in r["hosts"])
    return {"n": len(records), "linked": sum(bool(r["hosts"]) for r in records),
            "multi_host": sum(len(r["hosts"]) > 1 for r in records),
            "observed_hosts": dict(sorted(hosts.items())),
            "most_frequent_host": max(sorted(hosts), key=hosts.get) if hosts else None,
            "with_gov_cn": sum(any(h.endswith(".gov.cn") for h in r["hosts"]) for r in records),
            "bang_title": sum("!" in r["title"] for r in records),
            "bang_body": sum("!" in r["content"] for r in records),
            "replacement_title": sum("\ufffd" in r["title"] for r in records),
            "replacement_body": sum("\ufffd" in r["content"] for r in records)}


def get_eval(lang):
    source = f"{lang}/average_score_4_or_higher.csv"
    base = ROOT / "data/raw/cmhg" / read_json(MAIN / "cohort.json")["dataset_revision"]
    check_file(base / source, read_json(MAIN / "audit.json")["source_files"][source])
    raw = list(read_csv(base / source))
    lookup = {}
    for meta in read_json(MAIN / "cohort.json")["languages"][lang]["selected"]:
        row = raw[meta["row_index"]]
        check(row["id"].strip() == meta["id"] and text_hash(row["content"]) == meta["normalized_content_sha256"]
              and text_hash(row["title"]) == meta["title_sha256"], "input CSV")
        lookup[meta["id"]] = {"title": normalize(row["title"]), "content": normalize(row["content"]),
                              "hosts": set(meta["source_hosts"])}
    check(len(lookup) == 500, "missing article")
    return lookup


def main():
    for d in [MAIN, TRAIN]:
        for fn, digest in read_json(d / "freeze.json")["files"].items():
            check_file(d / fn, digest)
    check_file(TRAIN / "freeze.json", read_json(RESULTS / "cmhg_qlora_data_v2_verification.json")["freeze_sha256"])
    check_file(MAIN / "freeze.json", read_json(ROOT / "experiments/cmhg_cino_bertscore_v1/freeze.json")["main_freeze_sha256"])
    training = read_json(TRAIN / "cohort.json")
    check(training["dataset_revision"] == read_json(MAIN / "cohort.json")["dataset_revision"], "revision")
    base = ROOT / "data/raw/cmhg" / training["dataset_revision"]
    sources = read_json(MAIN / "audit.json")["source_files"]
    report = {"scope": "Post-hoc host linkage, not original publishers or document types",
              "script": file_hash(__file__), "dataset_revision": training["dataset_revision"],
              "cohort_sha256": [file_hash(d / "cohort.json") for d in (MAIN, TRAIN)], "languages": {}}
    splits = defaultdict(list)
    for lang in LANGS:
        evaluation = get_eval(lang)
        wanted = {r["row_index"]: r for r in training["records"] if r["language"] == lang}
        check(len(wanted) == 330, "train or validation count")
        source, = {r["source_file"] for r in wanted.values()}
        check_file(base / source, sources[source])
        records = defaultdict(list)
        seen = {text_hash(r["content"]) for r in evaluation.values()} | {r["normalized_content_sha256"] for r in wanted.values()}
        linked = defaultdict(set)
        for i, row in enumerate(read_csv(base / source)):
            digest = text_hash(row["content"])
            if digest not in seen and i not in wanted:
                continue
            host = urlsplit(row.get("url", "").strip()).hostname
            if host:
                linked[digest].add((host.lower(), text_hash(row["title"])))
            if i in wanted:
                meta = wanted[i]
                check(row["id"].strip() == meta["id"] and digest == meta["normalized_content_sha256"]
                      and text_hash(row["title"]) == meta["title_sha256"], "train CSV")
                records[meta["split"]].append({"content": normalize(row["content"]), "title": normalize(row["title"]),
                                               "id": meta["id"]})
        records["evaluation"] = [dict(r, id=k) for k, r in evaluation.items()]
        check([len(records[k]) for k in ("train", "validation", "evaluation")] == [300, 30, 500], "split sizes")
        report["languages"][lang] = {}
        for split, rows in records.items():
            for r in rows:
                digest = text_hash(r["content"])
                pairs = linked[digest]
                hosts = {h for h, _ in pairs}
                check(r.get("hosts", hosts) == hosts, "host list differs")
                r["hosts"] = hosts
                r["same_title"] = {h for h, t in pairs if t == text_hash(r["title"])}
                splits[split].append(((lang, r["id"]), digest))
            result = table(rows)
            # A stricter check distinguishes body-only matches from matching titles.
            result["linked_title_also_matches"] = sum(bool(r["same_title"]) for r in rows)
            result["top_host_title_also_matches"] = sum(result["most_frequent_host"] in r["same_title"] for r in rows)
            report["languages"][lang][split] = result
        print(lang, "source verification complete", flush=True)
    report["between_splits"] = {}
    for a, b in combinations(sorted(splits), 2):
        counts = [len({r[i] for r in splits[a]} & {r[i] for r in splits[b]}) for i in (0, 1)]
        check(counts == [0, 0], "split overlap")
        report["between_splits"][a + "_" + b] = dict(zip(["language_id", "normalized_body"], counts))
    path = RESULTS / "cmhg_source_linkage_v1.json"
    if path.exists():
        check(report == read_json(path), "existing host audit differs")
    else:
        write_json(path, report)


if __name__ == "__main__":
    main()
