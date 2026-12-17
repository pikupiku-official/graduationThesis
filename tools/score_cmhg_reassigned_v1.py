"""Negative control: keep all choices, reassign the generated outputs bijectively."""
import os
import random
import math
from cmhg_main_common import ROOT, read_json, write_json, file_hash, json_hash
from evaluate_cmhg_outputs import chrf_score
from score_cmhg_reference_checks_v1 import RUN, METRIC, CONDS, check, load, digit_control

REPEATS = 5


def mappings(g):
    rng = random.Random(42)
    forbidden = [{x["article_id"] for x in a["before"]["sel"]["choices"]} for a in g]
    draws = []
    while len(draws) < REPEATS:
        perm = list(range(len(g)))
        rng.shuffle(perm)
        if all(g[j]["meta"]["id"] not in forbidden[i] for i, j in enumerate(perm)) and perm not in draws:
            draws.append(perm)
    return draws


def tasks(g, perms):
    for i, a in enumerate(g):
        for c in CONDS:
            for u, perm in enumerate(perms):
                for j, title in enumerate(a["titles"]):
                    yield i, c, u, j, g[perm[i]][c]["prediction"], title
            ref = a["titles"][0]
            changed = digit_control(ref)
            if changed:
                yield i, c, "digit", 0, a[c]["prediction"], ref
                yield i, c, "digit", 1, a[c]["prediction"], changed


def units(data, hashes):
    for lang, g in data.items():
        perms = mappings(g)
        for lo in (0, 250):
            pairs = [p for p in tasks(g, perms) if lo <= p[0] < lo + 250]
            key = json_hash([hashes, file_hash(__file__), lang, lo, perms, pairs])
            yield lang, RUN / f"control_{lang}_{lo}.json", key, pairs


def validate(block, key, pairs, g):
    check(block["key"] == key and json_hash(block["scores"]) == block["digest"], "reassignment block")
    for (i, c, u, j, _, _), (x, y) in zip(pairs, block["scores"], strict=True):
        check(0 <= x <= 1 and math.isfinite(y), "invalid score")
        if u == "digit" and j == 0:
            check(abs(g[i][c]["saved"]["F1"] - y) < 1e-5, "original F1")


def main():
    os.chdir(ROOT)
    from run_cmhg_cino_bertscore import setup, MODEL, DEPENDENCIES, scorer_for, score_batch
    import importlib.metadata
    data, hashes = load()
    frozen = read_json(METRIC / "freeze.json")
    tok = setup()
    for directory, field in [(ROOT, "code_sha256"), (MODEL, "model_file_sha256"),
                             (DEPENDENCIES / "bert_score", "library_core_sha256")]:
        for name, sha in frozen[field].items():
            check(file_hash(directory / name) == sha, name)
    for name, version in frozen["dependencies"].items():
        check(importlib.metadata.version(name) == version, name)
    scorer = scorer_for(read_json(METRIC / "protocol.json"))
    for l, path, key, pairs in units(data, hashes):
        if path.exists():
            validate(read_json(path), key, pairs, data[l])
            print(path.stem, "verified", flush=True)
            continue
        check(all(s and 2 < len(tok.encode(s, add_special_tokens=True, truncation=False)) <= 512
                  for s in {s for *_, p, r in pairs for s in (p, r)}), "length")
        got = score_batch(scorer, [p for *_, p, r in pairs], [r for *_, p, r in pairs])
        values = [[chrf_score(p, r), f] for (*_, p, r), (_, _, f) in zip(pairs, got, strict=True)]
        block = {"key": key, "scores": values, "digest": json_hash(values)}
        validate(block, key, pairs, data[l])
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        write_json(tmp, block)
        tmp.rename(path)
        print(path.stem, "saved", len(values), flush=True)


if __name__ == "__main__":
    main()
