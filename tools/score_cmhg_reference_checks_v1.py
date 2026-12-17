"""Post-hoc controls on frozen outputs only. Local CPU, restartable, no new generation."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

from cmhg_main_common import ROOT, file_hash, json_hash, normalize, read_json, text_hash, write_json
from evaluate_cmhg_outputs import chrf_score

NAME = "cmhg_reference_checks_v1"
RUN = ROOT / "outputs" / NAME
MAIN = ROOT / "experiments/cmhg_main_v1"
METRIC = ROOT / "experiments/cmhg_cino_bertscore_v1"
RESULTS = ROOT / "results"
CONDS = ("before", "after")
LANGS = ("bo", "mn", "ug")
BLOCK = 50


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digit_control(text):
    m = re.search(r"\d+", text)
    if not m:
        return None
    i = m.end() - 1
    delta = -9 if unicodedata.decimal(text[i]) == 9 else 1
    changed = text[:i] + chr(ord(text[i]) + delta) + text[i+1:]
    check(changed != text and len(text) == len(changed), "invalid digit change")
    return changed


def indexed(path, fields):
    data = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            k = tuple(r[x] for x in fields)
            check(k not in data, "duplicate key")
            data[k] = r
    return data


def load():
    summary = RESULTS / "cmhg_qlora_eval_v1_results.json"
    paired = RESULTS / "cmhg_cino_bertscore_v1_paired.json"
    check(file_hash(summary) == "f803ee2ff0ff5a9bb05c78a39676df8bcf9a54be200940de0c3cee8f5f8d5679", "summary")
    check(file_hash(paired) == "d10800ceeb8a93e46562bcb60cc34f98911323a067ad16c8842c299cf88bbf03", "paired")
    frozen = read_json(METRIC / "freeze.json")
    check(file_hash(METRIC / "freeze.json") == read_json(paired)["metric_freeze_sha256"], "metric freeze")
    check(file_hash(METRIC / "protocol.json") == frozen["protocol_sha256"], "metric spec")
    check(file_hash(MAIN / "freeze.json") == frozen["main_freeze_sha256"], "main freeze")
    for name in ("cohort.json", "selection.json"):
        check(file_hash(MAIN / name) == read_json(MAIN / "freeze.json")["files"][name], name)
    hashes = {"summary": file_hash(summary), "paired": file_hash(paired),
              "cohort": file_hash(MAIN / "cohort.json"), "selection": file_hash(MAIN / "selection.json"),
              "scorer": file_hash(__file__), "chrF": file_hash(ROOT / "tools/evaluate_cmhg_outputs.py")}
    base = read_json(summary)
    paired_info = read_json(paired)
    rows, saved = {}, {}
    for cond in CONDS:
        predictions = ROOT / "outputs/cmhg_qlora_eval_v1" / cond / "predictions.jsonl"
        scores = ROOT / "outputs/cmhg_cino_bertscore_v1" / cond / "scores.jsonl"
        report = RESULTS / f"cmhg_cino_bertscore_v1_{cond}.json"
        check(file_hash(predictions) == base["prediction_sha256"][cond], "predictions")
        check(file_hash(report) == paired_info["source_reports_sha256"][cond], "report")
        check(file_hash(scores) == read_json(report)["score_file_sha256"], "scores")
        hashes[cond] = {"predictions": file_hash(predictions), "scores": file_hash(scores)}
        rows[cond] = indexed(predictions, ["task", "language", "article_id"])
        saved[cond] = indexed(scores, ["language", "article_id"])
        check(len(rows[cond]) == 3000 and len(saved[cond]) == 1500, "incomplete cohort")
    output = {}
    for lang in LANGS:
        co = {r["id"]: r for r in read_json(MAIN / "cohort.json")["languages"][lang]["selected"]}
        choices = {r["article_id"]: r for r in read_json(MAIN / "selection.json")["languages"][lang]["records"]}
        check(len(co) == 500 and co.keys() == choices.keys(), "choice keys")
        group = []
        for idx in sorted(co):
            article = {"meta": co[idx]}
            for cond in CONDS:
                gen, sel = [rows[cond][t, lang, idx] for t in ("generation", "selection")]
                score = saved[cond][lang, idx]
                for row in [gen, sel]:
                    check(row["condition"] == cond and row["run_identity"] == base["run_identity"], "identity")
                    check(not row["clipped"] and row["normalized_content_sha256"] == co[idx]["normalized_content_sha256"], "body")
                    check(text_hash(row["reference_title"]) == co[idx]["title_sha256"] == row["reference_sha256"], "title")
                check(text_hash(gen["prediction"]) == score["prediction_sha256"] and
                      score["reference_sha256"] == gen["reference_sha256"], "CINO hash")
                check(sel["correct_label"] == choices[idx]["correct_label"], "correct label")
                titles = []
                for x, y in zip(sel["choices"], choices[idx]["choices"], strict=True):
                    check(all(x[k] == y[k] for k in ("article_id", "label", "role")), "choice identity")
                    check(text_hash(x["title"]) == co[x["article_id"]]["title_sha256"], "choice title")
                    if x["role"] == "correct":
                        check(x["article_id"] == idx, "original article")
                        titles.insert(0, normalize(x["title"]))
                    else:
                        titles.append(normalize(x["title"]))
                check([x["role"] for x in sel["choices"] if x["role"] != "correct"] ==
                      ["random_negative", "hard_negative", "hard_negative"], "roles")
                check(len(set(titles)) == 4 and titles[0] == normalize(gen["reference_title"]), "titles")
                if cond == "after":
                    check(titles == article["titles"], "changed choices")
                    for r, key in ((gen, "gen"), (sel, "sel")):
                        check(r["prompt_token_sha256"] == article["before"][key]["prompt_token_sha256"], "changed prompt")
                article["titles"] = titles
                article[cond] = {"prediction": normalize(gen["prediction"]), "gen": gen, "sel": sel, "saved": score}
            group.append(article)
        output[lang] = group
    return output, hashes


def comparisons(articles):
    for i, a in enumerate(articles):
        for cond in CONDS:
            for j, ref in enumerate(a["titles"]):
                yield i, cond, j, a[cond]["prediction"], ref
        ref = a["titles"][0]
        changed = digit_control(ref)
        if changed:
            yield i, "digit", 0, changed, ref
            yield i, "self", 0, ref, ref


def blocks(data, hashes):
    for lang, group in data.items():
        for offset in range(0, len(group), BLOCK):
            chunk = group[offset:offset+BLOCK]
            inputs = list(comparisons(chunk))
            key = json_hash([hashes, lang, offset, inputs])
            yield RUN / f"{lang}_{offset:03d}.json", key, inputs, chunk


def verify(block, key, inputs, chunk):
    check(block["key"] == key and json_hash(block["values"]) == block["digest"], "stale or damaged block")
    for (i, condition, j, pred, ref), (c, f, public) in zip(inputs, block["values"], strict=True):
        check(all(math.isfinite(v) for v in (c, f, public)), "nonfinite")
        check(abs(c - public) < 1e-12, "SacreBLEU mismatch")
        if condition in CONDS and j == 0:
            check(abs(f - chunk[i][condition]["saved"]["F1"]) <= 1e-5, "CINO mismatch")
        if condition == "self":
            check(c == 1 and abs(f - 1) < 1e-5, "identity mismatch")


def main():
    os.chdir(ROOT)
    from run_cmhg_cino_bertscore import setup, MODEL, DEPENDENCIES, scorer_for, score_batch
    data, hashes = load()
    frozen = read_json(METRIC / "freeze.json")
    spec = read_json(METRIC / "protocol.json")
    tok = setup()
    for directory, field in [(ROOT, "code_sha256"), (MODEL, "model_file_sha256"),
                             (DEPENDENCIES / "bert_score", "library_core_sha256")]:
        for name, sha in frozen[field].items():
            check(file_hash(directory / name) == sha, name)
    for name, version in frozen["dependencies"].items():
        check(importlib.metadata.version(name) == version, name)
    scorer = scorer_for(spec)
    sys.path.append(str(ROOT / ".cache/metric_audit_deps"))
    from sacrebleu import __version__
    from sacrebleu.metrics import CHRF
    check(__version__ == "2.5.1", "SacreBLEU version")
    metric = CHRF(char_order=6, word_order=0, beta=2, lowercase=False, whitespace=True, eps_smoothing=False)
    all_blocks = list(blocks(data, hashes))
    texts = {s for _, _, pairs, _ in all_blocks for *_, pred, ref in pairs for s in (pred, ref)}
    lengths = [len(tok.encode(s, add_special_tokens=True, truncation=False)) for s in texts]
    check(min(lengths) > 2 and max(lengths) <= 512 and "" not in texts, "invalid length")
    print("preflight ok", len(texts), "max tokens", max(lengths), flush=True)
    for path, key, inputs, chunk in all_blocks:
        if path.exists():
            verify(read_json(path), key, inputs, chunk)
            print(path.stem, "validated", flush=True)
            continue
        scores = score_batch(scorer, [p for *_, p, r in inputs], [r for *_, p, r in inputs])
        values = [[chrf_score(p, r), f, metric.sentence_score(p, [r]).score / 100]
                  for (*_, p, r), (_, _, f) in zip(inputs, scores, strict=True)]
        block = {"key": key, "values": values, "digest": json_hash(values), "max_tokens_all": max(lengths)}
        verify(block, key, inputs, chunk)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        write_json(tmp, block)
        tmp.rename(path)
        print(path.stem, "saved", len(values), flush=True)


if __name__ == "__main__":
    main()
