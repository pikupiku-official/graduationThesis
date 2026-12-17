"""Post-hoc diagnostic on exact decimal strings. No factual or appropriateness labels."""
from collections import Counter
import re

from audit_cmhg_sources_v1 import get_eval
from check_cmhg_article_evidence_v1 import indexed, normalized
from cmhg_main_common import ROOT, file_hash, read_json, text_hash, write_json
from evaluate_cmhg_outputs import chrf_score
from score_cmhg_reference_checks_v1 import CONDS, LANGS, RESULTS, check


def strings(s):
    return re.findall(r"\d+", s)


def count_pair(src, outputs, f1):
    body, title = set(strings(src["content"])), strings(src["title"])
    gen = [normalized(row["prediction"]) for row in outputs]
    nums = [set(strings(s)) for s in gen]
    counts = {"n": 1, "reference_any_digit": int(bool(title)),
              "reference_unmatched": int(bool(set(title)-body))}
    for c, values in zip(CONDS, nums, strict=True):
        counts[c+"_digit"] = int(bool(values))
        counts[c+"_unmatched"] = int(bool(values-body))
    target = bool(title) and title[0] in body
    lost = target and title[0] in nums[0] and title[0] not in nums[1]
    both_up = (lost and f1[1]-f1[0] > 1e-6 and
               chrf_score(gen[1], src["title"])-chrf_score(gen[0], src["title"]) > 1e-12)
    counts.update(target=int(target), lost=int(lost), lost_both_up=int(both_up),
                  lost_both_up_no_digits_after=int(both_up and not nums[1]),
                  lost_both_up_unmatched_before=int(both_up and bool(nums[0]-body)))
    restricted = all(row["generated_tokens"] < row["max_new_tokens"] and
                     any(ch.isalpha() for ch in s) and "!" not in s and "\ufffd" not in s
                     for row, s in zip(outputs, gen, strict=True))
    return counts, restricted


def main():
    base = RESULTS/"cmhg_reference_checks_v1.json"
    prev = RESULTS/"cmhg_reassigned_v1.json"
    r, q = read_json(base), read_json(prev)
    out = {"analysis":file_hash(__file__), "base":file_hash(base), "previous":file_hash(prev),
           "scope":"Descriptive only. Unmatched = at least one exact Unicode decimal string absent in the body.",
           "restricted":"Both generations below budget, at least one Unicode letter each, no ASCII ! or U+FFFD.",
           "languages":{}}
    g, z = {}, {}
    for c in CONDS:
        pred = ROOT/"outputs/cmhg_qlora_eval_v1"/c/"predictions.jsonl"
        score = ROOT/"outputs/cmhg_cino_bertscore_v1"/c/"scores.jsonl"
        check(file_hash(pred) == r["inputs"][c]["predictions"], "predictions")
        check(file_hash(score) == r["inputs"][c]["scores"], "scores")
        g[c], z[c] = indexed(pred, "generation"), indexed(score)
    for lang in LANGS:
        counts, restricted = Counter(), Counter()
        for idx, src in get_eval(lang).items():
            key = lang, idx
            outputs = [g[c][key] for c in CONDS]
            check(all(row["normalized_content_sha256"] == text_hash(src["content"]) and
                      normalized(row["reference_title"]) == src["title"] for row in outputs), "source")
            vals, use = count_pair(src, outputs, [z[c][key]["F1"] for c in CONDS])
            counts.update(vals)
            if use:
                restricted.update(vals)
        old = r["languages"][lang]["numbers"]
        earlier = q["languages"][lang]["numbers"]
        check(counts["n"] == 500 and counts["reference_any_digit"] == old["n"], "sample")
        check(counts["reference_unmatched"] == old["ref_digits_not_in_body"], "reference")
        for c in CONDS:
            check(counts[c+"_digit"] == old[c]["any_digit"] and
                  counts[c+"_unmatched"] == old[c]["any_not_in_body"], "prediction")
        for a, b in (("target","in_title_and_body"), ("lost","lost"),
                     ("lost_both_up","lost_and_both_up"), ("lost_both_up_no_digits_after","lost_and_both_up_no_digits_after")):
            check(counts[a] == earlier[b], "transition: "+a)
        out["languages"][lang] = {"all":dict(counts), "restricted":dict(restricted)}
        print(lang, dict(counts), dict(restricted))
    target = RESULTS/"cmhg_number_context_v1.json"
    if target.exists():
        check(read_json(target) == out, "existing report differs")
    else:
        write_json(target, out)


if __name__ == "__main__":
    main()
