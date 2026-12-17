"""Reproduce the post-hoc checks from the 30 score blocks and original local material."""
from collections import Counter
import platform
import re
from statistics import mean, median

from analyze_cmhg_adaptation_v1 import classify
from audit_cmhg_sources_v1 import get_eval
from cmhg_main_common import mean_ci, file_hash, json_hash, read_json, write_json, ROOT
from evaluate_cmhg_outputs import chrf_score, char_ngrams
from score_cmhg_reference_checks_v1 import blocks, check, CONDS, load, NAME, RESULTS, verify

METRICS = ("chrF", "CINO")
EPS = 1e-6


def paired(group, fn):
    pairs = [(fn(a, "before"), fn(a, "after")) for a in group]
    return {"before": mean(x for x, _ in pairs), "after": mean(y for _, y in pairs),
            "change": mean_ci([y-x for x, y in pairs])}


def chrf_parts(p, r):
    precision, recall = [], []
    for n in range(1, min(6, len(p), len(r)) + 1):
        x, y = char_ngrams(p, n), char_ngrams(r, n)
        overlap = (x & y).total()
        precision.append(overlap / x.total())
        recall.append(overlap / y.total())
    P, R = mean(precision), mean(recall)
    return P, R, 2*P*R/(P+R) if P+R else 0.0


def check_scores(data, hashes):
    deltas, diffs, matched, maxima, digests = [], [], [], set(), []
    for path, key, inputs, chunk in blocks(data, hashes):
        block = read_json(path)
        verify(block, key, inputs, chunk)
        digests.append(block["digest"])
        maxima.add(block["max_tokens_all"])
        for (i, cond, j, pred, ref), (c, f, public) in zip(inputs, block["values"], strict=True):
            a = chunk[i]
            check(c == chrf_score(pred, ref), "recomputed chrF")
            diffs.append(abs(c-public))
            if cond in CONDS:
                d = a[cond]
                if j == 0:
                    matched.append(abs(c-public))
                    deltas.append(abs(f-d["saved"]["F1"]))
                    d["P"], d["R"], d["beta1"] = chrf_parts(pred, ref)
                    P, R = d["P"], d["R"]
                    check(abs(c - (5*P*R/(4*P+R) if P+R else 0)) < 1e-12, "P/R")
                for m, score in zip(METRICS, (c, f)):
                    d.setdefault(m, []).append(score)
            else:
                a[cond] = dict(zip(METRICS, (c, f)))
    check(len(maxima) == 1 and max(maxima) <= 512, "token lengths")
    check(len(digests) == 30 and len(deltas) == len(matched) == 3000, "incomplete")
    return {"n_blocks": len(digests), "block_digest": json_hash(digests), "max_tokens": max(maxima),
            "comparison_pairs": len(diffs), "reproduced": len(deltas), "max_diff_cino_saved": max(deltas),
            "max_diff_sacrebleu_primary": max(matched), "max_diff_sacrebleu_all": max(diffs)}


def contrasts(g, metric):
    def score(a, c):
        return a[c][metric]
    def max_gap(a, c):
        x, *other = score(a, c)
        return x - max(other)
    res = {"own": paired(g, lambda a, c: score(a, c)[0]),
           "random": paired(g, lambda a, c: score(a, c)[1]),
           "similar": paired(g, lambda a, c: mean(score(a, c)[2:])),
           "own_minus_similar": paired(g, lambda a, c: score(a, c)[0] - mean(score(a, c)[2:])),
           "own_minus_random": paired(g, lambda a, c: score(a, c)[0] - score(a, c)[1]),
           "sole_top": paired(g, lambda a, c: int(max_gap(a, c) > EPS))}
    for c in CONDS:
        ds = [max_gap(a, c) for a in g]
        res[c] = {"sole_top": sum(d > EPS for d in ds), "tied_top": sum(abs(d) <= EPS for d in ds),
                  "lower": sum(d < -EPS for d in ds), "sole_top_exact": sum(d > 0 for d in ds),
                  "over_random": sum(score(a, c)[0] - score(a, c)[1] > EPS for a in g)}
        check(abs(res["own"][c] - res["similar"][c] - res["own_minus_similar"][c]) < 1e-12, "margin")
    res["lost_sole_top"] = sum(max_gap(a, "before") > EPS >= max_gap(a, "after") for a in g)
    res["gained_sole_top"] = sum(max_gap(a, "before") <= EPS < max_gap(a, "after") for a in g)
    return res


def digit_checks(g):
    subset = [a for a in g if "digit" in a]
    res = {"n": len(subset)}
    for m in METRICS:
        original = [a["self"][m] for a in subset]
        changed = [a["digit"][m] for a in subset]
        drops = [x-y for x, y in zip(original, changed)]
        res[m] = {"self_mean": mean(original), "changed_mean": mean(changed), "mean_drop": mean(drops),
                  "median_drop": median(drops), "min_drop": min(drops), "max_drop": max(drops),
                  "drop_above_tolerance": sum(v > EPS for v in drops)}
    def digits(s):
        return set(re.findall(r"\d+", s))
    res["ref_digits_not_in_body"] = sum(bool(digits(a["titles"][0]) - digits(a["body"])) for a in subset)
    for cond in CONDS:
        def values(a):
            return digits(a[cond]["prediction"])
        res[cond] = {"any_digit": sum(bool(values(a)) for a in g),
                     "any_not_in_body": sum(bool(values(a) - digits(a["body"])) for a in g),
                     "first_ref_sequence_present": sum(re.search(r"\d+", a["titles"][0])[0] in values(a) for a in subset),
                     "all_distinct_ref_sequences_present": sum(digits(a["titles"][0]) <= values(a) for a in subset)}
    return res


def flags(g, c):
    def pred(a):
        return a[c]["prediction"]
    def cap(a):
        return a[c]["gen"]["generated_tokens"] == 384
    def invalid(a):
        return classify(a[c]["sel"]) == "I"
    only = [a for a in g if re.fullmatch("!+", pred(a))]
    bang = [a for a in g if "!" in pred(a)]
    no_bang = [a for a in g if "!" not in pred(a)]
    mid = [a for a in g if "\ufffd" in pred(a)[:-1]]
    return {"only": len(only), "only_cap": sum(map(cap, only)),
            "only_eos_before_cap": sum(not cap(a) and a[c]["gen"]["stop_reason"] == "eos" for a in only),
            "only_C_to_C": sum(classify(a["before"]["sel"]) == classify(a["after"]["sel"]) == "C" for a in only),
            "only_C_to_I": sum(classify(a["before"]["sel"]) == "C" and classify(a["after"]["sel"]) == "I" for a in only),
            "only_zero_chrF": sum(a[c]["chrF"][0] == 0 for a in only),
            "only_saved_CINO": mean(a[c]["saved"]["F1"] for a in only) if only else None,
            "any": len(bang), "any_cap": sum(map(cap, bang)), "any_invalid": sum(map(invalid, bang)),
            "any_correct": sum(classify(a[c]["sel"]) == "C" for a in bang),
            "absent": len(no_bang), "absent_invalid": sum(map(invalid, no_bang)),
            "invalid_bang_one_eos": sum(invalid(a) and a[c]["sel"]["prediction"] == "!" and
                                        a[c]["sel"]["generated_tokens"] == 2 and a[c]["sel"]["stop_reason"] == "eos" for a in g),
            "any_replacement": sum("\ufffd" in pred(a) for a in g),
            "interior_replacement": len(mid), "interior_also_bang": sum("!" in pred(a) for a in mid),
            "interior_before_cap": sum(not cap(a) for a in mid),
            "any_or_cap": sum(cap(a) or "!" in pred(a) for a in g),
            "no_letter": sum(not any(ch.isalpha() for ch in pred(a)) for a in g)}


def profile(g):
    out = {"n": len(g), "reference_median_chars": median(len(a["titles"][0]) for a in g),
           "body_median_tokens": median(a["meta"]["content_tokens"] for a in g)}
    for c in CONDS:
        out[c] = {"median_chars": median(len(a[c]["prediction"]) for a in g),
                  "exact": sum(a[c]["prediction"] == a["titles"][0] for a in g),
                  "contained_in_body": sum(a[c]["prediction"] in a["body"] for a in g),
                  "flags": flags(g, c)}
    for k in ["P", "R", "beta1"]:
        out[k] = paired(g, lambda a, c: a[c][k])
    def direction(x, eps):
        return "+" if x > eps else "-" if x < -eps else "0"
    out["change_sign_chrF_CINO"] = dict(sorted(Counter(
        direction(a["after"]["chrF"][0] - a["before"]["chrF"][0], 1e-12) +
        direction(a["after"]["saved"]["F1"] - a["before"]["saved"]["F1"], EPS) for a in g).items()))
    out["by_reference_in_body"] = {}
    for flag in [False, True]:
        subset = [a for a in g if a["meta"]["title_substring_in_body"] == flag]
        out["by_reference_in_body"][str(flag)] = {"n": len(subset),
            "chrF_change": mean(a["after"]["chrF"][0]-a["before"]["chrF"][0] for a in subset)}
    out["by_bang_after"] = {}
    for flag in [False, True]:
        subset = [a for a in g if ("!" in a["after"]["prediction"]) == flag]
        out["by_bang_after"][str(flag)] = {"n": len(subset), **{m + "_contribution": sum(
            a["after"][m][0] - a["before"][m][0] for a in subset)/len(g) for m in METRICS}}
    return out


def main():
    data, hashes = load()
    report = {"id": NAME, "scope": "exploratory; no factuality labels", "python": platform.python_version(),
              "inputs": hashes, "analysis": file_hash(__file__), "tie_tolerance": EPS,
              "source_check": file_hash(RESULTS / "cmhg_source_linkage_v1.json"),
              "checks": check_scores(data, hashes), "languages": {}}
    for lang, group in data.items():
        source = get_eval(lang)
        for article in group:
            article["body"] = source[article["meta"]["id"]]["content"]
            check(all(len(article[c][m]) == 4 for c in CONDS for m in METRICS), "missing contrast")
        row = {"profile": profile(group), "numbers": digit_checks(group)}
        for metric in METRICS:
            row[metric] = contrasts(group, metric)
        for cond in CONDS:
            prior = read_json(RESULTS / "cmhg_qlora_eval_v1_results.json")["languages"][lang]["mean_article_chrF"][cond]
            check(abs(prior - row["chrF"]["own"][cond]) < 1e-12, "prior mean")
        report["languages"][lang] = row
    path = RESULTS / (NAME + ".json")
    if path.exists():
        check(report == read_json(path), "existing report differs")
    else:
        write_json(path, report)
    print(report["checks"])


if __name__ == "__main__":
    main()
