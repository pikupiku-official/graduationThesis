"""Controls for reassignment, numeral retention, and one visually empty input."""
from statistics import mean
import re
from analyze_cmhg_adaptation_v1 import classify
from analyze_cmhg_reference_checks_v1 import EPS, METRICS, check_scores, paired
from audit_cmhg_sources_v1 import get_eval
from cmhg_main_common import ROOT, read_json, write_json, file_hash, json_hash
from score_cmhg_reference_checks_v1 import check, load, RESULTS, CONDS
from score_cmhg_reassigned_v1 import units, validate, REPEATS


def numeral(g):
    subset = [a for a in g if "digit" in a]
    eligible = []
    for a in subset:
        ref = a["titles"][0]
        original = re.search(r"\d+", ref)[0]
        if original in re.findall(r"\d+", a["body"]):
            for c in CONDS:
                a[c]["first"] = original in re.findall(r"\d+", a[c]["prediction"])
            eligible.append(a)
    lost = [a for a in eligible if a["before"]["first"] and not a["after"]["first"]]
    def rises(a):
        return (a["after"]["chrF"][0] - a["before"]["chrF"][0] > 1e-12 and
                a["after"]["saved"]["F1"] - a["before"]["saved"]["F1"] > EPS)
    result = {"digit_n": len(subset), "in_title_and_body": len(eligible),
              "retained": sum(a["before"]["first"] and a["after"]["first"] for a in eligible),
              "lost": len(lost), "gained": sum(not a["before"]["first"] and a["after"]["first"] for a in eligible),
              "neither": sum(not a["before"]["first"] and not a["after"]["first"] for a in eligible),
              "lost_and_both_up": sum(map(rises, lost)),
              "lost_and_both_up_no_digits_after": sum(rises(a) and not re.search(r"\d", a["after"]["prediction"]) for a in lost)}
    for c in CONDS:
        scores = {}
        for k, m in enumerate(METRICS):
            diff = [a[c]["digit"][0][k]-a[c]["digit"][1][k] for a in subset]
            scores[m] = {"original_over_changed": sum(d > EPS for d in diff),
                         "tie": sum(abs(d) <= EPS for d in diff),
                         "changed_over_original": sum(d < -EPS for d in diff), "mean_gap": mean(diff)}
        result[c] = scores
    return result


def placebo(g):
    result = {}
    for k, m in enumerate(METRICS):
        result[m] = {}
        for c in CONDS:
            trials = []
            for t in range(REPEATS):
                scores = [[v[k] for v in a[c][t]] for a in g]
                check(all(len(row) == 4 for row in scores), "missing scores")
                trials.append({"sole_top": sum(row[0] - max(row[1:]) > EPS for row in scores),
                               "margin": mean(row[0] - mean(row[2:]) for row in scores)})
            result[m][c] = trials
        result[m]["change"] = [y["margin"]-x["margin"] for x, y in zip(result[m]["before"], result[m]["after"])]
    return result


def essentials(g):
    out = {"n": len(g)}
    for m in METRICS:
        out[m] = paired(g, lambda a, c: a[c][m][0] if m == "chrF" else a[c]["saved"]["F1"])
        out[m+"_margin"] = paired(g, lambda a, c: a[c][m][0] - mean(a[c][m][2:]))
    for key, fn in [("cap", lambda d: d["gen"]["generated_tokens"] == 384),
                    ("invalid", lambda d: classify(d["sel"]) == "I"), ("correct", lambda d: classify(d["sel"]) == "C")]:
        out[key] = paired(g, lambda a, c: int(fn(a[c])))
    return out


def main():
    data, hashes = load()
    base_check = check_scores(data, hashes)
    check(base_check == read_json(RESULTS / "cmhg_reference_checks_v1.json")["checks"], "score blocks")
    digests = []
    total = 0
    for lang, path, key, pairs in units(data, hashes):
        b = read_json(path)
        validate(b, key, pairs, data[lang])
        digests.append(b["digest"])
        total += len(pairs)
        for (i, c, rep, j, _, _), scores in zip(pairs, b["scores"], strict=True):
            dest = data[lang][i][c].setdefault(rep, [])
            check(j == len(dest), "order")
            dest.append(scores)
    report = {"scope": "diagnostics on fixed predictions, five negative controls; no randomization test",
              "analysis": file_hash(__file__), "scorer": file_hash(ROOT / "tools/score_cmhg_reassigned_v1.py"),
              "base_check": base_check["block_digest"], "extra_digest": json_hash(digests), "n_extra": total,
              "languages": {}}
    for lang, g in data.items():
        raw = get_eval(lang)
        for a in g:
            a["body"] = raw[a["meta"]["id"]]["content"]
        visible = [a for a in g if a["body"].replace("\ufeff", "").strip()]
        only = [a for a in g if re.fullmatch("!+", a["after"]["prediction"])]
        bang = {m: sum(a["after"][m][0] > max(a["after"][m][1:]) + EPS for a in only) for m in METRICS}
        for m in METRICS:
            bang[m + "_ties"] = sum(abs(a["after"][m][0] - max(a["after"][m][1:])) <= EPS for a in only)
        bang["n"] = len(only)
        bang["distinct_lengths"] = len({len(a["after"]["prediction"]) for a in only})
        report["languages"][lang] = {"placebo": placebo(g), "numbers": numeral(g), "bang_rank": bang,
            "n_blank_after_removing_FEFF": len(g) - len(visible),
            "sensitivity": essentials(visible) if len(g) != len(visible) else None}
    path = RESULTS / "cmhg_reassigned_v1.json"
    if path.exists():
        check(read_json(path) == report, "existing report differs")
    else:
        write_json(path, report)
    print("verified", total, "additional pairs")


if __name__ == "__main__":
    main()
