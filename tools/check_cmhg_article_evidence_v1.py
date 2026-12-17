"""Cross-check selected claims independently and trace exact body substrings."""
from collections import Counter
import json
import re
from statistics import mean
import unicodedata

from audit_cmhg_sources_v1 import get_eval
from cmhg_main_common import ROOT, file_hash, read_json, write_json
from evaluate_cmhg_outputs import chrf_score
from score_cmhg_reference_checks_v1 import RESULTS, CONDS, LANGS, check


def indexed(path, task=None):
    obj = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if task and r["task"] != task:
                continue
            key = (r["language"], r["article_id"])
            check(key not in obj, "duplicate")
            obj[key] = r
    check(len(obj) == 1500, "count")
    return obj


def normalized(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def state(d):
    x = d["prediction"].strip()
    return "I" if x not in ("1", "2", "3", "4") else ("C" if x == d["correct_label"] else "W")


def main():
    main = read_json(RESULTS / "cmhg_qlora_eval_v1_results.json")
    diag = read_json(RESULTS / "cmhg_adaptation_diagnostics_v1.json")
    refs = read_json(RESULTS / "cmhg_reference_checks_v1.json")
    extra = read_json(RESULTS / "cmhg_reassigned_v1.json")
    gen, sel, cino = {}, {}, {}
    for c in CONDS:
        path = ROOT / "outputs/cmhg_qlora_eval_v1" / c / "predictions.jsonl"
        scores = ROOT / "outputs/cmhg_cino_bertscore_v1" / c / "scores.jsonl"
        check(file_hash(path) == main["prediction_sha256"][c], "predictions")
        check(file_hash(scores) == refs["inputs"][c]["scores"], "scores")
        gen[c], sel[c], cino[c] = indexed(path, "generation"), indexed(path, "selection"), indexed(scores)
    out = {"analysis": file_hash(__file__), "source_sha256": main["prediction_sha256"],
           "scope": "Post-hoc, exact normalized prediction in its own body. No copy mechanism inferred.",
           "languages": {}}
    for lang in LANGS:
        source = get_eval(lang)
        groups = {s: [] for s in ("00", "01", "10", "11")}
        moves = Counter()
        flags = Counter()
        gold = refs["languages"][lang]
        old = diag["languages"][lang]
        for idx, src in source.items():
            k = lang, idx
            p, f, z = [], [], []
            for c in CONDS:
                check(normalized(gen[c][k]["reference_title"]) == src["title"], "title")
                text = normalized(gen[c][k]["prediction"])
                check(bool(text), "empty")
                p.append(text)
                f.append(chrf_score(text, src["title"]))
                z.append(cino[c][k]["F1"])
                choices = [v for v in sel[c][k]["choices"] if v["role"] != "correct"]
                flags[c + "_unique"] += f[-1] > max(chrf_score(text, v["title"]) for v in choices) + 1e-6
                flags[c + "_bang"] += "!" in text
                flags[c + "_bang_invalid"] += "!" in text and state(sel[c][k]) == "I"
            moves["".join(state(sel[c][k]) for c in CONDS)] += 1
            groups["".join("1" if text in src["content"] else "0" for text in p)].append(f[1]-f[0])
            flags["opposite"] += (abs(f[1]-f[0]) > 1e-12 and abs(z[1]-z[0]) > 1e-6
                                  and (f[1]-f[0]) * (z[1]-z[0]) < 0)
            nums = re.findall(r"\d+", src["title"])
            if nums and nums[0] in set(re.findall(r"\d+", src["content"])):
                flags["target"] += 1
                has = [nums[0] in re.findall(r"\d+", t) for t in p]
                if has == [True, False]:
                    flags["lost"] += 1
                    flags["lost_up"] += f[1]-f[0] > 1e-12 and z[1]-z[0] > 1e-6
        for c in CONDS:
            check(flags[c+"_unique"] == gold["chrF"][c]["sole_top"], "rank")
            check(flags[c+"_bang"] == gold["profile"][c]["flags"]["any"], "bang")
            check(flags[c+"_bang_invalid"] == gold["profile"][c]["flags"]["any_invalid"], "overlap")
        num = extra["languages"][lang]["numbers"]
        check([flags[x] for x in ("target", "lost", "lost_up")] ==
              [num[x] for x in ("in_title_and_body", "lost", "lost_and_both_up")], "numeric transitions")
        check(all(moves[k] == v for k, v in old["choice_transitions"].items()), "choice cells")
        check(sum(len(ds) for ds in groups.values()) == 500, "groups")
        by_group = {s: {"n": len(ds), "mean_delta": mean(ds) if ds else None,
                        "contribution": sum(ds)/500} for s, ds in groups.items()}
        check(abs(sum(v["contribution"] for v in by_group.values()) - old["all"]["after_minus_before"]["mean"])
              < 1e-12, "contributions")
        for i, c in enumerate(CONDS):
            check(sum(len(ds) for s, ds in groups.items() if s[i] == "1") ==
                  gold["profile"][c]["contained_in_body"], "substring")
        out["languages"][lang] = {"cross_checks": dict(flags), "substring": by_group}
    target = RESULTS / "cmhg_article_evidence_v1.json"
    if target.exists():
        check(read_json(target) == out, "existing report differs")
    else:
        write_json(target, out)
    print("Verified article-level checks in all languages.")


if __name__ == "__main__":
    main()
