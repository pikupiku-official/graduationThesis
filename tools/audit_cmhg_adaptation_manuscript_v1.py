"""Stage E. Check manuscript tables against their sources, then validate key text and links."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from statistics import mean

from cmhg_main_common import ROOT, read_json, write_json, file_hash
from evaluate_cmhg_outputs import chrf_score

PAPER = ROOT / "paper/卒業論文.md"
ABSTRACT = ROOT / "paper/要旨.md"
BIB = ROOT / "references/references.bib"
AUDIT = ROOT / "results/cmhg_manuscript_audit_v5.json"
LANGS = ("bo", "mn", "ug")
CONDITIONS = ("before", "after")
METRICS = {"mean_article_chrF": "記事平均chrF", "char_lcs_f1": "文字LCS F1",
           "empty_generation_rate": "空生成率", "generation_token_limit_rate": "生成上限到達率",
           "selection_accuracy": "厳密4択正解率", "invalid_choice_rate": "無効回答率"}
SOURCES = {x: f"results/cmhg_{name}.json" for x, name in {
    "A": "thesis_audit_v1", "M": "qlora_eval_v1_results", "D": "adaptation_diagnostics_v1",
    "T": "qlora_train_v1_completion", "V": "qlora_data_v2_verification", "R": "reference_checks_v1",
    "Q": "reassigned_v1", "H": "source_linkage_v1", "X": "article_evidence_v1",
    "B": "cino_bertscore_v1_paired", "O": "cino_bertscore_v1_diagnostics",
    "L": "main_v1_tokenization_audit", "S": "selection_controls_v1_summary",
    "before": "cino_bertscore_v1_before", "after": "cino_bertscore_v1_after"}.items()}
SOURCES.update({x: f"experiments/cmhg_{name}/protocol.json" for x, name in {
    "data": "qlora_data_v2", "main": "main_v1", "train": "qlora_train_v1", "eval": "qlora_eval_v1",
    "metric": "cino_bertscore_v1"}.items()})
SOURCES["controls"] = "outputs/cmhg_cino_bertscore_v1/historical_direct/controls.json"
SOURCES["AI"] = "results/cmhg_ai_faithfulness_v1_review.json"
SOURCES["pool"] = "experiments/cmhg_main_v1/audit.json"
SOURCES["choices"] = "experiments/cmhg_main_v1/selection.json"
SOURCES["N"] = "results/cmhg_number_context_v1.json"
HEADERS = {
    "表1": "言語|学習記事数|検証記事数|評価記事数|学習・検証の系列上限（トークン）|評価本文の上限（トークン）",
    "表1補表": "エポック|更新数|bo|mn|ug|言語等重み平均|扱い",
    "表2": "言語|記事対|上限 前 件数（率）|上限 後 件数（率）|上限率差 pp［95%区間］",
    "表3": "言語|記事対|正解 前 件数（率）|正解 後 件数（率）|正解率差 pp［95%区間］|無効 前 件数（率）|無効 後 件数（率）|無効率差 pp［95%区間］",
    "表4": "言語|適応前|後 C|後 W|後 I|行合計",
    "表5a": "言語|記事対|chrF 前|chrF 後|chrF差［95%区間］",
    "表5b": "言語|記事対|適応前F1|適応後F1|対応差［95%区間］",
    "表6a": "言語|前→後|記事数|上昇|横ばい|低下|群平均差|全体差への寄与",
    "表6b": "言語|集計条件|記事対|chrF差［95%区間］",
    "表6c": "言語|生成文字数の中央値 前→後|適合率の平均差|再現率の平均差|β=1のchrF差［95%区間］",
    "表7a": "言語|指標|原見出しの変化|類似候補の変化|得点差の変化［95%区間］",
    "表7b": "言語|指標|適応前|適応後|組み替え 前|組み替え 後",
    "表8a": "言語|記事数|変更後の平均chrF|変更後の平均CINO|適応後の生成と比較した順位 chrF|同 CINO",
    "表8b": "言語|対象|前後とも出現|前のみ|後のみ|前後ともなし|前のみのうち両指標が上昇",
    "付表A": "言語|指標|記事対|適応前|適応後|対応差［95%区間］",
    "付表C": "対照|言語|組数|平均chrF|平均CINO-F1"
}
TABLE_INPUTS = dict(zip(HEADERS, ("H data main", "T train M", "M", "M", "D", "M", "before after B",
                                   "D", "D", "R", "R", "R Q", "R Q", "Q", "M", "O controls"), strict=True))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signed(x, digits):
    if x is None:
        return "—"
    return (f"{x:+.{digits}f}" if x else f"{x:.{digits}f}").replace("-", "−")


def ci(record, digits=4, factor=1):
    avg, lo, hi = [signed(v*factor, digits) for v in [record["mean"], *record["ci95"]]]
    return f"{avg}［{lo}, {hi}］"


def rate_info(r):
    both = [f'{round(r[c]*r["n"])}（{100*r[c]:.1f}%）' for c in CONDITIONS]
    return [*both, ci(r["after_minus_before"], 1, 100)]


def expected(d):
    rows = defaultdict(list)
    sizes = []
    for lang in LANGS:
        n = [d["H"]["languages"][lang][s]["n"] for s in ("train", "validation", "evaluation")]
        require(n == [d["data"]["train_per_language"], d["data"]["validation_per_language"],
                      d["main"]["n_per_language"]], "split counts")
        sizes.append(n)
        rows["表1"].append([lang, *n, d["data"]["max_sequence_tokens"], d["main"]["article_token_budget"]])
    rows["表1"].append(["計", *map(sum, zip(*sizes)), "—", "—"])
    for e, v in d["T"]["validation"].items():
        vals = [v["languages"][l]["mean_example_nll"] for l in LANGS] + [v["macro_mean_example_nll"]]
        use = "学習前の参照" if int(e) == 0 else ("採用" if int(e) == d["M"]["selected_epoch"] else "候補")
        rows["表1補表"].append([e, int(e)*d["train"]["optimizer_updates_per_epoch"],
                              *[f"{v:.4f}" for v in vals], use])
    for lang in LANGS:
        m, a, r, q = (d[k]["languages"][lang] for k in ("M", "D", "R", "Q"))
        h = m["mean_article_chrF"]
        n = h["n"]
        rows["表2"].append([lang, n, *rate_info(m["generation_token_limit_rate"])])
        rows["表3"].append([lang, n, *rate_info(m["selection_accuracy"]), *rate_info(m["invalid_choice_rate"])])
        grid = [[a["choice_transitions"][i+j] for j in "CWI"] for i in "CWI"]
        for state, vs in zip("CWI", grid):
            rows["表4"].append([lang, state, *vs, sum(vs)])
        rows["表4"].append([lang, "列合計", *map(sum, zip(*grid)), n])
        rows["表5a"].append([lang, n, *[f"{h[k]:.4f}" for k in CONDITIONS], ci(h["after_minus_before"])])
        rows["表5b"].append([lang, n, *[f'{d[c]["languages"][lang]["F1"]["mean"]:.6f}' for c in CONDITIONS],
                             ci(d["B"]["languages"][lang]["F1"], 6)])
        for k in ("00", "01", "10", "11"):
            t = a["cap_transitions"][k]
            rows["表6a"].append([lang, chr(96)+k+chr(96), *[t[j] for j in ("n", "up", "tie", "down")],
                                 signed(t["mean_delta"], 4), signed(t["contribution"], 5)])
        for k, desc in (("all", "全件・空白込み"), ("reference_absent", "本文に参照全文なし"),
                        ("whitespace_removed", "全件・空白除去")):
            rows["表6b"].append([lang, desc, a[k]["n"], ci(a[k]["after_minus_before"])])
        profile = r["profile"]
        rows["表6c"].append([lang, "→".join(f'{profile[c]["median_chars"]:g}' for c in CONDITIONS),
                             *[signed(profile[j]["change"]["mean"], 4) for j in ("P", "R")],
                             ci(profile["beta1"]["change"])])
        num = q["numbers"]
        ranks = ["／".join(str(num["after"][metric][k]) for k in
                          ("original_over_changed", "tie", "changed_over_original")) for metric in ("chrF", "CINO")]
        rows["表8a"].append([lang, num["digit_n"], *[f'{r["numbers"][k]["changed_mean"]:.6f}'
                                                   for k in ("chrF", "CINO")], *ranks])
        rows["表8b"].append([lang, *[num[k] for k in ("in_title_and_body", "retained", "lost", "gained", "neither",
                                                     "lost_and_both_up")]])
        for k, name in METRICS.items():
            val = m[k]
            if k in ("mean_article_chrF", "char_lcs_f1"):
                fmt = [f"{val[c]:.4f}" for c in CONDITIONS] + [ci(val["after_minus_before"])]
            else:
                fmt = [f"{val[c]*100:.1f}%" for c in CONDITIONS] + [ci(val["after_minus_before"], 1, 100)]
            rows["付表A"].append([lang, name, val["n"], *fmt])
    for metric, digits in (("chrF", 4), ("CINO", 6)):
        for lang in LANGS:
            r = d["R"]["languages"][lang][metric]
            placebo = d["Q"]["languages"][lang]["placebo"][metric]
            rows["表7a"].append([lang, metric, *[signed(r[j]["change"]["mean"], digits) for j in ("own", "similar")],
                                 ci(r["own_minus_similar"]["change"], digits)])
            ranges = []
            for c in CONDITIONS:
                v = [t["sole_top"] for t in placebo[c]]
                ranges.append(f"{min(v)}〜{max(v)}")
            rows["表7b"].append([lang, metric, *[r[c]["sole_top"] for c in CONDITIONS], *ranges])
    ctrl = defaultdict(list)
    for record in d["controls"]["records"]:
        ctrl[record["control"], record["language"]].append(
            (chrf_score(record["candidate"], record["reference"]), record["F1"]))
    for kind, label in (("identity", "自己一致"), ("wrong_reference", "別記事の参照同士"),
                        ("number_string_changed", "数字列の変更")):
        for lang in LANGS:
            pairs = ctrl[kind, lang]
            if not pairs:
                continue
            char, f = map(mean, zip(*pairs))
            old = d["O"]["languages"][lang][kind]
            require(len(pairs) == old["n"] and abs(f-old["F1_mean"]) < 1e-12, "control mismatch")
            if kind == "identity" and lang != "bo":
                require(rows["付表C"][0][2:] == ["各"+str(len(pairs)), f"{char:.6f}", f"{f:.6f}"], "self")
                continue
            rows["付表C"].append([label, "各言語" if kind == "identity" else lang,
                                 ("各" if kind == "identity" else "")+str(len(pairs)), f"{char:.6f}", f"{f:.6f}"])
    return rows


def verify_tables(text, d):
    report = {}
    rows = expected(d)
    lines = text.splitlines()
    for i, title in enumerate(lines):
        found = re.match(r"^#### ((?:付)?表\S+)　", title)
        if not found:
            continue
        name = found[1]
        require(name in HEADERS and name not in report, f"unexpected or duplicate table {name}")
        body = []
        for line in lines[i+2:]:
            if not line.startswith("|"):
                break
            body.append([s.strip() for s in line.strip().strip("|").split("|")])
        target = rows[name]
        require(len(body) == len(target)+2, f"{name} row count {len(body)-2} vs {len(target)}")
        require(body[0] == HEADERS[name].split("|"), f"{name} columns {body[0]}")
        require(len(body[1]) == len(body[0]) and all(re.fullmatch(":?-+:?", v) for v in body[1]), name)
        for r, (actual, correct) in enumerate(zip(body[2:], target, strict=True), 1):
            require(len(actual) == len(correct) == len(body[0]), f"{name} row {r} width")
            for j, (value, gold) in enumerate(zip(actual, correct), 1):
                require(value == str(gold), f"{name} row {r} col {j}: got {value}, expected {gold}")
        report[name] = {"line": i+1, "rows": len(target), "data_cells": sum(map(len, target)),
                        "sources": TABLE_INPUTS[name]}
    require(list(report) == list(HEADERS), "missing/reordered tables")
    return report

def verify_prose(text, abstract, d):
    """Anchor ordered numbers to each quantitative paragraph, with a compact evidence ledger."""
    ledger = []
    numbers = re.compile(r"[+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:%|件|記事| pp)?")

    def line(prefix, source, expected, doc="main", strict=True):
        doc_text = text if doc == "main" else abstract
        lines = [(i, s) for i, s in enumerate(doc_text.splitlines(), 1) if s.startswith(prefix)]
        require(len(lines) == 1, "missing/ambiguous prose: "+prefix)
        i, prose = lines[0]
        if strict:
            # Exclude model names, section references, percentages and exponents that are part of the method.
            clean = re.sub(r"4択|Qwen3-14B|F1|95%|表\d+[a-z]|10⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]+|U\+FFFD", "", prose)
            clean = re.sub(r"\]\([^)]*\)", "]", clean)
            actual = [v.replace("記事", "").replace("件", "").replace(" pp", "") for v in numbers.findall(clean)]
            require(actual == list(map(str, expected)), f"{doc} {i} {prefix}: got {actual} expected {expected}")
            values = numbers.findall(clean)
        else:
            for value in expected:
                require(str(value) in prose, f"{doc} {i} {prefix}: missing {value}")
            values = expected
        ledger.append([doc, i, source, "sequence" if strict else "phrases", values])

    main, diag, result, more, evidence, hosts, sizes = [d[k]["languages"] for k in ("M","D","R","Q","X","H","L")]
    sel = diag["mn"]["choice_transitions"]
    n = d["main"]["n_per_language"]
    before, after = CONDITIONS
    train_n = d["train"]["train_examples_per_epoch"]
    flags = result["mn"]["profile"]["after"]["flags"]
    invalid = sel["CI"] + sel["WI"]
    net = sel["CW"]+sel["CI"]-sel["WC"]
    numbers_mn = more["mn"]["numbers"]
    lost, up = numbers_mn["lost"], numbers_mn["lost_and_both_up"]
    bang_rank = more["mn"]["bang_rank"]
    cap_budget = d["eval"]["generate"]["generation_max_new_tokens"]
    lines_n = d["A"]["article_pairing"]["conditions"][before]["rows"]
    line("比較には単一GPU", "train, data, main", [d["data"]["train_per_language"], train_n, n], strict=False)
    line("学習後に得たアダプター", "A.article_pairing", [f"{n}記事", f"{3*n:,}記事", f"{lines_n:,}", f"{lines_n*2:,}"], strict=False)
    line("資料はCMHG", "main.dataset_revision, Xu et al. 2025 Table 4", [d["main"]["dataset_revision"],
         "66%と34%", "100%と0%", "85%と15%"], strict=False)
    line("選出後に、本文", "Q.mn.n_blank_after_removing_FEFF", [more["mn"]["n_blank_after_removing_FEFF"]]*2)
    line("評価候補の本文について", "D.reference_absent.n", [n-diag[l]["reference_absent"]["n"] for l in LANGS])
    line("学習・検証には、", "data.body, article, target, sequence", [f'{d["data"][x]:,}' for x in
         ("min_normalized_body_characters", "max_normalized_body_characters", "min_article_tokens",
          "min_target_tokens", "max_target_tokens", "max_sequence_tokens")])
    line("各言語600件", "data.audit_pool, V.records_verified, V.protected_unique_bodies_checked",
         [d["data"]["audit_pool_per_language"], d["V"]["records_verified"],
          f'{d["V"]["protected_unique_bodies_checked"]:,}', d["data"]["train_per_language"], d["data"]["validation_per_language"]], strict=False)
    line("基盤モデルとtokenizer", "train.model_revision, Qwen card", [d["train"]["model_revision"], "14.8B"], strict=False)
    tr = d["train"]
    line("LoRAは基盤の重み", "train.lora", [f'rank {tr["lora"]["r"]}', f'alpha {tr["lora"]["alpha"]}',
         f'dropout {tr["lora"]["dropout"]}'], strict=False)
    line("最適化はAdamW", "train.optimizer, T", [f'学習率{tr["learning_rate"]}',f'seedは{tr["seed"]}',
         f'勾配蓄積は{tr["gradient_accumulation"]}例',f'{tr["optimizer_updates_per_epoch"]}更新',
         f'{d["T"]["optimizer_updates"]}更新'], strict=False)
    line("いずれの課題もseed", "eval.generate, A.article_pairing", [d["eval"]["bootstrap"]["seed"],
         cap_budget, d["eval"]["generate"]["selection_max_new_tokens"], f'{lines_n:,}', 0])
    line("**対応差と区間**", "eval.bootstrap", [f'{d["eval"]["bootstrap"]["resamples"]:,}回',
         f'seedは{d["eval"]["bootstrap"]["seed"]}'], strict=False)
    line("全量ファイルとの本文照合", "H.evaluation.linked, linked_title_also_matches, with_gov_cn, observed_hosts",
         [*[hosts[l]["evaluation"]["linked"] for l in LANGS], *[hosts[l]["evaluation"]["linked_title_also_matches"] for l in LANGS],
          hosts["mn"]["evaluation"]["with_gov_cn"], hosts["mn"]["train"]["with_gov_cn"],
          hosts["ug"]["evaluation"]["linked"], hosts["ug"]["evaluation"]["observed_hosts"]["uy.aksxw.com"]])
    def count(l, metric, c):
        return round(n*main[l][metric][c])
    line("推論時の384", "M.generation_token_limit_rate, D.eos_at_limit, M.empty_generation_rate",
         [cap_budget,*[count(l,"generation_token_limit_rate",c) for l in LANGS for c in CONDITIONS],cap_budget,
          sum(sum(diag[l]["eos_at_limit"].values()) for l in LANGS), sum(count(l,"empty_generation_rate",c) for l in LANGS for c in CONDITIONS)])
    line("半角感嘆符 "+chr(96), "R.mn.profile.after.flags", [result["mn"]["profile"]["before"]["flags"]["only"],
         flags["only"], 0, flags["only"],flags["only_eos_before_cap"],flags["only_cap"],flags["only"],0,f'{flags["only_saved_CINO"]:.6f}'])
    def pp(l, metric="selection_accuracy"):
        obj = main[l][metric]["after_minus_before"]
        return [signed(100*x,1) for x in (obj["mean"], *obj["ci95"])]
    line("boでは厳密正解", "M.selection_accuracy, M.invalid_choice_rate",
         [v for l in ("bo","ug","mn") for v in [*[count(l,"selection_accuracy",c) for c in CONDITIONS], *pp(l)]] +
         [0,0,invalid,f"{invalid*100/n:.1f}%",*pp("mn","invalid_choice_rate")[1:],0])
    line("行は適応前", "D.choice_transitions.I", [sum(v for l in LANGS for k,v in diag[l]["choice_transitions"].items() if k.startswith("I"))])
    line("mnでは、適応前に正解", "D.mn.choice_transitions, R.mn.profile.after.flags",
         [count("mn","selection_accuracy",before),sel["CC"],sel["CW"],sel["CI"],sel["WC"]+sel["WW"]+sel["WI"],
          sel["WC"],sel["WI"],net,sel["CI"]+sel["CW"],sel["WC"],flags["invalid_bang_one_eos"],2])
    line("boとugでは、適応前", "D.bo/ug.choice_transitions",
         [diag[l]["choice_transitions"][k] for k in ("CW","WC") for l in ("bo","ug")]+[0])
    line("mnで生成に半角", "R.mn.profile.flags", [result["mn"]["profile"]["before"]["flags"]["any"],
         flags["any"],flags["any"],flags["any_invalid"],flags["any_correct"],flags["absent"],flags["absent_invalid"],
         flags["only"],flags["only_C_to_C"],flags["only_C_to_I"]])
    line("適応後のmnでは、生成", "R.profile.flags, H.bang_title",
         [flags["interior_replacement"],flags["any"],flags["interior_before_cap"],n,hosts["mn"]["train"]["n"],
          hosts["ug"]["evaluation"]["bang_title"],*[result["ug"]["profile"][c]["flags"]["any"] for c in CONDITIONS],0])
    line("個々の記事では、", "X.cross_checks.opposite", [evidence[l]["cross_checks"]["opposite"] for l in LANGS])
    line("採点実装の照合", "R.checks", [f'{d["R"]["checks"]["reproduced"]:,}',
         f'{d["R"]["checks"]["max_diff_sacrebleu_primary"]*1e16:.2f}', f'{d["R"]["checks"]["max_diff_cino_saved"]*1e7:.2f}',3])
    cap = {l:diag[l]["cap_transitions"] for l in LANGS}
    line("新たに上限へ達した", "D.cap_transitions.n", ["01",*[cap[l]["01"]["n"] for l in LANGS],
         "10",*[cap[l]["10"]["n"] for l in LANGS],cap["mn"]["01"]["n"],cap["mn"]["10"]["n"],
         cap["mn"]["01"]["n"]-cap["mn"]["10"]["n"]])
    def contribution(l,k):
        return signed(cap[l][k]["contribution"],5)
    line("01群のchrF平均差", "D.cap_transitions.mean_delta/down/contribution",
         ["01",*[signed(cap[l]["01"]["mean_delta"],4) for l in LANGS],
          *[v for l in ("mn","ug") for v in ["01",cap[l]["01"]["n"],cap[l]["01"]["down"]]],
          *[v for k in ("01","00","10","11") for v in (k,contribution("mn",k))],signed(diag["mn"]["all"]["after_minus_before"]["mean"],4),
          "10",contribution("bo","10"),"00",contribution("ug","00"),contribution("ug","01")])
    def delta(l,key):
        return signed(diag[l][key]["after_minus_before"]["mean"],4)
    line("本文中に正規化後の参照", "D.all/reference_absent.after_minus_before", [len(LANGS),delta("bo","all"),
         diag["bo"]["reference_absent"]["n"],delta("bo","reference_absent"),
         *[signed(diag["bo"][name]["after_minus_before"]["ci95"][0],4) for name in ("all","reference_absent")],
         *[delta(l,key) for l in ("mn","ug") for key in ("all","reference_absent")]])
    line("全件で空白を除去", "D.whitespace_removed.after_minus_before", [*[delta(l,"whitespace_removed") for l in LANGS],0])
    z = more["mn"]["sensitivity"]
    line("本文がU+FEFFと空白", "Q.mn.sensitivity", [n-z["n"],z["n"],*[signed(x,dig) for key,dig in (("chrF",4),("CINO",6))
         for x in (z[key]["change"]["mean"],*z[key]["change"]["ci95"])],
         *[signed(z[k]["change"]["mean"]*100,1) for k in ("cap","correct","invalid")],1])
    line("原見出しの文字数", "R.profile.reference_median_chars", [*[f'{result[l]["profile"]["reference_median_chars"]:g}' for l in LANGS],2,0,1])
    ug = evidence["ug"]["substring"]
    line("生成の全文が本文", "R.profile.contained_in_body, X.ug.substring",
         [*[result[l]["profile"][c]["contained_in_body"] for l in LANGS for c in CONDITIONS],
          ug["01"]["n"],signed(ug["01"]["mean_delta"],4),n,signed(ug["01"]["contribution"],5),
          ug["00"]["n"],signed(ug["00"]["contribution"],5)])
    mn = result["mn"]
    line("mnでは、類似候補", "R.mn.similar", [f'{mn[k]["similar"][c]:.{dig}f}' for k,dig in (("chrF",4),("CINO",6)) for c in CONDITIONS])
    line("各条件500記事。右", "Q.placebo, R.mn.chrF.tied_top", [n,2,len(more["mn"]["placebo"]["chrF"]["before"]),
         *[mn["chrF"][c]["tied_top"] for c in CONDITIONS]])
    line("mnの適応後に感嘆符", "Q.mn.bang_rank", [bang_rank["n"],4,0,bang_rank["n"],bang_rank["CINO"]])
    total_digits = sum(more[l]["numbers"]["digit_n"] for l in LANGS)
    total_target = sum(more[l]["numbers"]["in_title_and_body"] for l in LANGS)
    line("中央の2列", "Q.numbers.after, R.numbers", [2,total_digits,2,numbers_mn["digit_n"],
         numbers_mn["after"]["chrF"]["tie"],numbers_mn["after"]["CINO"]["original_over_changed"],
         numbers_mn["after"]["CINO"]["changed_over_original"]])
    line("対象は、原見出しの最初", "Q.numbers", [total_target,lost+numbers_mn["retained"],numbers_mn["gained"]+numbers_mn["retained"],
         lost,up,up,numbers_mn["lost_and_both_up_no_digits_after"]])
    line("この区別が最も", "R.mn.own/similar/own_minus_similar", [signed(mn[m][k]["change"]["mean"],dig)
         for m,dig in (("chrF",4),("CINO",6)) for k in ("own","similar","own_minus_similar")])
    line("平均の得点差", "R.mn.sole_top, Q.mn.bang_rank", [*[mn["chrF"][c]["sole_top"] for c in CONDITIONS],
         mn["chrF"]["gained_sole_top"]-mn["chrF"]["lost_sole_top"],mn["chrF"]["gained_sole_top"],mn["chrF"]["lost_sole_top"],
         *[result["ug"]["chrF"][c]["sole_top"] for c in CONDITIONS]])
    rank_before, rank_after = [mn["CINO"][c]["sole_top"] for c in CONDITIONS]
    net_top = rank_after - rank_before
    line("モンゴル語のCINOでは", "R.mn.CINO.sole_top, Q.mn.bang_rank; lower bound",
         [rank_before,rank_after,bang_rank["n"],bang_rank["CINO"],rank_after,bang_rank["CINO"],
          net_top,net_top-bang_rank["CINO"]])
    bo = result["bo"]["profile"]
    line("チベット語では、生成", "R.bo.profile.P/R", [*[f'{bo[c]["median_chars"]:g}' for c in CONDITIONS],
         bo["reference_median_chars"],signed(bo["P"]["change"]["mean"],4),signed(bo["R"]["change"]["mean"],4)])
    line("この動きは、チベット語", "B.bo.P/R", [0,*[signed(d["B"]["languages"]["bo"][k]["mean"],6) for k in ("P","R")],0])
    line("同じチベット語で、", "R.bo.profile.by_reference_in_body",
         [v for k in ("True","False") for v in (bo["by_reference_in_body"][k]["n"],signed(bo["by_reference_in_body"][k]["chrF_change"],4))])
    line("数字の点検は、", "R.numbers", [1,total_digits])
    all_mn, sub = [d["N"]["languages"]["mn"][k] for k in ("all", "restricted")]
    bad = all_mn["lost_both_up_unmatched_before"]
    line("mnの全500件で", "N.mn.all, R.mn.numbers", [all_mn[k] for k in ("n", "before_digit", "after_digit",
         "before_unmatched", "after_unmatched", "reference_any_digit", "reference_unmatched")])
    line("前後とも上限未満で文字", "N.mn.restricted", [sub[k] for k in ("n","target","lost","lost_both_up")])
    line("モンゴル語では、本文と", "Q.mn.numbers, N.mn.all.lost_both_up_unmatched_before", [lost,up,up,bad,up-bad])
    require(all_mn["after_unmatched"] == 0 and all_mn["lost_both_up"] == up, "unmatched digits")
    line("停止理由と出力文字列は", "R.mn.profile.after.flags, eval.generate",
         [flags["only"],flags["only_eos_before_cap"],cap_budget])
    line("モンゴル語の4択で", "D.mn.choice_transitions, eval.generate", [sel["CI"]+sel["CW"],sel["CW"],sel["CI"],
         sel["WC"],net,invalid,d["eval"]["generate"]["selection_max_new_tokens"]])
    line("さらに、4択が無効", "R.mn.profile.after.flags", [invalid,flags["any"],flags["any_correct"],
         flags["interior_replacement"],flags["interior_before_cap"]])
    line("この変化は、モンゴル語の数字", "N.mn.all, Q.mn.numbers",
         [*[all_mn[k] for k in ("before_digit", "after_digit", "before_unmatched", "after_unmatched")],
          lost+numbers_mn["retained"], numbers_mn["gained"]+numbers_mn["retained"]])
    line("追加学習後、原見出しと似た別記事", "R.bo/ug.chrF.own/similar",
         [signed(result["bo"]["chrF"][k]["change"]["mean"],4) for k in ("own","similar")] +
         [0] + [signed(result["ug"]["chrF"][k]["change"]["mean"],4) for k in ("own","similar")])
    line("組み替え対照は、", "Q.placebo.change", [len(more["mn"]["placebo"]["chrF"]["change"])])
    line("同一記事と同じ推論設定を用いた", "H.mn.evaluation.linked, Xu 2025", [f'{hosts["mn"]["evaluation"]["linked"]}件'], strict=False)
    line("同じ言語の中でも", "data.max_sequence_tokens, L.raw_body_tokens.median",
         [f'{d["data"]["max_sequence_tokens"]:,}',*[f'{sizes[l]["raw_body_tokens"]["median"]:,}'.removesuffix(".0") for l in LANGS]])
    line("本研究では、CMHGの三言語計", "train, main", [train_n,n])
    line("原見出しへの平均chrFは三言語", "M.mean_article_chrF, B.F1", [0])
    line("モンゴル語では、適応後に感嘆符だけ", "Q.mn.bang_rank, M.invalid_choice_rate, Q.mn.numbers",
         [bang_rank["n"],bang_rank["CINO"],0,invalid,lost,up])
    line("モンゴル語では学習後に感嘆符だけ", "Q.mn.bang_rank, M.invalid_choice_rate, Q.mn.numbers",
         [bang_rank["n"],invalid,lost,up], doc="abstract")
    line("本研究では、少量の追加学習", "train, main", [train_n,n], doc="abstract")
    line("原見出しに対する平均chrFの前後差", "M.mean_article_chrF, B.F1",
         [*[signed(main[l]["mean_article_chrF"]["after_minus_before"]["mean"], 4) for l in LANGS],0],
         doc="abstract")

    for l in LANGS:
        require((main[l]["generation_token_limit_rate"]["after_minus_before"]["mean"] < 0) == (l=="bo"), "cap sign")
        require(main[l]["mean_article_chrF"]["after_minus_before"]["mean"] > 0, "primary")
        require((main[l]["mean_article_chrF"]["after_minus_before"]["ci95"][0] <= 0) == (l=="bo"), "primary interval")
        for m in ("chrF","CINO"):
            control = more[l]["placebo"][m]
            r = result[l][m]
            require(r["own_minus_similar"]["change"]["ci95"][0] > 0 and
                    r["own_minus_similar"]["change"]["mean"] > max(control["change"]), "margin")
            require(r["own_minus_random"]["change"]["mean"] > 0, "random")
            require(result[l]["numbers"][m]["drop_above_tolerance"] == more[l]["numbers"]["digit_n"], "sensitivity")
            for c in CONDITIONS:
                require(r[c]["sole_top"] == r[c]["sole_top_exact"] > max(t["sole_top"] for t in control[c]), "baseline")
    rules = d["main"]["near_duplicate_rule"]
    annotated = sum(v["annotated_rows"] for v in d["pool"]["languages"].values())
    line("評価候補は、", "pool.annotated_rows, main.near_duplicate_rule, main.article_token_budget, Xu 2025 §4.2",
         [4, f'{d["main"]["article_token_budget"]:,}', f'{annotated:,}', rules["character_shingle_n"],
          rules["jaccard_numerator"]/rules["jaccard_denominator"], 1, n, 500, 2025, "4.2"])
    line("学習・検証の1,024", "data.max_sequence_tokens, main.article_token_budget",
         [f'{d["data"]["max_sequence_tokens"]:,}',f'{d["main"]["article_token_budget"]:,}'], strict=False)
    line("学習開始時と各", "T.validation_examples", [f'{d["T"]["validation_examples"]}例'], strict=False)
    line("両条件で基盤", "T.dependencies, T.gpu, A.provenance.python",
         [d["A"]["provenance"]["python"], d["T"]["gpu"].split("GeForce ")[-1],
          *[d["T"]["dependencies"][k] for k in ("torch","transformers","bitsandbytes","peft")]], strict=False)
    for lang in LANGS:
        records = d["choices"]["languages"][lang]["records"]
        random_counts, right = [0]*4, [0]*4
        for record in records:
            roles = [opt["role"] for opt in record["choices"]]
            require([opt["label"] for opt in record["choices"]] == list("1234"), "labels")
            require([r for r in roles if r != "correct"] == ["random_negative","hard_negative","hard_negative"], "order")
            require(roles.index("correct")+1 == int(record["correct_label"]), "choice key")
            right[roles.index("correct")] += 1
            random_counts[roles.index("random_negative")] += 1
        require(right == [n//4]*4 and random_counts == [n*3//4,n//4,0,0], "candidate positions")
    line("生成課題では、", "choices.records.choices.role, main.selection_design, prepare_cmhg_main",
         ["冒頭500コードポイント", f'各番号が{right[0]}記事', f'1番に{random_counts[0]}件',
          f'2番に{random_counts[1]}件', "3・4番には入らなかった"], strict=False)
    line("**停止と4択回答**", "eval.generate, main.selection_parse_rule",
         [cap_budget,cap_budget,1,4,1,n])
    line("今回の適応前後の生成計", "R.checks.reproduced, score_cmhg_reference_checks",
         [f'{d["R"]["checks"]["reproduced"]:,}件', "SacreBLEU 2.5.1", "1〜6-gram", "空白込み", "β=2"], strict=False)
    line("CINO-BERTScoreでは、", "metric.n_per_language, eval.primary_metrics/secondary_metrics",
         [f'{d["metric"]["n_per_language"]}記事', "95%区間",
          f'当初の{len(d["eval"]["primary_metrics"])+len(d["eval"]["secondary_metrics"])}指標'], strict=False)
    line("さらに、原見出しの得点", "main.n_per_language, R.tie_tolerance, Q.placebo.chrF",
         [3,n,4,len(more["bo"]["placebo"]["chrF"]["change"]),len(more["bo"]["placebo"]["chrF"]["change"])])
    line("各言語500記事について", "main.n_per_language", [n])
    metric = d["metric"]
    line("CINO-base-v2（", "metric, before/after.languages.truncated",
         [metric["model_id"], metric["model_revision"], f'第{metric["num_layers"]}層',
          metric["bert_score_distribution_version"], metric["dtype"], f'{metric["torch_threads"]}スレッド',
          f'バッチサイズ{metric["batch_size"]}', f'seed {metric["seed"]}', metric["max_tokens_including_special"],
          f'各{n*3:,}件', f'切り詰めは{sum(d[c]["languages"][l]["truncated"] for l in LANGS for c in CONDITIONS)}件'], strict=False)
    controls = d["O"]["languages"]
    line("固定ハッシュ順の", "O.identity, O.number_string_changed, metric.controls",
         [controls["bo"]["identity"]["n"],sum(controls[l]["identity"]["n"] for l in LANGS),
          sum(controls[l].get("number_string_changed",{}).get("n",0) for l in LANGS),1])
    return sorted(ledger, key=lambda row: (row[0], row[1]))

# The bib file is a project library. Only the final bibliography must be cited exhaustively.
REFERENCES = (
    ("人民网・中国共产党新闻网", "2014", "people2014-minority-editions"),
    ("Dettmers et al.", "2023", "dettmers-etal-2023-qlora"),
    ("He et al.", "2023", "he-etal-2023-blind"),
    ("Hu et al.", "2021", "hu-etal-2021-lora"),
    ("Pohle & Thiel", "2020", "pohle-thiel2020-digital-sovereignty"),
    ("Popović", "2015", "popovic-2015-chrf"),
    ("Qwen Team", "n.d.", "qwen3-14b-model-card"),
    ("Su et al.", "2026", "su-etal-2026-reinforcement"),
    ("UNESCO", "2025", "unesco2025-multilingualism-roadmap"),
    ("Xu et al.", "2025", "xu-etal-2025-cmhg"),
    ("Yang et al.", "2022", "yang-etal-2022-cino"),
    ("Zhang et al.", "2025", "zhang-etal-2025-milic"),
    ("Zhang et al.", "2020", "zhang-etal-2020-bertscore"),
    ("Zheng et al.", "2024", "zheng-etal-2024-selectors"),
)


def verify_references(text):
    _, rest = text.split("\n## 参考文献\n")
    refs, _ = rest.split("\n## 付録A")
    lines = [s for s in refs.splitlines() if s.strip()]
    require(len(lines) == len(REFERENCES), "reference count")
    entries = re.split(r"(?m)^@\w+\{", BIB.read_text("utf8"))[1:]
    bib = {e.split(",",1)[0]: e for e in entries}
    require(len(bib) == len(entries), "duplicate BibTeX key")
    cite = re.compile(r"([A-Z][A-Za-zć]+ et al\.|[A-Z][A-Za-zć]+(?: & [A-Z][a-z]+)?|Qwen Team|"
                      r"人民网・中国共产党新闻网|国家互联网信息办公室)(?:, |（)(\d{4}|n\.d\.)(?=,|）)")
    found = defaultdict(list)
    for i, line in enumerate(text.splitlines(), 1):
        for key in cite.findall(line):
            found[key].append(i)
    require(set(found) == {(a,y) for a,y,_ in REFERENCES}, f"author-year mismatch: {list(found)}")
    matched = {}
    for (author, year, key), line in zip(REFERENCES, lines, strict=True):
        name = author.split(" et al.")[0].split(" & ")[0]
        require(line.startswith(name) and (f"({year})" in line or f"（{year}年" in line), f"bibliography {key}")
        require(key in bib and (year == "n.d." or year in bib[key]), f"BibTeX {key}")
        # A DOI may include balanced parentheses. Use the URI until the final delimiter.
        url = line.split("](", 1)[1].split("・[", 1)[0].removesuffix(")")
        canonical = url.removeprefix("https://doi.org/").replace("-Abstract-Conference.html", "-Abstract.html")
        if key == "zheng-etal-2024-selectors":
            require("shr9PXz7T0" in url and "Large Language Models Are Not Robust Multiple Choice Selectors".lower()
                    in bib[key].replace("{","").replace("}","").lower(), key)
        else:
            require(canonical in bib[key], f"URL/DOI {key}")
        matched[key] = found[author, year]
    return matched


LINK_FILES = ("README.md", "paper/README.md", "experiments/README.md",
              "docs/研究設計_確定版.md", "docs/研究実行仕様書.md", "docs/進捗管理.md",
              "docs/仮完成_再開手順.md", "docs/文献調査.md", "results/cmhg_reference_checks_v1.md",
              "experiments/cmhg_reference_checks_v1/README.md")


def verify_links(text, abstract):
    docs = {PAPER: text, ABSTRACT: abstract}
    docs.update({ROOT / path: (ROOT / path).read_text("utf8") for path in LINK_FILES})
    counts = {}
    for path, doc in docs.items():
        count = 0
        for href in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)", doc):
            href = href.split("#")[0]
            if not href or re.match(r"\w+:", href):
                continue
            require((path.parent / href).resolve().exists(), f"{path.name}: broken link {href}")
            count += 1
        counts[path.relative_to(ROOT).as_posix()] = count
    return counts


def check_markdown(text):
    width = None
    tables = 0
    for i, line in enumerate(text.splitlines(), 1):
        if line.startswith("|"):
            if width is None:
                width = line.count("|")
                tables += 1
            require(line.endswith("|") and line.count("|") == width, f"markdown table, line {i}")
        else:
            width = None
    require(tables == len(HEADERS)+2, "expected two additional appendix link tables")
    require(re.findall(r"(?m)^## (\d+)\. ", text) == list("123456"), "chapter sequence")
    return tables

def provenance(d, hashes):
    audit = d["A"]
    require(audit["status"] == "stage_A_passed", "Stage A")
    saved = audit["provenance"]["sha256"]
    for key in ("M","V","main","choices","pool","train","data","eval"):
        require(hashes[key] == saved[SOURCES[key]], "Stage A file "+key)
    require(audit["article_pairing"]["run_identity"] == d["M"]["run_identity"] == d["D"]["run_identity"], "run")
    require(audit["training"]["selected_commit_sha256"] == d["T"]["selected_commit_sha256"] ==
            d["M"]["selected_commit_sha256"], "adapter")
    require(all(not any(pair.values()) for pair in d["H"]["between_splits"].values()), "split linkage")
    require(all(pair["shared_language_article_ids"] == pair["shared_nfc_normalized_bodies"] == 0
                for pair in audit["split_verification"]["overlaps"]), "split overlaps")
    r, extra = d["R"], d["Q"]
    require(hashes["controls"] == d["O"]["controls_sha256"], "controls")
    require(hashes["M"] == r["inputs"]["summary"] == d["D"]["hashes"]["summary"], "primary")
    require(hashes["B"] == r["inputs"]["paired"] and hashes["choices"] == r["inputs"]["selection"], "R input")
    require(hashes["H"] == r["source_check"] and extra["base_check"] == r["checks"]["block_digest"], "R and Q")
    require(d["N"]["base"] == hashes["R"] and d["N"]["previous"] == hashes["Q"], "number context")
    scripts = {
        "analyze_cmhg_adaptation_v1": d["D"]["hashes"]["source"],
        "evaluate_cmhg_outputs": r["inputs"]["chrF"],
        "score_cmhg_reference_checks_v1": r["inputs"]["scorer"],
        "analyze_cmhg_reference_checks_v1": r["analysis"],
        "audit_cmhg_sources_v1": d["H"]["script"],
        "score_cmhg_reassigned_v1": extra["scorer"],
        "analyze_cmhg_reassigned_v1": extra["analysis"],
        "check_cmhg_article_evidence_v1": d["X"]["analysis"],
        "check_cmhg_number_context_v1": d["N"]["analysis"],
    }
    for script, digest in scripts.items():
        require(file_hash(ROOT / "tools" / (script+".py")) == digest, f"script mismatch {script}")
    for c in CONDITIONS:
        path = f"outputs/cmhg_qlora_eval_v1/{c}/predictions.jsonl"
        require(file_hash(ROOT/path) == saved[path] == d["M"]["prediction_sha256"][c] == d["D"]["hashes"][c] ==
                d["X"]["source_sha256"][c] == r["inputs"][c]["predictions"], "saved outputs "+c)
        require(hashes[c] == d["B"]["source_reports_sha256"][c] and
                d[c]["score_file_sha256"] == r["inputs"][c]["scores"], "CINO "+c)
        counts = audit["article_pairing"]["conditions"][c]
        require(counts["rows"] == counts["unique_keys"] == d["eval"]["expected_predictions_per_condition"]
                and counts["missing_keys_against_reconstructed_prompts"] == counts["clipped_inputs"] == 0, c)
    return {"status": audit["status"], "completed_jst": audit["provenance"]["completed_jst"],
            "matched": audit["article_pairing"]["matched"], "predictions_sha256": d["M"]["prediction_sha256"],
            "verified_scripts": list(scripts)}


def negative_checks(text, abstract, d):
    """Run deliberate transcription errors on in-memory copies only."""
    cells = text.split("#### 表2　",1)[1].splitlines()[4].split("|")
    first, sign = "|".join(cells), cells[-2].strip()
    require(sign.startswith("−"), "unexpected sign in table 2")
    n_train = d["data"]["train_per_language"] * len(LANGS)
    altered = abstract.replace(f"計{n_train}件を用いて", f"計{n_train+1}件を用いて", 1)
    require(altered != abstract, "negative control did not change the abstract")

    cases = {
        "reversed_sign": (verify_tables,(text.replace(sign, "+"+sign[1:], 1),d),"表2 row 1 col 5"),
        "missing_row": (verify_tables,(text.replace(first+"\n", "", 1),d),"表2 row count"),
        "abstract_count": (verify_prose,(text,altered,d),"abstract "),
    }
    for name, (check, args, expected_message) in cases.items():
        try:
            check(*args)
        except ValueError as exc:
            require(str(exc).startswith(expected_message), f"unexpected error for {name}: {exc}")
        else:
            raise ValueError(f"negative control passed unnoticed: {name}")
    return list(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, default=PAPER, help="Check a temporary copy without writing a report.")
    parser.add_argument("--check-only", action="store_true", help="Validate current files without writing.")
    args = parser.parse_args()
    text, abstract = [p.read_text(encoding="utf-8") for p in (args.manuscript, ABSTRACT)]
    d = {k: read_json(ROOT/v) for k,v in SOURCES.items()}
    hashes = {k: file_hash(ROOT/v) for k,v in SOURCES.items()}
    stage_a = provenance(d, hashes)
    tables = verify_tables(text, d)
    markdown = check_markdown(text)
    ledger = verify_prose(text, abstract, d)
    references = verify_references(text)
    links = verify_links(text, abstract)
    negative = negative_checks(text, abstract, d)
    length = len("".join(abstract.splitlines()[4:]))
    require(400 <= length <= 600, "abstract outside the provisional length range")
    count = sum(t["data_cells"] for t in tables.values())
    summary = {"numeric_tables": len(tables), "other_tables": markdown-len(tables),
               "expected_cells": count, "matched_cells": count, "prose_checks":len(ledger),
               "references":len(references), "inline_citations":sum(map(len,references.values())),
               "local_links":sum(links.values()), "abstract_chars_without_header_date_newlines":length}
    report = {
        "audit_id": AUDIT.stem, "completed_jst": datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"),
        "status": "passed", "scope": "Markdown transcription and provenance. No human judgment, submission or layout check.",
        "summary": summary, "mismatches": [], "negative_controls_detected": negative,
        "sha256": {"paper":file_hash(args.manuscript), "abstract":file_hash(ABSTRACT), "bib":file_hash(BIB),
                   "script":file_hash(Path(__file__)), "literature_notes":file_hash(ROOT/"docs/文献調査.md")},
        "stage_A":stage_a, "inputs":{k:{"path":v,"sha256":hashes[k]} for k,v in SOURCES.items()},
        "tables": {k:{**v,"matched_cells":v["data_cells"]} for k,v in tables.items()},
        "quantitative_paragraphs": {"columns":["document","line","evidence","mode","values"],"entries":ledger},
        "citation_lines_by_bib_key":references, "relative_link_occurrences":links,
    }
    print(json.dumps(summary,ensure_ascii=False))
    print("Detected:", ", ".join(negative))
    if args.check_only or args.manuscript.resolve() != PAPER.resolve():
        print("Checks passed. No report written.")
        return
    if AUDIT.exists():
        prior = read_json(AUDIT)
        report["completed_jst"] = prior["completed_jst"]
        require(prior == report, "Existing report differs. Retain it and use a new version for a revised edition.")
        print("Existing report matches.")
    else:
        write_json(AUDIT,report)
        print("Saved", AUDIT.name)


if __name__ == "__main__":
    main()
