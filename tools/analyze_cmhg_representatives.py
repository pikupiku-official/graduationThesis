"""Ground a frozen 12-example AI review in exact output/source observations.

Detailed source text stays in ignored outputs/. Public artifacts contain IDs,
numeric diagnostics, evidence coordinates and bounded interpretations only.
No AI observation is promoted to human-confirmed semantic correctness.
"""

import difflib
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter

from cmhg_main_common import ROOT, file_hash, read_json, text_hash, write_json
from evaluate_cmhg_outputs import chrf_score, normalize_text

NOTES = {
    ("bo", "51960"): "上限停止と隣接反復を文字列で確認する例。参照との長さの差も大きい。反復は出力形式の観測であり、記事全体の内容判断とは区別する。",
    ("bo", "14559"): "元順序の選択は正解だが生成の参照一致は低い。生成の数字列3は本文に直接は現れず、本文には人名列挙と数字4がある。人数の集計対象や主述関係により両立する可能性もあるため、数値の不在だけで捏造とは断定しない。全文の意味対応は未判定。",
    ("bo", "2136"): "参照中の辞書語（終了を表す語）と生成の語句を照合する。元順序で選択を誤ったことから生成全体も誤りとは判断しない。出来事の段階・焦点の違いは確認候補にとどめる。",
    ("bo", "77545"): "参照と本文に共通する語句が生成にないかを照合する。高めの表面一致でも主要内容の保持は別問題である。全文の意味判断は未確認。",
    ("mn", "29665"): "参照に対して生成が短く、本文冒頭と共通する部分がある。EOS停止であり、短い出力を出力上限による切断とは扱わない。見出しとしての十分性は未判定。",
    ("mn", "2683"): "参照の約4分の1の長さでEOS停止した例。参照と本文にある語句の不在を記録し、主題を十分に保持したかは語句の照合と区別して未判定にする。",
    ("mn", "29929"): "生成は参照より長いがEOS停止している。本文冒頭との文字列一致と日付の数字を確認する。本文の一部を選び直した可能性を検討し、参照との差だけで捏造と判断しない。",
    ("mn", "20713"): "生成に現れる72は本文にも存在する。参照にない数値が生成にあるだけでは数値の捏造といえない。書籍を表す辞書語の有無も照合するが、全文正確性の判定はしない。",
    ("ug", "23467"): "生成に現れる10・8を本文と照合する。元順序での選択誤答と生成の正誤を同一視せず、参照と生成の情報選択の違いとして確認する。",
    ("ug", "46426"): "参照と生成で空白数が異なる。空白除去の補助スコアを主指標を置き換えず併記する。表面差と内容の一般化・誤りを分け、後者は未判定にする。",
    ("ug", "48794"): "参照には空白がなく、生成には空白がある。本文との連続一致部分と空白除去の感度を示す。選択誤答だけで生成も誤りとせず、固有名詞と述語の意味関係は未判定にする。",
    ("ug", "13458"): "本文と参照にある727が生成にはないことを確認する。これは参照と生成の情報選択の違いの証拠であり、生成した見出し全体が虚偽である証拠とはしない。",
}

ANCHORS = {
    ("bo", "14559"): [("decimal", "3"), ("decimal", "4"), ("literal", "བཀྲ་ཚེ")],
    ("bo", "2136"): [("literal", "མཇུག་སྒྲིལ")],
    ("bo", "77545"): [("literal", "དཔལ་འབྱོར་ཁེ་ཕན")],
    ("mn", "2683"): [("literal", "ᠳᠣᠣᠷ᠎ᠠ ᠠᠭᠠᠷ")],
    ("mn", "20713"): [("decimal", "72"), ("literal", "ᠨᠣᠮ")],
    ("ug", "23467"): [("decimal", "10"), ("decimal", "8")],
    ("ug", "13458"): [("decimal", "727")],
}

DICTIONARIES = [
    {"language": "bo", "article_id": "2136", "term": "མཇུག་སྒྲིལ",
     "gloss_ja": "終える・終了する", "checked_date": "2026-12-03",
     "url": "https://en.wiktionary.org/w/index.php?title=མཇུག་སྒྲིལ&oldid=78173619",
     "scope": "単語の語義照合のみ。文全体の意味の確認ではない。"},
    {"language": "mn", "article_id": "20713", "term": "ᠨᠣᠮ", "gloss_ja": "本・書籍",
     "checked_date": "2026-12-03", "url": "https://en.wiktionary.org/wiki/ᠨᠣᠮ#Mongolian",
     "scope": "単語の語義照合のみ。書名や文全体の意味の確認ではない。"},
]


def decimal_occurrences(text):
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\d+", text)]


def locate(text, kind, term):
    if kind == "decimal":
        return [(a, b) for value, a, b in decimal_occurrences(text) if value == term]
    return [(m.start(), m.end()) for m in re.finditer(re.escape(term), text)]


def tandem_repeat(text, min_unit=10, max_unit=80):
    best = None
    for start in range(len(text)):
        for size in range(min_unit, min(max_unit, (len(text) - start) // 3) + 1):
            unit = text[start:start + size]
            count = 1
            while text.startswith(unit, start + count * size):
                count += 1
            if count < 3:
                continue
            item = {"start": start, "unit_characters": size, "copies": count, "covered_characters": size * count,
                    "unit_sha256": hashlib.sha256(unit.encode("utf-8")).hexdigest()}
            if best is None or (item["covered_characters"], -size) > (best["covered_characters"], -best["unit_characters"]):
                best = item
    return best


def script_counts(text, language):
    ranges = {"bo": [(0x0F00, 0x0FFF)], "mn": [(0x1800, 0x18AF)],
              "ug": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]}
    return {"target_block_codepoints": sum(any(a <= ord(c) <= b for a, b in ranges[language]) for c in text),
            "latin_letters": sum("LATIN" in unicodedata.name(c, "") and c.isalpha() for c in text),
            "cyrillic_letters": sum("CYRILLIC" in unicodedata.name(c, "") and c.isalpha() for c in text)}


def analyze_example(example, generated, baseline_selection, control_rows):
    language, article_id = example["language"], example["article_id"]
    if generated["language"] != language or generated["article_id"] != article_id:
        raise ValueError("Review/source ID mismatch")
    ref, pred, body = map(normalize_text, (generated["reference_title"], generated["prediction"], example["article"]))
    if ref != example["reference_title"] or pred != example["prediction"]:
        raise ValueError("Review draft differs from pinned predictions")
    primary = chrf_score(pred, ref)
    if abs(primary - example["chrF"]) > 1e-12:
        raise ValueError("Primary metric mismatch")
    auxiliary = chrf_score(re.sub(r"\s+", "", pred), re.sub(r"\s+", "", ref))
    matching = difflib.SequenceMatcher(None, pred, body, autojunk=False).find_longest_match()
    overlap = {"prediction_start": matching.a, "body_start": matching.b, "characters": matching.size,
               "coordinate_system": "Unicode NFC + whitespace collapse; codepoint offsets"}
    anchor_reports, private_anchors = [], []
    for kind, term in ANCHORS.get((language, article_id), []):
        found = {name: locate(value, kind, term) for name, value in (("body", body), ("reference", ref), ("prediction", pred))}
        item = {"kind": kind, "term": term, "occurrences": {name: len(v) for name, v in found.items()},
                "offsets": {name: [list(pair) for pair in v] for name, v in found.items()}}
        anchor_reports.append(item)
        private_anchors.append({**item, "body_contexts": [body[max(0, a - 65):min(len(body), b + 90)] for a, b in found["body"]]})
    controls = []
    for condition in ("with_article", "without_article"):
        for shift in range(4):
            if condition == "with_article" and shift == 0:
                row = {**baseline_selection, "selected_candidate_id": next(
                    (str(c["article_id"]) for c in baseline_selection["choices"] if c["label"] == baseline_selection["parsed_label"]), None)}
            else:
                row = control_rows[(language, article_id, condition, shift)]
            controls.append({"condition": condition, "shift": shift, "correct": row["selection_correct"],
                             "correct_label": row["correct_label"], "parsed_label": row["parsed_label"],
                             "selected_candidate_id": row["selected_candidate_id"]})
    public = {"language": language, "article_id": article_id, "stratum": example["stratum"],
              "status": "ai_draft; human and independent expert review absent", "full_semantic_correctness": "unconfirmed",
              "normalized_body_sha256": text_hash(body), "original_selection_correct": baseline_selection["selection_correct"],
              "chrF_primary": primary, "chrF_without_whitespace_posthoc": auxiliary,
              "whitespace_sensitivity_delta": auxiliary - primary,
              "reference_characters": len(ref), "prediction_characters": len(pred),
              "prediction_reference_length_ratio": len(pred) / len(ref),
              "reference_spaces": sum(c.isspace() for c in ref), "prediction_spaces": sum(c.isspace() for c in pred),
              "stop_reason": generated["stop_reason"], "generated_tokens": generated["generated_tokens"],
              "tandem_repeat": tandem_repeat(pred), "script_observations": script_counts(pred, language),
              "longest_contiguous_source_match": overlap, "anchors": anchor_reports,
              "controls": controls, "inspection_note_ja": NOTES[(language, article_id)],
              "dictionary_checks": [r for r in DICTIONARIES if (r["language"], r["article_id"]) == (language, article_id)]}
    private = {**public, "article": example["article"], "normalized_article": body,
               "reference_title": ref, "prediction": pred, "anchor_contexts": private_anchors,
               "source_overlap_text": pred[matching.a:matching.a + matching.size]}
    return public, private


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-id", default="cmhg_representative_review_v2")
    review_id = parser.parse_args().review_id
    if not re.fullmatch(r"cmhg_representative_review_v\d+", review_id):
        raise ValueError("Use a versioned representative-review identifier")
    main_run = ROOT / "outputs/cmhg_main_v1_direct"
    controls_run = ROOT / "outputs/cmhg_selection_controls_v1"
    main_completion, controls_completion = read_json(main_run / "completion.json"), read_json(controls_run / "completion.json")
    for name, digest in main_completion["prediction_sha256"].items():
        if file_hash(main_run / name) != digest:
            raise ValueError("Main prediction checksum mismatch")
    if file_hash(controls_run / "predictions.jsonl") != controls_completion["prediction_sha256"]:
        raise ValueError("Control prediction checksum mismatch")
    examples = read_json(main_run / "review_draft.json")
    if len(examples) != 12 or {(r["language"], r["article_id"]) for r in examples} != set(NOTES):
        raise ValueError("Do not change the previously sampled twelve examples")
    def records(path):
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    generated = {(r["language"], r["article_id"]): r for r in records(main_run / "generation.jsonl")}
    selection = {(r["language"], r["article_id"]): r for r in records(main_run / "selection.jsonl")}
    controls = {(r["language"], r["article_id"], r["condition"], r["shift"]): r for r in records(controls_run / "predictions.jsonl")}
    public, private = [], []
    for example in examples:
        key = example["language"], example["article_id"]
        a, b = analyze_example(example, generated[key], selection[key], controls)
        public.append(a)
        private.append(b)
    sources = {str(path.relative_to(ROOT)).replace("\\", "/"): file_hash(path) for path in (
        main_run / "review_draft.json", main_run / "generation.jsonl", main_run / "selection.jsonl",
        controls_run / "predictions.jsonl", controls_run / "summary.json", ROOT / "tools/analyze_cmhg_representatives.py")}
    report = {"review_id": review_id, "review_date": "2026-12-03",
        "status": "mechanical and bounded lexical/numeric AI inspection complete; full semantic correctness unconfirmed",
        "revision_note": "v2 clarifies bo/14559: digit 3 is absent from body, digit 4 and listed names require contextual interpretation; original sample is unchanged; v1 intermediate retained",
        "sampling": "unchanged original 12 examples; not a population error-rate estimate",
        "posthoc_analysis": "whitespace-removal score is supplementary, not a replacement for the pinned main metric",
        "sources_sha256": sources, "examples": public, "dictionaries": DICTIONARIES}
    output = ROOT / "outputs" / review_id
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "review_details.json", {**report, "examples": private})
    write_json(ROOT / "results" / (review_id + ".json"), report)
    lines = ["# 代表例12件の確認（AI草案）", "", "2026年12月3日。抽出済みの各言語4件を変更せず点検した。停止・長さ・反復・語句／数値の出現は保存済み出力と原文で照合した。全文の意味的正確性、本人確認、専門読者の独立評価は未完了。", "",
        "| 言語 / ID | 抽出区分 | 主指標 | 空白除去補助 | 長さ比 | 停止 | 本文あり4順序正解 | 本文なし4順序正解 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |"]
    for r in public:
        correct = {c: sum(x["correct"] for x in r["controls"] if x["condition"] == c) for c in ("with_article", "without_article")}
        lines.append(f"| {r['language']} / {r['article_id']} | {r['stratum']} | {r['chrF_primary']:.3f} | {r['chrF_without_whitespace_posthoc']:.3f} | {r['prediction_reference_length_ratio']:.2f} | {r['stop_reason']} | {correct['with_article']}/4 | {correct['without_article']}/4 |")
    lines += ["", "空白除去は事後的な感度確認であり、主結果や抽出対象を差し替えない。表中の正解回数は同じ記事の繰り返しであり、独立した4記事とは数えない。", ""]
    for r in public:
        lines += [f"## {r['language']} / {r['article_id']}", "", r["inspection_note_ja"], "",
                  f"参照{r['reference_characters']}字、生成{r['prediction_characters']}字、生成{r['generated_tokens']} token、停止理由 `{r['stop_reason']}`。本文との最長連続一致は{r['longest_contiguous_source_match']['characters']}字。"]
        if r["tandem_repeat"]:
            t = r["tandem_repeat"]
            lines += [f"同一の{t['unit_characters']}字単位が隣接して{t['copies']}回現れる（反復範囲{t['covered_characters']}字）。"]
        for anchor in r["anchors"]:
            v = anchor["occurrences"]
            lines += [f"照合対象 `{anchor['term']}`：本文{v['body']}箇所、参照{v['reference']}箇所、生成{v['prediction']}箇所。"]
        for dictionary in r["dictionary_checks"]:
            lines += [f"辞書語義の照合：[{dictionary['term']}]({dictionary['url']})＝{dictionary['gloss_ja']}。単語レベルの根拠であり、文全体の意味を保証しない。"]
        lines += ["", "全文の内容対応：未確認。AI草案としての観察を、本人確認済みの評価に置き換えない。", ""]
    lines += ["## 詳細と再現", "", f"- [数値・座標・ハッシュを含むJSON]({review_id}.json)",
        f"- 原文・参照・生成・根拠周辺の全文対照：`outputs/{review_id}/review_packet.md`（Git対象外）",
        "- 元の `review_draft.json`、予測、固定設定は上書きしていない。", ""]
    with (ROOT / "results" / (review_id + ".md")).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    packet = ["# 原文対照：代表例12件（AI草案・Git対象外）", "", "自動指標や参照を既に見た後の点検であり、盲検評価とは呼ばない。全文の意味判断は未確認。", ""]
    for r in private:
        packet += [f"## {r['language']} / {r['article_id']}", "", r["inspection_note_ja"], "", "### 参照見出し", "", r["reference_title"],
                   "", "### 生成見出し", "", r["prediction"], "", "### 根拠の周辺", ""]
        for anchor in r["anchor_contexts"]:
            packet += [f"対象：{anchor['term']}", ""] + anchor["body_contexts"] + [""]
        packet += ["本文との最長連続一致：", "", r["source_overlap_text"], "", "### 本文全文", "", r["article"], ""]
    with (output / "review_packet.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(packet))
    print(json.dumps({"reviewed_examples": len(public), "status": report["status"],
                      "facts": [{"language": r["language"], "id": r["article_id"], "space_delta": round(r["whitespace_sensitivity_delta"], 4),
                                  "repeat": r["tandem_repeat"], "anchors": r["anchors"]} for r in public]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
