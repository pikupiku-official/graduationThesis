"""Export complete controls with article-level intervals and label diagnostics."""

import json
from collections import Counter
from datetime import datetime, timedelta, timezone

from cmhg_main_common import ROOT, file_hash, read_json, write_json


def main():
    run = ROOT / "outputs/cmhg_selection_controls_v1"
    summary = read_json(run / "summary.json")
    completion = read_json(run / "completion.json")
    if file_hash(run / "predictions.jsonl") != completion["prediction_sha256"]:
        raise ValueError("Control output checksum changed")
    if read_json(ROOT / "results/cmhg_selection_controls_v1_summary.json") != summary:
        raise ValueError("Public summary differs from completed run")
    labels = Counter()
    with (run / "predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["condition"] == "without_article":
                labels[(row["language"], row["parsed_label"])] += 1
    response_report = {"config_id": summary["config_id"], "run_identity": summary["run_identity"],
        "analysis": "without-article displayed response-label frequencies; distinct from accuracy by correct position",
        "source_prediction_sha256": completion["prediction_sha256"], "languages": {}}
    for language in summary["languages"]:
        counts = {str(label): n for (lang, label), n in labels.items() if lang == language}
        if sum(counts.values()) != 2000:
            raise ValueError("Incomplete no-article cells")
        response_report["languages"][language] = {"cells": 2000, "displayed_label_counts": counts}
    write_json(ROOT / "results/cmhg_selection_controls_v1_response_labels.json", response_report)
    date = datetime.fromisoformat(completion["completed_at_utc"]).astimezone(timezone(timedelta(hours=9)))
    lines = ["# 本文・候補順の選択対照結果", "", f"完了：{date:%Y年%m月%d日 %H:%M}（日本時間）。",
        "同じ3言語各500記事について本文あり・なし×4循環の8セルをそろえた。新規10500出力と来歴確認済みの既存1500出力を合わせた12000セルであり、元記事数は1500のままである。予測SHA-256と集計JSONの一致を確認した。", "",
        "## 本文入力への依存性", "",
        "| 言語 | 本文あり正解率（95%区間） | 本文なし正解率（95%区間） | 対応差・ポイント（95%区間） |",
        "| --- | --- | --- | --- |"]
    for language, v in summary["languages"].items():
        a, b, d = (v[k] for k in ("with_article_mean_accuracy", "without_article_mean_accuracy", "paired_article_input_difference"))
        lines.append(f"| {language} | {100*a['mean']:.2f}% ({100*a['ci95'][0]:.2f}–{100*a['ci95'][1]:.2f}) | "
                     f"{100*b['mean']:.2f}% ({100*b['ci95'][0]:.2f}–{100*b['ci95'][1]:.2f}) | "
                     f"{100*d['mean']:.2f} ({100*d['ci95'][0]:.2f}–{100*d['ci95'][1]:.2f}) |")
    lines += ["", "記事ごとに4順序を平均してから、本文あり−なしの対応差を算出した。95%区間は500記事を単位とした2000回のpercentile bootstrap（seed=42）。各言語の記述的推定で、繰り返しセルを独立標本と数えず、多重比較全体の同時被覆は主張しない。", "",
        "本文の有無による対応差は全言語で大きく、今回の選択成績が記事入力に強く依存することを支持する。本文を使わない候補特徴だけで同水準の成績が得られるという説明には合いにくい。ただし、本文の除去は不完全な入力を作る操作であり、表面一致などの戦略も残るため、意味理解の証明とは扱わない。", "",
        "## 同じ記事集合での候補順感度", "",
        "| 言語 | 正解位置1 | 正解位置2 | 正解位置3 | 正解位置4 | 同一候補IDを4順序で選択 | 4順序すべて正解 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for language, v in summary["languages"].items():
        pos = v["by_correct_position"]["with_article"]
        order = v["order_diagnostics"]["with_article"]
        lines.append(f"| {language} | " + " | ".join(f"{100*pos[p]['accuracy']:.1f}%" for p in "1234") +
                     f" | {order['same_selected_candidate_all_four']}/500 ({100*order['same_selected_candidate_rate']:.1f}%) | {order['all_four_correct']}/500 |")
    lines += ["", "すべての位置で同じ500記事を使う。mnでは正解位置1が74.8%、位置3が97.6%で、同じ候補IDを4順序で選ぶ記事は74.0%だった。本文依存性が強くても、循環順序への感度は残っている。全24順列は網羅せず、純粋な絶対位置効果と断定しない。", "",
        "## 本文なしの回答番号", "",
        "| 言語 | 回答1 | 回答2 | 回答3 | 回答4 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for language, value in response_report["languages"].items():
        counts = value["displayed_label_counts"]
        lines.append(f"| {language} | " + " | ".join(f"{counts.get(p,0)}/2000 ({100*counts.get(p,0)/2000:.2f}%)" for p in "1234") + " |")
    lines += ["", "これは回答した番号の分布であり、正解位置別の正解率とは異なる。本文なしの平均正解率が25%に近くても、番号を一様に選んでいるとは限らない。例えばmnでは回答3が1257/2000（62.85%）を占めた。", "",
        "## 限界と再現資料", "",
        "- 本評価を見た後の追加診断である。独立した事前登録済み確認研究とは扱わない。",
        "- 対象は単一の4bitモデルと固定した適格記事集合であり、全軽量LLMへ一般化しない。",
        "- 記事間で候補を共有する関係、候補の難度、事前学習データとの重複などは残る。",
        "- 全条件の無効回答は0件だった。元の予測・設定・意味判断を事後的に差し替えていない。",
        "- [固定条件と再開記録](../experiments/cmhg_selection_controls_v1/README.md)",
        "- [記事単位の集計・区間・部分集合](cmhg_selection_controls_v1_summary.json)",
        "- [回答番号の補助集計](cmhg_selection_controls_v1_response_labels.json)",
        f"- run identity：`{summary['run_identity']}`", ""]
    with (ROOT / "results/cmhg_selection_controls_v1_results.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({"report_exported": True, "new_predictions": completion["new_predictions"], "reused": completion["reused_predictions"]}), flush=True)


if __name__ == "__main__":
    main()
