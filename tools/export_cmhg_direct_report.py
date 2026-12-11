"""Export checked aggregate main results only; keep all detailed text ignored."""

import json
from datetime import datetime, timedelta, timezone

from cmhg_main_common import ROOT, file_hash, read_json, write_json
from run_cmhg_main import verify_frozen


def export():
    experiment = ROOT / "experiments/cmhg_main_v1"
    run = ROOT / "outputs/cmhg_main_v1_direct"
    freeze = verify_frozen(experiment)
    completion = read_json(run / "completion.json")
    manifest = read_json(run / "run_manifest.json")
    summary = read_json(run / "summary.json")
    if not (completion["run_identity"] == manifest["run_identity"] == summary["run_identity"]):
        raise ValueError("Mismatched run artifacts")
    for name, digest in completion["prediction_sha256"].items():
        if file_hash(run / name) != digest:
            raise ValueError("Prediction hash mismatch")
    result = {"config_id": summary["config_id"], "condition": "direct", "status": "complete",
        "completed_at_utc": completion["completed_at_utc"], "run_identity": completion["run_identity"],
        "config": manifest["config"], "prediction_sha256": completion["prediction_sha256"],
        "code_commit": manifest["code_commit"], "working_tree_dirty_at_start": manifest["working_tree_dirty"],
        "code_sha256": manifest["code_sha256"], "frozen_files": freeze["files"],
        "environment": {key: manifest[key] for key in ("python_version", "libraries", "cuda", "device")},
        "metric_note": summary["metric_note"], "languages": summary["languages"],
        "selection_accuracy_by_correct_position": {}, "semantic_review_status": completion["semantic_review_status"],
        "limitations": summary["limitations"]}
    counts = {}
    with (run / "selection.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["language"], row["correct_label"]
            correct, n = counts.get(key, (0, 0))
            counts[key] = correct + int(row["selection_correct"]), n + 1
    for language in summary["languages"]:
        result["selection_accuracy_by_correct_position"][language] = {
            label: {"n": counts[(language, label)][1], "correct": counts[(language, label)][0],
                    "accuracy": counts[(language, label)][0] / counts[(language, label)][1]} for label in "1234"}
        if any(counts[(language, label)][1] != 125 for label in "1234"):
            raise ValueError("Unexpected correct-position balance")
    path = ROOT / "results/cmhg_main_v1_direct_summary.json"
    if path.exists():
        if read_json(path) != result:
            raise ValueError("Existing exported report differs")
    else:
        write_json(path, result)
    completed_jst = datetime.fromisoformat(completion["completed_at_utc"]).astimezone(timezone(timedelta(hours=9)))
    lines = ["# CMHG直接条件 本評価結果", "", f"実験完了：{completed_jst:%Y年%m月%d日 %H:%M}（日本時間）。",
        "Qwen3-14B 4bit NF4、固定revision、3言語各500記事、生成と選択の計3000出力を完了し、予測ファイルのSHA-256を照合した。開発実験dev100と分離した本評価である。", "",
        "| 言語 | n | 選択正解率（95%区間） | 生成chrF平均（95%区間） | 生成の上限停止 | 無効選択 |",
        "| --- | ---: | --- | --- | ---: | ---: |"]
    for language, value in summary["languages"].items():
        acc, chrf = value["selection_accuracy_bootstrap"], value["chrF_bootstrap"]
        lines.append(f"| {language} | {value['n']} | {acc['mean']:.1%} ({acc['ci95'][0]:.1%}–{acc['ci95'][1]:.1%}) | "
                     f"{chrf['mean']:.3f} ({chrf['ci95'][0]:.3f}–{chrf['ci95'][1]:.3f}) | "
                     f"{value['generation_stop_reasons'].get('max_new_tokens', 0)} | {value['selection']['invalid_label_count']} |")
    lines += ["", "95%区間は記事単位のpercentile bootstrap（2000回、seed=42）。選択と生成は異なる尺度であり、両列の数値の大小を直接比較しない。chrFは実装上の文字1–6gram・beta=2による表面一致指標で、内容の正しさを保証しない。", "",
        "## 現時点で確認できたこと", "",
        "- 各言語500件の生成・選択が保存され、無効な選択回答は全言語0件だった。",
        "- 出力上限で停止した生成はbo 60件、mn 70件、ug 3件。内容の誤りとは区別して出力制御上の観測として扱う。",
        "- 正解位置は各言語で1〜4が各125件。位置別正解率はJSON集計に保存した。",
        "- 代表例12件はAIによる整理の草案であり、内容判断は未確認。独立した専門読者評価は未実施。", "",
        "## 次に検証すること", "",
        "翻訳媒介では、翻訳器の短縮・欠落、同じモデルによる二段処理、出力言語の指示変更が交絡する。開発集合の実現可能性確認を先に行い、原文にも同じ出力言語指示を使う対照と入力token予算を合わせた対照を用意する。本結果だけから失敗の因果原因は確定しない。", "",
        "## 再現資料", "",
        "- [固定条件・データ監査・実行手順](../experiments/cmhg_main_v1/README.md)",
        "- [集計JSONと実行来歴](cmhg_main_v1_direct_summary.json)",
        "- 詳細出力とレビュー草案：`outputs/cmhg_main_v1_direct/`（Git対象外）",
        f"- run identity：`{completion['run_identity']}`",
        f"- 実行時commit：`{manifest['code_commit']}`。未コミットの実装を含むため、コードファイルのSHA-256もJSONに併記した。", ""]
    text = "\n".join(lines)
    markdown = ROOT / "results/cmhg_main_v1_direct_results.md"
    if markdown.exists():
        if markdown.read_text(encoding="utf-8") != text:
            raise ValueError("Existing Markdown report differs")
    else:
        with markdown.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    print(json.dumps({"exported": True, "complete_predictions": completion["expected_predictions"],
                      "aggregate_json": str(path.relative_to(ROOT))}), flush=True)


if __name__ == "__main__":
    export()
