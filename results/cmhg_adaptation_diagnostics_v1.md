# QLoRA適応前後の記事別遷移とchrFの感度分析

2026年12月11日（JST）、固定された各言語500記事の保存出力を工程A・Bで点検した。分析は適応前後の結果を見た後に設計した。
[研究実行仕様書](../docs/研究実行仕様書.md) · [固定入力の監査](cmhg_thesis_audit_v1.json) · [集計JSON](cmhg_adaptation_diagnostics_v1.json) · [元の適応前後集計](cmhg_qlora_eval_v1_results.json)

## 実行と検収

- 工程Aは固定入力3000キーと適応前後6000出力を照合し、既存集計を再現した。重複・欠損・切詰めは各0件。学習900・検証90・本評価1500の全3組で共通の言語・記事IDとNFC正規化・空白統一本文は各0件だった。
- 工程Bでは仕様書の付録から集計コードを抽出し、`./.venv/Scripts/python.exe -B tools/analyze_cmhg_adaptation_v1.py` で2回実行した。ローカルCPU・Python 3.12.10で、初回3.23秒、再実行3.17秒。終了コードはいずれも0。件数、周辺和、chrF差と寄与の照合を通過し、出力SHA-256は両回とも `a92459c468f8b0c842c9caacb1ebf411ed2ddf089327e069402aeae95dd69918` だった。[集計コード](../tools/analyze_cmhg_adaptation_v1.py)
- 記事IDは、予測のSHAを監査記録と照合したうえで、前後の行から抽出した。各言語の4種の生成遷移と9種の選択遷移、無効時の停止理由が集計JSONと一致した。

## 生成の384トークン上限

遷移は適応前→後の順。0は上限未到達、1は到達を表す。chrFは0–1尺度で、差は後−前。寄与は群内の差の和を500で割った値で、全4群を足すとその言語の全体差になる。差の絶対値が1e−12以下を横ばいとした。

| 言語 | 遷移 | 記事数 | 上昇 | 横ばい | 低下 | 群平均差 | 全体差への寄与 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bo | `00` | 429 | 200 | 28 | 201 | -0.003103 | -0.002662 |
| bo | `01` | 11 | 3 | 0 | 8 | -0.063866 | -0.001405 |
| bo | `10` | 59 | 52 | 0 | 7 | +0.156008 | +0.018409 |
| bo | `11` | 1 | 0 | 0 | 1 | -0.051435 | -0.000103 |
| mn | `00` | 348 | 204 | 12 | 132 | +0.065727 | +0.045746 |
| mn | `01` | 82 | 32 | 0 | 50 | -0.038553 | -0.006323 |
| mn | `10` | 45 | 39 | 0 | 6 | +0.362047 | +0.032584 |
| mn | `11` | 25 | 21 | 1 | 3 | +0.343075 | +0.017154 |
| ug | `00` | 480 | 266 | 9 | 205 | +0.029354 | +0.028179 |
| ug | `01` | 17 | 2 | 0 | 15 | -0.208303 | -0.007082 |
| ug | `10` | 3 | 3 | 0 | 0 | +0.131552 | +0.000789 |
| ug | `11` | 0 | 0 | 0 | 0 | — | +0.000000 |

新規到達はbo 11・mn 82・ug 17件、到達の解消はbo 59・mn 45・ug 3件だった。到達数の純変化は順に−48、+37、+14件。全言語・両条件で384個目がEOSだった例は0件だった。

新規到達群の平均chrF差は3言語で負だった。mnではこの群の寄与が−0.006323、両条件で未到達だった群と到達を解消した群の寄与がそれぞれ+0.045746と+0.032584だった。群は出力後に決まるため、ここでの寄与は観測された平均差の内訳を表す。

### 新たに384トークンへ達した記事ID

- **bo（11件）** `1265`、`1619`、`7499`、`7710`、`20336`、`24423`、`40542`、`42712`、`65653`、`86817`、`90819`
- **mn（82件）** `477`、`523`、`578`、`2728`、`3151`、`3221`、`3645`、`4032`、`4803`、`5035`、`6936`、`7186`、`7812`、`8433`、`9213`、`9790`、`11527`、`12396`、`12477`、`12737`、`14063`、`14692`、`15310`、`17354`、`17686`、`20793`、`21656`、`21701`、`22572`、`22652`、`22801`、`23264`、`23657`、`23660`、`23802`、`24282`、`25110`、`25769`、`26644`、`26780`、`26914`、`27421`、`27804`、`28544`、`28702`、`29585`、`29644`、`31145`、`31158`、`31299`、`31312`、`31534`、`31565`、`31611`、`32357`、`32666`、`33458`、`34024`、`35652`、`36976`、`37066`、`37634`、`37969`、`38441`、`38796`、`39403`、`39998`、`40220`、`40886`、`41600`、`41792`、`42314`、`43482`、`45160`、`47387`、`48250`、`49284`、`50217`、`50948`、`51423`、`52485`、`54330`
- **ug（17件）** `2549`、`4996`、`11234`、`12594`、`13316`、`23146`、`24141`、`24349`、`28329`、`29754`、`33811`、`34254`、`37847`、`39078`、`40463`、`40964`、`44154`

## 4択の回答状態

適応前の状態を行、適応後を列に置く。前後の空白を除いたASCIIの数字1文字（1–4）を有効とした。無効も正解率の分母500件に含む。

| 言語 | 適応前 | 後・正解 | 後・有効誤答 | 後・無効 | 行合計 |
| --- | --- | ---: | ---: | ---: | ---: |
| bo | 正解 | 462 | 4 | 0 | 466 |
| bo | 有効誤答 | 12 | 22 | 0 | 34 |
| bo | 無効 | 0 | 0 | 0 | 0 |
| bo | 列合計 | 474 | 26 | 0 | 500 |
| mn | 正解 | 407 | 5 | 31 | 443 |
| mn | 有効誤答 | 33 | 22 | 2 | 57 |
| mn | 無効 | 0 | 0 | 0 | 0 |
| mn | 列合計 | 440 | 27 | 33 | 500 |
| ug | 正解 | 469 | 5 | 0 | 474 |
| ug | 有効誤答 | 10 | 16 | 0 | 26 |
| ug | 無効 | 0 | 0 | 0 | 0 |
| ug | 列合計 | 479 | 21 | 0 | 500 |

mnでは、正解から有効誤答へ5件、無効へ31件、有効誤答から正解へ33件、無効へ2件が移った。正解の純変化は33 − 5 − 31で−3件だった。無効の33件はすべてEOSで停止し、上限停止は0件。適応前の3言語と適応後のbo・ugでは無効が0件だった。

### 無効へ移ったmnの記事ID

- **正解→無効（31件）** `443`、`578`、`3820`、`6297`、`9790`、`11446`、`11494`、`11948`、`14513`、`17686`、`23264`、`23818`、`24764`、`26537`、`26871`、`27428`、`29644`、`31312`、`31611`、`32141`、`34024`、`35187`、`36667`、`39998`、`41815`、`47387`、`49696`、`52745`、`53365`、`54101`、`54923`
- **有効誤答→無効（2件）** `31158`、`50948`

## chrFの感度分析

「本文に参照全文なし」は、固定された本文に正規化後の参照見出し全文が現れない記事を選んだ。「空白除去」は全500件で生成と参照の両方から正規化後の空白を除いた。区間は記事対応を保ったpercentile bootstrapの95%区間（2,000回、seed 42）。

| 言語 | 条件 | 記事数 | 適応前 | 適応後 | 対応差［95%区間］ | 主集計との差 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| bo | 全件・空白込み | 500 | 0.405266 | 0.419504 | +0.014239［-0.003599, +0.033789］ | — |
| bo | 本文に参照全文なし | 469 | 0.393206 | 0.418158 | +0.024953［+0.006679, +0.044146］ | +0.010714 |
| bo | 全件・空白除去 | 500 | 0.405607 | 0.419835 | +0.014227［-0.003665, +0.033797］ | -0.000011 |
| mn | 全件・空白込み | 500 | 0.320775 | 0.409936 | +0.089162［+0.060849, +0.118685］ | — |
| mn | 本文に参照全文なし | 468 | 0.315052 | 0.401096 | +0.086044［+0.057151, +0.114982］ | -0.003118 |
| mn | 全件・空白除去 | 500 | 0.297384 | 0.388507 | +0.091124［+0.062611, +0.120696］ | +0.001962 |
| ug | 全件・空白込み | 500 | 0.417509 | 0.439395 | +0.021886［+0.003546, +0.040299］ | — |
| ug | 本文に参照全文なし | 425 | 0.392468 | 0.420653 | +0.028185［+0.010907, +0.045927］ | +0.006299 |
| ug | 全件・空白除去 | 500 | 0.416119 | 0.442889 | +0.026770［+0.008269, +0.045406］ | +0.004883 |

平均差は3言語とも全条件で正だった。boは本文に参照全文がない469件で差が+0.024953に広がり、区間下限が全件の−0.003599から+0.006679へ移った。空白除去後のboは全件・空白込みと同様に区間が0を含んだ。mnとugの区間は3条件すべてで正の範囲にあった。観測の対象は参照との文字列一致である。

## 再監査による事後点検　半角感嘆符だけの生成と候補配置

ローカルのCPUとPython 3.12.10で、保存した適応前後の生成・4択出力を条件、言語、記事IDで対応づけた。元予測・候補メタデータ・CINO得点ファイルのSHA-256を保存済みの記録と照合し、CINO得点は同じ記事の予測と参照の正規化後のSHA-256も確認した。

- 復号後に両端空白を除いた文字列が半角の感嘆符だけで構成される生成を数えた。この条件に該当したのは、モンゴル語の適応後500件のうち21件で、適応前と他の2言語では0件だった。内訳はEOS停止20件、生成上限停止1件。該当21記事の4択は正解維持11件、正解から無効10件だった。生成のchrFは21件すべて0、保存済みCINO-BERTScore F1の平均は0.913888だった。
- 4択では各言語とも正解位置は各125件である。空き位置に無作為負例、類似度第1位、第2位の順で入れるため、無作為負例の位置は各言語とも1番375件、2番125件、3・4番0件だった。[候補作成の実装](../tools/prepare_cmhg_main.py)・[候補メタデータ](../experiments/cmhg_main_v1/selection.json)
- 生成の点検は再査読後に条件を定めた事後の記述で、他の種類の不適切な生成や共通原因は判定していない。4択での同一記事の対応は、生成と選択のエラーの重なりを記述する。新規のモデル推論や採点モデルの再実行は行っていない。

ワークスペースのルートから次の手順で再計算できる。

```powershell
@'
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import re

from tools.cmhg_main_common import file_hash, text_hash
from tools.evaluate_cmhg_outputs import chrf_score

results = Path("results")
original = json.loads((results / "cmhg_qlora_eval_v1_results.json").read_bytes())
audit = json.loads((results / "cmhg_thesis_audit_v1.json").read_bytes())
predictions = {}
for condition, digest in original["prediction_sha256"].items():
    path = Path("outputs/cmhg_qlora_eval_v1", condition, "predictions.jsonl")
    assert file_hash(path) == digest
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    predictions[condition] = {(r["task"], r["language"], r["article_id"]): r for r in rows}
    assert len(rows) == len(predictions[condition]) == 3000
assert predictions["before"].keys() == predictions["after"].keys()

def punctuation_only(rows):
    return {key: row for key, row in rows.items()
            if key[0] == "generation" and re.fullmatch(r"!+", row["prediction"].strip())}

for condition, records in predictions.items():
    print(condition, Counter((r["language"], r["stop_reason"])
                             for r in punctuation_only(records).values()))

path = Path("outputs/cmhg_cino_bertscore_v1/after/scores.jsonl")
report = json.loads((results / "cmhg_cino_bertscore_v1_after.json").read_bytes())
assert file_hash(path) == report["score_file_sha256"]
assert report["source"]["source_sha256"] == original["prediction_sha256"]["after"]
score_rows = [json.loads(line) for line in path.read_bytes().splitlines()]
scores = {(r["language"], r["article_id"]): r for r in score_rows}
assert len(scores) == len(score_rows) == 1500
f1 = []
choices = Counter()
for (_, language, article), row in punctuation_only(predictions["after"]).items():
    score = scores[language, article]
    assert score["prediction_sha256"] == text_hash(row["prediction"])
    assert score["reference_sha256"] == text_hash(row["reference_title"])
    assert chrf_score(row["prediction"], row["reference_title"]) == 0
    f1.append(score["F1"])
    key = ("selection", language, article)
    before, after = (predictions[c][key] for c in ("before", "after"))
    assert before["selection_correct"]
    if not after["selection_correct"]:
        assert after["prediction"] == "!" and after["parsed_label"] is None
    choices["correct" if after["selection_correct"] else "invalid"] += 1
print("CINO F1 mean", f"{mean(f1):.6f}", "selection transitions", dict(choices))

path = Path("experiments/cmhg_main_v1/selection.json")
assert file_hash(path) == audit["provenance"]["sha256"][path.as_posix()]
for language, group in json.loads(path.read_bytes())["languages"].items():
    roles = Counter((c["role"], c["label"])
                    for row in group["records"] for c in row["choices"])
    print(language, sorted((k, v) for k, v in roles.items() if k[0] != "hard_negative"))
'@ | .\.venv\Scripts\python.exe -B -
```
