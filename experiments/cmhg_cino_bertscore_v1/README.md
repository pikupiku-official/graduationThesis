# CINO埋め込みによるBERTScore補助評価

2026年12月12日、固定設定で適応後の生成1,500件を採点した。適応前の1,500件と同じ記事・参照で対応づけ、P・R・F1の差を集計した。前後とも切り詰めは0件だった。[対応比較の結果](../../results/cmhg_cino_bertscore_v1_results.md)・[集計JSON](../../results/cmhg_cino_bertscore_v1_paired.json)

## 固定条件と実行手順

2026年12月9日。生成モデルは変更せず、既存のchrFに追加する事後的な評価実験。CINOは生成器ではなく文脈埋め込みの取得に使う。設定は[protocol.json](protocol.json)、重み・依存・コードの固定は[freeze.json](freeze.json)。

[CINO公式](https://github.com/iflytek/cino)の `hfl/cino-base-v2` をrevision `4e4eb5114da7a9eef6e3bcdeb997c20090afb4e8` に固定した。[BERTScore公式](https://github.com/Tiiiger/bert_score)の実装を、独自のencoderと明示した層数で利用する。配布版bert-scoreは0.3.13だが、同配布物の内部version文字列は0.3.12であるため、配布版と主要ソースのSHAを併記して固定した。

12層の最終層、CPU float32、2 threads、batch 4、seed 42、IDFなし、baseline再尺度化なし。層は結果を見る前に構造から選び、今回の得点を見て選び直さない。重み読込時のMLM headの未使用とpoolerの初期化は記録済みで、指標はpoolerではなくtokenごとのhidden stateを利用する。GPUでは実行しない。依存は `.cache/cino_metric_deps` に隔離し、学習環境は変更していない。

NFC正規化と連続空白の統一後の生成見出し・参照を比較する。Pは生成側tokenが参照側tokenに対応する程度、Rは参照側から生成側への対応、F1は両者の調和平均である。本文の真偽や主張の含意を直接採点する指標ではない。空生成はP/R/F1を0、空参照は失敗とする。特殊token込み512を超える入力が1件でもあれば条件全体を停止し、切り詰めや事後除外を行わない。既存1500件は最大252 tokenで切り詰め0件。

実施済み：既存直接生成1500件（各言語500）と適応前生成1500件の全件採点、自己一致30組、別記事参照との対応30組、数字列を1増やした3組、空生成とbatchの数値確認。結果は[既存直接の集計](../../results/cmhg_cino_bertscore_v1_historical_direct.json)、[適応前の集計](../../results/cmhg_cino_bertscore_v1_before.json)、[対照集計](../../results/cmhg_cino_bertscore_v1_diagnostics.json)、[解釈](../../results/cmhg_cino_bertscore_v1_results.md)。数値確認の通過は意味評価の妥当性の通過ではない。当初のdev100による採用ゲートより先に固定初期設定の本評価上の診断・採点を行っており、開発側の検証済み指標とは記載しない。

```powershell
.venv\Scripts\python.exe tools/run_cmhg_cino_bertscore.py --condition historical_direct
.venv\Scripts\python.exe tools/export_cmhg_cino_diagnostics.py
.venv\Scripts\python.exe tools/run_cmhg_cino_bertscore.py --condition before
# afterは適応後生成3000出力の完了記録ができてから実行する
.venv\Scripts\python.exe tools/run_cmhg_cino_bertscore.py --condition after
.venv\Scripts\python.exe tools/summarize_cmhg_cino_paired.py
```

各条件は完了済みの生成1500件と元ファイルのハッシュを要求し、同じ指標設定で採点する。適応前後の差は両条件がそろうまで算出しない。実行先のサンドボックスが隔離依存キャッシュを読めない場合、承認された実行環境で同じコマンドを起動する。12月9日00:59のbefore起動はprotobufを検出できず採点前に終了し、01:02に同じコード・設定で再起動した。失敗ログは保持し、追加インストールやコード変更は行っていない。

全出力と詳細対照はGit対象外の `outputs/cmhg_cino_bertscore_v1/` に保存する。CINO得点が高いことを内容正確性や正答率と呼ばない。本文に対する主張の判定は、別実験の[Codex事実対応評価](../cmhg_ai_faithfulness_v1/README.md)で扱う。
