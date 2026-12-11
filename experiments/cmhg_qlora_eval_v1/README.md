# QLoRA適応前後の本評価 v1

2026年12月7日、GPU本学習と並行してCPU上で準備した。[準備記録](../../results/cmhg_qlora_eval_v1_preparation.json)は3000入力の検査と7件の合成テストの通過を示す。生成モデルは読み込んでおらず、適応前後の出力・品質結果はまだない。

2026年12月8日00:14（日本時間）、本学習の完了・採用checkpointを検証して逐次実行パイプラインを起動した。選択済みadapterの読込・dtype確認だけを先に実施し、適応前3000件→適応後3000件→集計へ順に進む。途中の状態と実際の開始確認は[起動記録](../../results/cmhg_qlora_eval_v1_start.md)に残す。人・専門読者による内容評価は対象外であり、この比較でも意味的正確性を検証済みとはしない。

## 固定した比較

| 項目 | 条件 |
| --- | --- |
| 評価集合 | cmhg_main_v1のbo・mn・ug各500記事、元の本文・参照・4択候補を保持 |
| 適応前 | 元の固定14Bモデルを新規に読み込む。adapterなし |
| 適応後 | 同じ固定基盤を新規に読み、学習の検証90例だけで選択したepoch1/2のadapterを付ける |
| 共通推論経路 | NF4・bfloat16、double quantizationなし、SDPA、学習準備処理なし、KV cacheあり、eval mode |
| adapter | 適応後だけfloat32。読込時に元の基盤parameterのdtypeが変わらないことを検査 |
| 出力条件 | 元の指示・chat template、thinkingなし、greedy、生成384／選択8 token |
| 出力数 | 各条件3000、2条件で計6000出力 |
| 主指標 | 記事平均chrF系（空白込み・文字1–6gram・beta2）と厳密4択正解率。不正回答も誤答 |
| 補助指標 | 文字LCS F1、空生成率、生成上限到達率、不正選択回答率 |
| 比較単位 | 同じ言語・記事IDの適応後−適応前。記事対応を保ったbootstrap 2000回・seed42の95%区間 |

既存の直接評価出力は保持する。推論経路の完全一致が未確認のため、今回の比較では新たな適応前を取得する。過去の直接条件の掲載値を対応差へ流用しない。内容の正確性や理解／生成能力の因果的な分離は、この比較だけでは判断しない。

## CPU上で確認したこと

[7テストの証跡v2](../../results/cmhg_qlora_eval_tests_v2.json)は、NFC正規化本文・prompt固定、誤った本文／参照／候補順序の拒否、重複・末尾欠損・別identity・未完了の拒否、不正回答を含む対応差、検証だけによるcheckpoint選択、学習未完了時のモデル読込防止を確認した。合成応答のテストであり、モデル品質の結果ではない。

全1500記事の2課題、3000 promptを実際の固定tokenizerで検査した。最大prompt長は選択8523、生成8149 tokenで、元の本文上限8192 tokenと出力余地を確認した。promptのtoken列・本文・参照・候補は個別にハッシュ化し、全体digestは `freeze.json` に固定した。入力検査の初回は存在しないworkspace側キャッシュを参照して停止したため、既存runnerと同じキャッシュ選択へ修正し、7テストと全入力検査を通した。修正前のテスト証跡v1も保持した。

`protocol.json` と `freeze.json` に、設定・入力digest・学習実装・元の評価集合・テスト証跡・8コードファイルのハッシュを結び付けた。準備時点ではGPUモデル読込・生成・adapter付加は未確認だったが、12月8日の起動時に選択adapterの読込とfloat32 dtype・基盤dtype保持の検査が通過した。この段階ではforwardや生成を行っておらず、全件の取得・品質比較は別に確認する。

## 学習完了後の実行

逐次実行は次のランチャーを使う。固定した推論コード・条件は変更せず、各段階を別プロセスで呼ぶ。非ゼロ終了時は後続段階を実行しない。再実行時は各条件の保存済み行を固定runnerが検査して再開する。

```powershell
.\.venv\Scripts\python.exe -u tools/run_cmhg_qlora_eval_pipeline.py
```

段階別のコマンドは以下のとおり。

```powershell
.\.venv\Scripts\python.exe tools/run_cmhg_qlora_eval.py --preflight-only
.\.venv\Scripts\python.exe -u tools/run_cmhg_qlora_eval.py --condition before
.\.venv\Scripts\python.exe -u tools/run_cmhg_qlora_eval.py --condition after
.\.venv\Scripts\python.exe tools/summarize_cmhg_qlora_eval.py
```

両条件とも本学習の `completion.json` と最終checkpointを要求し、epoch1/2の検証最小値・同値なら早いepochという選択を再計算する。本評価結果から選び直さない。学習と共通の実行ロックを取り、同じGPUで学習中に評価を始めない。ここまでの準備でGPU評価は起動していない。

出力・manifest・推論経路の記録はGit対象外の `outputs/cmhg_qlora_eval_v1/{before,after}/` に保存する。同じコマンドで完成済みJSONL行から再開する。各行をflush/fsyncし、保存済み行の入力ハッシュとidentityを照合する。重複・末尾欠損は保持して停止し、無断で削除・条件変更しない。

両条件の全出力と完了時ハッシュ、実際の共通推論経路・環境の一致を検査してから `results/cmhg_qlora_eval_v1_results.json` を出力する。未完了の出力で本評価の結果表を作らない。学習の検証NLLはcheckpoint選択の根拠として残し、生成・選択の品質指標と区別する。
