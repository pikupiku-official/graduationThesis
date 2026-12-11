# QLoRA本学習の固定設計 v1

データv2の学習900件・検証90件を使い、生成課題だけで適応した。2026年12月7日22:20（日本時間）に起動し、23:56に2 epoch・300更新を完了した。検証90例の規則によりepoch1・150更新のadapterを採用した。[完了記録](../../results/cmhg_qlora_train_v1_completion.md)と[開始記録](../../results/cmhg_qlora_train_v1_start.md)を参照。生成・選択の適応前後評価は別工程であり、学習完了や検証NLLの低下を品質改善の証明にしない。

| 項目 | 固定設計 |
| --- | --- |
| 基盤 | Qwen3-14B固定revision、NF4、計算bfloat16、double quantizationなし |
| アダプタ | 全linear層、rank8、alpha16、dropout0.05、biasなし |
| 学習期間 | 2 epoch、各900例、計1800 microbatch |
| batch | microbatch1、勾配蓄積6、各更新に各言語2例 |
| 更新数 | 150更新／epoch、最大300更新 |
| optimizer | AdamW、学習率0.0001一定、betas=(0.9,0.999)、eps=1e-8、weight decay=0 |
| 勾配 | norm上限1、gradient checkpointing、reentrant無効 |
| 入力 | 教師とEOS込み1024 token以内、切り詰めなし |
| loss | 例ごとに教師・EOSのmean CE、6例の平均。本文promptは学習対象外 |
| seed | 42。epochごとに言語内でshuffleしてからbo/mn/ugを交互に並べる |

元の基盤を読み直し、新しいadapterを初期化する。技術確認に使った6例のadapterから本学習を始めない。学習時はPEFTの準備処理による非量子化パラメータのfloat32化を使う。

## checkpointの選択

検証90件をeval mode・勾配なし・dropoutなしでepoch0・1・2に全件通す。例ごとに教師・EOSの平均NLLを計算し、言語ごとに平均した後、3言語のmacro平均を取る。

適応後の候補はepoch1・2の2つだけとし、この検証値が最小のものを選ぶ。厳密な同値なら早いepochを選ぶ。epoch0は比較の参照で、候補選択には入れない。両方ともepoch0より悪い場合も、その悪化を報告する。本評価で学習率やcheckpointを選び直さない。

## 実行と再開

adapter・optimizer・CPU/CUDA/Python RNG、固定設定とデータのハッシュ、次に読む例の位置、検証履歴を保存する。10 optimizer更新ごと、およびepoch検証終了時に、勾配蓄積が完了した境界だけを保存する。保存先は `outputs/cmhg_qlora_train_v1/checkpoints/update_XXXXX/`。一時ディレクトリに全ファイルとハッシュ付きcommitを書いてからディレクトリ名を変更し、未完成の保存は再開対象にしない。保存済みcheckpointは削除しない。

```powershell
.\.venv\Scripts\python.exe tools/run_cmhg_qlora_train.py --preflight-only
.\.venv\Scripts\python.exe -u tools/run_cmhg_qlora_train.py
```

同じコマンドで最新の完成済みcheckpointから再開する。途中で失われた未保存更新は再実行する。実行中の二重起動はロックで防ぐ。コード・設定・依存パッケージ・保存物が固定記録と違う場合は停止する。PEFT 0.22.0は既存環境を変更せず `.cache/qlora_gate_deps/` から読み込む。`progress.json` は表示用で、完成済みcheckpointが再開位置の根拠になる。

CPU上のdropoutを含む小型モデルで、epoch途中の中断・モデル再作成・optimizer/RNG復元を経ても、連続実行と全更新履歴・重み・optimizer・最終RNGが完全一致した。順序、破損検出、未完成保存の除外、選択規則を含む5テストが通過した（[証跡](../../results/cmhg_qlora_training_tests_v1.json)）。GPU上の本学習全体や異なる環境でのbit単位再現を保証するものではない。

## 適応前後評価の準備

適応前後の本評価は、両条件とも同じ固定NF4基盤をbfloat16で読み、SDPA・同じ本文・同じ選択肢・指示・生成上限で比較する。学習準備によるfloat32化を推論経路へ混在させない。適応後だけ選択したfloat32 adapterを追加する。既存の直接条件の出力は保持し、条件の完全一致を照合できなければ、対応する適応前条件も新規に取得する。

`protocol.json` と、そのハッシュ・データ・資源ゲートを結び付けた `freeze.json` が設計の固定記録である。実装とテスト証跡、各epochの例順序は `implementation_freeze.json` に固定した。適応前後の本評価runnerと結果集約は[評価v1](../cmhg_qlora_eval_v1/README.md)に実装し、7件の合成CPUテストと3000入力の検査を通してコード・promptを固定した。GPU評価は学習完了後に行う。本学習の検証NLLを見出し生成・選択の品質評価に置き換えない。

- [データv2](../cmhg_qlora_data_v2/README.md)
- [実用長・保存復元ゲート](../cmhg_qlora_resource_gate_v1/README.md)
