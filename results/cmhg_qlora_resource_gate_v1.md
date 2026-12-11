# QLoRA実用長・保存復元ゲート v1の結果

2026年12月7日（日本時間）。**固定した学習例6件で1024 tokenまでの資源と保存・再読込の技術確認が通過した。** 本学習900件×2 epochや適応品質の評価は未実施である。この6件の成功だけで、全900件の長時間学習や本評価の8192-token入力を保証しない。

## 実行した条件と結果

既存の固定Qwen3-14B、NF4・計算bfloat16・double quantizationなし・SDPAを使った。PEFTの学習準備で非量子化パラメータをfloat32化し、全linear層へrank8・alpha16・dropout0.05のLoRAを追加した。学習可能なのは32,112,640個のadapterパラメータだけである。

各言語の学習側から系列が最長の例と教師が最長の例を選んだ。検証90件や本評価の記事・出力を選択に使っていない。

| 言語 / ID | 選出基準 | 全系列token数 | 教師token数（EOSを除く） |
| --- | --- | ---: | ---: |
| bo / 10567 | 系列最長 | 1023 | 94 |
| mn / 20487 | 系列最長 | 1012 | 260 |
| ug / 9374 | 系列最長 | 1024 | 30 |
| bo / 12674 | 教師最長 | 877 | 314 |
| mn / 22209 | 教師最長 | 829 | 382 |
| ug / 44350 | 教師最長 | 348 | 153 |

microbatch1、勾配蓄積6、AdamW、学習率0.0001、weight decay0、grad norm上限1、seed42、gradient checkpointingで、6例を2周した。12回のforward/backwardと2回のoptimizer更新を完了し、有限で非ゼロの勾配とadapterのパラメータ変化を確認した。optimizer状態を持つ2周目も含め、PyTorch最大割当量は **14.85 GiB**、最大予約量は16.28 GiBだった。allocator上の計数であり、実際の常駐VRAMと同一視しない。

各microstepの時間は約1.96〜5.14秒だった。長い例・長い教師を意図して選んだ小規模確認であり、全データの平均速度や総学習時間には外挿しない。技術確認用のlossは非公開JSONの診断値として保存し、見出し品質のスコアとして集計していない。

実行環境はPython 3.12.10、PyTorch 2.14.0+cu130、transformers 5.17.0、accelerate 1.15.0、bitsandbytes 0.50.2、隔離済みPEFT 0.22.0、RTX 5060 Ti。既存 `.venv` のライブラリ版や元の本評価・データv2を変更していない。

## 教師位置だけを計算するloss

本文をTransformerへ渡す範囲は変えず、lossの対象外であるprompt位置の語彙logitsだけを省いた。位置tの教師を予測するlogitは位置t−1から取り、教師見出しとEOSの平均cross entropyを使う。microbatchのlossを6で割って蓄積する。[Qwen3の公式API](https://huggingface.co/docs/transformers/model_doc/qwen3)を確認し、実際に使うtransformers 5.17.0の実装も点検した。

CPU上の小さいQwen3で、通常の全位置masked causal lossとこの計算について、loss値と全パラメータの勾配を照合した。lossのrtol/atol=1e-6、勾配のrtol=1e-5・atol=1e-6で通過した。先頭教師・EOS、mask内の空隙、右padding、無効なラベルを含む3件のテストを実行した。これは実装の確認であり、モデル品質の評価ではない。

## 保存と別プロセスからの再読込

adapterをsafetensors、optimizerとCPU/CUDA RNGを専用checkpointへ保存した。基盤モデルを複製せず、別プロセスで同じ固定基盤と同じfloat32学習準備を読み直し、次を確認した。

| 確認対象 | 結果 |
| --- | --- |
| adapter全テンソル | 完全一致 |
| optimizerの全保存状態・parameter group | 完全一致 |
| CPU/CUDA RNG | 復元後の状態が一致 |
| 6例×各9予測位置×151936語彙のlogits | 最大絶対差0、argmaxも一致 |

予測位置は各例の教師予測の最初8位置とEOS予測位置である。全位置・全記事や、学習を中断して再開した後の全軌跡を認定したものではない。今回の確認用adapterは `outputs/cmhg_qlora_resource_gate_v1/probe_adapter/` に隔離し、本学習の初期値には使用しない。[PEFTのcheckpoint仕様](https://huggingface.co/docs/peft/developer_guides/checkpoint)と照合して保存・再読込を行った。

保存・再読込時に、PEFTから元モデルの設定ファイルを参照できず語彙未変更を仮定する警告が出た。語彙・embeddingは変更しておらず、保存adapterの基盤名とrevisionを確認し、同じ固定基盤を明示して読み直した。上記のテンソル・logits照合も通過している。

## 固定した本学習の設計と残る作業

[本学習設計v1](../experiments/cmhg_qlora_train_v1/README.md)を、データ・資源ゲートと結び付けて固定した。学習900件を2 epoch、microbatch1・勾配蓄積6で最大300更新とする。epochごとに言語内をshuffleし、bo/mn/ugを交互に並べる。checkpointは検証90件の、言語ごとに平均した例単位の教師・EOS NLLのmacro平均で、epoch1・2から選ぶ。同値なら早いepochを選び、epoch0より悪化しても報告する。本評価で条件を選び直さない。

本学習runner、中断再開時の次の例位置と更新の保持、適応前後の評価経路は次に実装する。保存したoptimizer/RNGだけで厳密な学習再開を保証したとはしない。本学習は元の基盤と新しいadapterから始める。

今回の保存復元はfloat32学習準備の経路で検査した。適応前後の本評価は両条件とも同じbfloat16の固定NF4推論経路にそろえ、適応後だけadapterを追加する。既存の直接条件を無条件に流用せず、条件一致を検証できなければ対応する適応前条件を新規に取得する。準備と小規模更新を適応効果として扱わない。

## 再現資料

- [固定条件・手順](../experiments/cmhg_qlora_resource_gate_v1/README.md)・[資源ゲートのfreeze](../experiments/cmhg_qlora_resource_gate_v1/freeze.json)
- [公開集約JSON](cmhg_qlora_resource_gate_v1.json)：lossを除く資源記録、保存ファイルのハッシュ、再読込結果
- [本学習の固定設計](../experiments/cmhg_qlora_train_v1/protocol.json)・[設計freeze](../experiments/cmhg_qlora_train_v1/freeze.json)
- 詳細診断・確認用重み・数値比較用logits：`outputs/cmhg_qlora_resource_gate_v1/`（Git対象外）

`tools/export_cmhg_qlora_resource.py` はゲートと保存ファイルのハッシュ・件数・状態一致を確認し、同じ集約結果は再実行で照合する。異なる既存記録を上書きしない。
